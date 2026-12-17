"""Step5A-compatible observations and disjoint whole-track partition."""
from collections import defaultdict
from hashlib import sha256

import cv2
import numpy as np


class Tracks:
    def __init__(self):
        self.parent = {}

    def root(self, a):
        self.parent.setdefault(a, a)
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def join(self, a, b):
        a, b = self.root(a), self.root(b)
        if a != b:
            self.parent[max(a,b)] = min(a,b)


def pnp(uv, points, keep, cfg):
    """The Step5A j-to-i PnP procedure, with an explicit feature membership mask."""
    idx = np.flatnonzero(keep)
    result = dict(accepted=False, inliers=0, ratio=0., rmse=None, valid_source=int(len(idx)))
    if len(idx) < 4:
        return result, np.empty(0, dtype=int), None
    p, xy = points[idx], uv[idx] + .5
    pin = cfg['PnP']
    ok, rvec, tvec, consensus = cv2.solvePnPRansac(
        p, xy, cfg['K'], None, iterationsCount=pin['iterations'],
        reprojectionError=pin['reprojection_threshold_px'], confidence=pin['confidence'],
        flags=cv2.SOLVEPNP_EPNP)
    if not ok or consensus is None or len(consensus) < 4:
        return result, np.empty(0, dtype=int), None
    inliers = consensus.ravel()
    ok, rvec, tvec = cv2.solvePnP(p[inliers],xy[inliers],cfg['K'],None,rvec,tvec,True,
                                 flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return result, np.empty(0, dtype=int), None
    R = cv2.Rodrigues(rvec)[0]
    Z = np.eye(4)
    Z[:3,:3], Z[:3,3] = R, tvec.ravel()
    projection = cv2.projectPoints(p[inliers],rvec,tvec,cfg['K'],None)[0].reshape(-1,2)
    rmse = np.sqrt(np.mean(np.sum((projection-xy[inliers])**2,axis=1)))
    ratio = len(inliers)/len(idx)
    accepted = (len(inliers)>=pin['minimum_inliers'] and ratio>=pin['minimum_inlier_ratio']
                and np.isfinite(Z).all() and np.isfinite(rmse) and
                np.max(np.abs(R.T@R-np.eye(3)))<=1e-8 and abs(np.linalg.det(R)-1)<=1e-8)
    result.update(accepted=bool(accepted),inliers=len(inliers),ratio=ratio,rmse=float(rmse))
    return result, idx[inliers], Z if accepted else None


def trajectory(scene, split, tid, frames, features, cfg, protocol, step5a_match, step5a):
    tracks = Tracks()
    # Same rounded pixel conservatively joins pyramid detections at that location.
    for frame in frames:
        frame_id=frame['frame_id']
        pixel_to_node={}
        for k,coord in enumerate(features[frame_id]['uv']):
            node=(frame_id,k)
            pixel=tuple(np.rint(coord).astype(int))
            if pixel in pixel_to_node:
                tracks.join(node,pixel_to_node[pixel])
            else:
                pixel_to_node[pixel]=node
    matches=[]
    for offset in cfg['pairs']['offsets']:
        for x,y in zip(frames,frames[offset:]):
            i,j=x['frame_id'],y['frame_id']
            assert y['trajectory_frame']-x['trajectory_frame']==offset
            ij=step5a_match.mutual_ratio(features[i]['desc'],features[j]['desc'],cfg['ORB']['ratio'])
            pair=np.asarray([(m.queryIdx,m.trainIdx) for m in ij],dtype=int).reshape(-1,2)
            for a,b in pair:
                tracks.join((i,int(a)),(j,int(b)))
            matches.append((i,j,offset,pair))
    components=defaultdict(list)
    for node in tracks.parent:
        components[tracks.root(node)].append(node)
    assignment={}
    for root,members in components.items():
        numbers=';'.join(f'{i}:{j}' for i,j in sorted(members))
        salt=protocol['salt']
        h=sha256(f'{salt}|{scene}|{split}|{tid}|{numbers}'.encode()).hexdigest()
        assignment[root]=(int(h[:16],16)/2**64 <protocol['A_fraction'],h)

    ids_A,ids_B=set(),set()
    rows=[]; graphs={k:[] for k in ('full','A')}
    membership=[]; arrays={}
    for i,j,offset,pair in matches:
        edge_id=f'{i:06}_{j:06}'
        prefix=f'{scene}_{edge_id}'
        f,g=features[i],features[j]
        target_uv,source_uv=f['uv'][pair[:,0]],g['uv'][pair[:,1]]
        pi,vi=f['points'][pair[:,0]],f['valid'][pair[:,0]]
        pj,vj=g['points'][pair[:,1]],g['valid'][pair[:,1]]
        comps=[]
        for a,b in pair:
            u,v=tracks.root((i,int(a))),tracks.root((j,int(b)))
            assert u==v
            comps.append(assignment[u])
        mask=np.array([a for a,_ in comps],dtype=bool)
        ids_A.update(h for a,h in comps if a)
        ids_B.update(h for a,h in comps if not a)
        full,_,z_full=pnp(target_uv,pj,vj,cfg)
        a,ins,z_a=pnp(target_uv,pj,vj&mask,cfg)
        a_geometry=ins[vi[ins]] if a['accepted'] else np.empty(0,dtype=int)
        b_geometry=np.flatnonzero(~mask&vi&vj)
        assert not set(a_geometry)&set(b_geometry) and mask[ins].all()
        edge=dict(frame_i=i,frame_j=j,edge_id=edge_id,split=split,trajectory_id=tid,
                  temporal_offset=offset,edge_weight=1.)
        for key,z in [('full',z_full),('A',z_a)]:
            if z is not None:
                graphs[key].append(dict(edge,T_ij_obs=z.tolist()))
        row=dict(scene=scene,split=split,trajectory_id=tid,edge_id=edge_id,offset=offset,
                 descriptor_matches=len(pair),A_matches=int(mask.sum()),B_matches=int((~mask).sum()),
                 valid_depth_fraction=float(vj.mean()) if len(pair) else None,
                 A_geometry_points=len(a_geometry),B_geometry_points=len(b_geometry),
                 **{f'{key}_{k}':v for key,d in [('full',full),('A',a)] for k,v in d.items()})
        rows.append(row)
        # Arrays and keypoint membership are kept locally. The lightweight index links artifacts to the rule.
        arrays.update({prefix+'_pair':pair,prefix+'_component_hash':np.array([h for _,h in comps],dtype='U64'),
                       prefix+'_maskA':mask,prefix+'_A_geom':a_geometry,prefix+'_B_eval':b_geometry,
                       prefix+'_A_pnp_inliers':ins,prefix+'_uv_i':target_uv,prefix+'_uv_j':source_uv,
                       prefix+'_xyz_i':pi,prefix+'_xyz_j':pj,prefix+'_depth_valid':np.column_stack([vi,vj])})
        membership.append(dict(edge_id=edge_id,array_prefix=prefix,A_matches=row['A_matches'],B_matches=row['B_matches'],
                               A_geometry=len(a_geometry),B_evaluation=len(b_geometry)))
    assert not ids_A&ids_B
    info=dict(scene=scene,split=split,trajectory=tid,A_components=len(ids_A),B_components=len(ids_B),
              cross_split_components=0,edges=membership)
    for key,edges in graphs.items():
        all_ids=[f['frame_id'] for f in frames]
        chain=step5a.chain(frames,edges)
        clusters=step5a.components(all_ids,edges)
        info[key]=dict(chain_nodes=list(chain),edges=len(edges),components=clusters,
                       B_supported_accepted_edges=sum(row[key+'_accepted'] and row['B_geometry_points']>0 for row in rows))
    return rows, graphs, info, arrays


def feature_cache(frames,root,cfg,matcher):
    settings={k:v for k,v in cfg['ORB'].items() if k not in ('matching','ratio','distance')}
    orb=matcher.orb_from(settings)
    result={}
    for f in frames:
        image=cv2.imread(str(root/f['rgb']),cv2.IMREAD_GRAYSCALE)
        depth=np.load(root/f['depth'],allow_pickle=False)
        assert image.shape==depth.shape==(cfg['height'],cfg['width'])
        kp,desc=orb.detectAndCompute(image,None)
        uv=np.array([k.pt for k in kp],dtype=float).reshape(-1,2)
        p,valid=matcher.lift_source(uv,depth,cfg['K'],*cfg['depth']['range_m'])
        result[f['frame_id']]=dict(uv=uv,desc=desc,points=p,valid=valid)
    return result
