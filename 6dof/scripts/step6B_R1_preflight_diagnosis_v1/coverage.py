"""Inspect two real RGB-D tracks using the original Step6B PnP pipeline."""
from collections import Counter, defaultdict
from itertools import combinations

import cv2
import numpy as np


class DiagnosticMatcher:
    def __init__(self, baseline, method):
        self.baseline=baseline
        self.method=method

    def orb_from(self, cfg):
        return self.baseline.orb_from(cfg) if self.method=='ORB' else cv2.SIFT_create(nfeatures=1500)

    def lift_source(self, *args):
        return self.baseline.lift_source(*args)

    def initial(self,a,b,ratio):
        if a is None or b is None or min(len(a),len(b))<2:
            return [],0
        distance=cv2.NORM_HAMMING if self.method=='ORB' else cv2.NORM_L2
        bf=cv2.BFMatcher(distance)
        fw=bf.knnMatch(a,b,k=2)
        return [x for pair in fw if len(pair)==2 for x,y in [pair] if x.distance<ratio*y.distance],len(fw)

    def mutual_ratio(self,a,b,ratio):
        if self.method=='ORB':
            return self.baseline.mutual_ratio(a,b,ratio)
        fw,_=self.initial(a,b,ratio)
        rev,_=self.initial(b,a,ratio)
        inv={m.queryIdx:m.trainIdx for m in rev}
        return [m for m in fw if inv.get(m.trainIdx)==m.queryIdx]


def frame_quality(frames,root,cfg,features):
    rgb=[]; depth=[]; rows=[]
    for f in frames:
        image=cv2.imread(str(root/f['rgb']),cv2.IMREAD_GRAYSCALE)
        z=np.load(root/f['depth'],allow_pickle=False)
        assert image.shape==z.shape==(cfg['height'],cfg['width'])
        good=np.isfinite(z)&(z>=cfg['depth']['range_m'][0])&(z<=cfg['depth']['range_m'][1])
        d=z[good]
        grad=np.hypot(cv2.Sobel(image,cv2.CV_32F,1,0,ksize=3),cv2.Sobel(image,cv2.CV_32F,0,1,ksize=3))
        tiles=grad.reshape(6,20,8,20).transpose(0,2,1,3).reshape(48,-1)
        n=int(f['frame_id'])
        assert int((root/f['rgb']).stem)==int((root/f['depth']).stem)==n
        rows.append(dict(frame=n,trajectory_frame=f['trajectory_frame'],shape=list(z.shape),
            depth_dtype=str(z.dtype),invalid_depth_fraction=float(1-good.mean()),
            valid_depth_p05_m=float(np.quantile(d,.05)),valid_depth_median_m=float(np.median(d)),valid_depth_p95_m=float(np.quantile(d,.95)),
            rgb_gray_std=float(image.std()),rgb_gray_mean=float(image.mean()),
            median_gradient=float(np.median(grad)),sharpness_laplacian_variance=float(cv2.Laplacian(image,cv2.CV_32F).var()),
            low_gradient_tile_fraction=float((np.median(tiles,axis=1)<4).mean()),orb_keypoints=len(features[n]['uv']),
            rgb_sha256=f['rgb_sha256'],depth_sha256=f['depth_sha256']))
        rgb.append(image)
        depth.append(z)
    assert [f['trajectory_frame'] for f in frames]==list(range(15))
    return rows,rgb,depth


def appearance_pairs(frames,images):
    thumbs=np.stack([cv2.resize(im,(20,15),interpolation=cv2.INTER_AREA).ravel() for im in images]).astype(float)
    thumbs-=thumbs.mean(axis=1,keepdims=True)
    thumbs/=np.linalg.norm(thumbs,axis=1,keepdims=True).clip(1e-12)
    dist=np.linalg.norm(thumbs[:,None]-thumbs,axis=2)
    pairs=set()
    for i in range(len(images)):
        ordered=sorted((dist[i,j],j) for j in range(len(images)) if abs(i-j)>3)
        for _,j in ordered[:3]:
            pairs.add(tuple(sorted((frames[i]['frame_id'],frames[j]['frame_id']))))
    return pairs


def pair_diagnostics(rows,graphs,arrays,matcher,features,legacy,cfg,pnp,versions,strategies):
    # Join only by deterministic pair IDs, never by a pose.
    accepted={k:{e['edge_id']:np.asarray(e['T_ij_obs']) for e in edges} for k,edges in graphs.items()}
    out=[]
    for r in rows:
        eid=r['edge_id']
        i,j=map(int,eid.split('_'))
        key=r['scene']+'_'+eid
        a,b=features[i],features[j]
        raw,knn=matcher.initial(a['desc'],b['desc'],cfg['ORB']['ratio'])
        pair=arrays[key+'_pair']
        n=len(pair)
        uv=arrays[key+'_uv_i']
        vi,vj=arrays[key+'_depth_valid'].T
        pi,pj=arrays[key+'_xyz_i'],arrays[key+'_xyz_j']
        amask=arrays[key+'_maskA']
        for subset,keep in [('full',vj),('A',vj&amask)]:
            vals,index,z=pnp(uv,pj,keep,cfg)
            assert vals['accepted']==r[f'{subset}_accepted']
            assert vals['inliers']==r[f'{subset}_inliers']
            if z is not None:
                assert np.allclose(z,accepted[subset][eid],atol=1e-10,rtol=0)
            definite=[]
            if len(index)<15:
                definite.append('too_few_source_depth_matches_for_15_inliers' if keep.sum()<15 else 'fewer_than_15_RANSAC_inliers')
            if len(index) and vals['ratio']<cfg['PnP']['minimum_inlier_ratio']:
                definite.append('inlier_ratio')
            if not vals['accepted'] and not definite:
                definite.append('no_finite_valid_rigid_refit')
            if not n:
                definite=['no_mutual_matches']
            select=index[vi[index]]
            svals=np.linalg.svd(pj[index]-pj[index].mean(0),compute_uv=False) if len(index)>=3 else []
            collinear=bool(svals[1]/max(svals[0],1e-12)<.01) if len(svals) else None
            planar=bool(svals[2]/max(svals[0],1e-12)<.01) if len(svals) else None
            uvj=arrays[key+'_uv_j']
            def hull(x):
                if len(index)<3:
                    return None
                return float(cv2.contourArea(cv2.convexHull(x[index].astype(np.float32)))/(cfg['width']*cfg['height']))
            if z is not None and len(select):
                predicted=pj[select]@z[:3,:3].T+z[:3,3]
                depth_error=np.abs(predicted[:,2]-pi[select,2])
                depth_mae=float(depth_error.mean())
                depth_p95=float(np.quantile(depth_error,.95))
            else:
                depth_mae=depth_p95=None
            out.append(dict(scene=r['scene'],trajectory=r['trajectory_id'],matcher=matcher.method,partition=versions,
                edge_id=eid,frame_i=i,frame_j=j,offset=r['offset'],subset=subset,strategies='|'.join(strategies(r)),
                keypoints_i=len(a['uv']),keypoints_j=len(b['uv']),initial_forward_knn=knn,forward_ratio_matches=len(raw),
                mutual_matches=n,subset_matches=int(n if subset=='full' else amask.sum()),
                valid_source_depth_count=int(keep.sum()),valid_both_depth_count=int((keep&vi).sum()),
                independently_assigned_B_matches=int((~amask).sum()),B_eval_depth_points=r['B_geometry_points'],
                inliers=vals['inliers'],inlier_ratio=vals['ratio'],accepted=vals['accepted'],reprojection_rmse_px=vals['rmse'],
                target_hull_fraction=hull(uv),source_hull_fraction=hull(uvj),inlier_3d_singular_values=list(svals),
                near_collinear_diagnostic=collinear,near_planar_diagnostic=planar,
                depth_mae_m_accepted=depth_mae,depth_p95_m_accepted=depth_p95,
                rejection_reason='|'.join(definite)))
    return out


def graph_summary(rows, graphs, frames, step5a):
    ids=[f['frame_id'] for f in frames]
    numbers={r['edge_id']:r for r in rows}
    output={}
    for key,edges in graphs.items():
        components=step5a.components(ids,edges)
        chain=step5a.chain(frames,edges)
        output[key]=dict(edges=len(edges),edge_ids=[e['edge_id'] for e in edges],components=components,
            largest_component=len(components[0]),anchor_component=len(next(x for x in components if ids[0] in x)),
            prefix_chain=len(chain),edges_with_independent_B=sum(numbers[e['edge_id']]['B_eval_depth_points']>0 for e in edges))
    for subset in ('full','A'):
        eligible=[dict(frame_i=r['frame_i'],frame_j=r['frame_j']) for r in rows
                  if r['subset']==subset and r['valid_source_depth_count']>=15]
        max_graph=step5a.components(ids,eligible)
        output[subset]['candidate_count_upper_bound_largest_component']=len(max_graph[0])
        output[subset]['candidate_count_upper_bound_components']=max_graph
    output['coverage_pass']=output['A']['largest_component']>=14 and output['A']['edges_with_independent_B']>0
    return output
