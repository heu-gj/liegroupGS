import time
from collections import defaultdict

import cv2
import numpy as np

from common import *


def orb_from(cfg):
    x=dict(cfg)
    x['scoreType']=cv2.ORB_HARRIS_SCORE
    return cv2.ORB_create(**x)


def mutual_ratio(desc_i, desc_j, ratio):
    if desc_i is None or desc_j is None or min(len(desc_i),len(desc_j))<2:
        return []
    bf=cv2.BFMatcher(cv2.NORM_HAMMING)
    fw=bf.knnMatch(desc_i,desc_j,k=2); rv=bf.knnMatch(desc_j,desc_i,k=2)
    back={a.queryIdx:a.trainIdx for pair in rv if len(pair)==2 for a,b in [pair] if a.distance<ratio*b.distance}
    return [a for pair in fw if len(pair)==2 for a,b in [pair] if a.distance<ratio*b.distance and back.get(a.trainIdx)==a.queryIdx]


def lift_source(uv, depth, K, lo, hi):
    xy=np.rint(uv).astype(int); h,w=depth.shape
    inbounds=(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)
    z=np.full(len(uv),np.nan)
    z[inbounds]=depth[xy[inbounds,1],xy[inbounds,0]]
    valid=inbounds&np.isfinite(z)&(z>=lo)&(z<=hi)
    homog=np.column_stack([uv[:,0]+.5,uv[:,1]+.5,np.ones(len(uv))])
    P=(homog@np.linalg.inv(K).T)*z[:,None]
    return P,valid


def hull_fraction(uv, width, height):
    return float(cv2.contourArea(cv2.convexHull(uv.astype(np.float32)))/(width*height)) if len(uv)>=3 else 0.0


def main():
    cv2.setNumThreads(2)
    cfg=read_json(OUT/'protocol_lock.json'); index=read_json(OUT/'estimator_input_train_val_rgbd_only.json')
    hashes=read_json(OUT/'source_hashes.json')
    assert hashes['sources'][str(OUT.relative_to(ROOT)/'protocol_lock.json')]==sha256(OUT/'protocol_lock.json')
    assert not index['pose_fields_included'] and not index['test_frames_included']
    assert set(f['split'] for f in index['frames'])=={'train','val'}
    K=np.asarray(index['K'],float); width=index['width']; height=index['height']; ocfg=cfg['ORB']; pcfg=cfg['PnP']; dcfg=cfg['depth']
    orb=orb_from({k:v for k,v in ocfg.items() if k not in ('matching','ratio','distance')})
    features={}; start=time.monotonic()
    for n,f in enumerate(index['frames']):
        image=cv2.imread(str(DATA/f['rgb']),cv2.IMREAD_GRAYSCALE)
        depth=np.load(DATA/f['depth'])
        if image.shape!=(height,width) or depth.shape!=(height,width): raise RuntimeError('shape mismatch')
        kp,desc=orb.detectAndCompute(image,None)
        features[f['frame_id']]={'image':image,'depth':depth,'kp':kp,'uv':np.array([x.pt for x in kp],float).reshape(-1,2),'desc':desc}
    groups=defaultdict(list)
    for f in index['frames']:groups[(f['split'],f['trajectory_id'])].append(f)
    candidates=[]
    for (split,traj),frames in sorted(groups.items()):
        frames=sorted(frames,key=lambda x:x['trajectory_frame'])
        for off in cfg['pairs']['offsets']:
            for a,b in zip(frames,frames[off:]):
                if b['trajectory_frame']-a['trajectory_frame']!=off: raise RuntimeError('trajectory gap')
                candidates.append((split,traj,off,a['frame_id'],b['frame_id']))
    if sum(c[0]=='train' for c in candidates)!=546 or sum(c[0]=='val' for c in candidates)!=117: raise RuntimeError('candidate count')
    rows=[]; accepted=[]; example_saved=set()
    for number,(split,traj,off,i,j) in enumerate(candidates):
        fi,fj=features[i],features[j]
        matches=mutual_ratio(fi['desc'],fj['desc'],ocfg['ratio'])
        rec={'edge_id':f'{i:06d}_{j:06d}','split':split,'trajectory_id':traj,'frame_i':i,'frame_j':j,'temporal_offset':off,
             'keypoints_i':len(fi['kp']),'keypoints_j':len(fj['kp']),'descriptor_matches':len(matches),
             'valid_depth_matches':0,'pnp_inliers':0,'inlier_ratio':0.0,'reprojection_rmse_px':None,
             'inlier_hull_fraction_i':0.0,'inlier_hull_fraction_j':0.0,'icp_fitness':None,'icp_rmse':None,
             'accepted':False,'rejection_reason':None,'GT_used':False}
        if matches:
            uv_i=fi['uv'][[m.queryIdx for m in matches]]; uv_j=fj['uv'][[m.trainIdx for m in matches]]
            Pj,valid=lift_source(uv_j,fj['depth'],K,*dcfg['range_m'])
            matches_valid=[m for m,v in zip(matches,valid) if v]
            Pj=Pj[valid]; uv_i=uv_i[valid]; uv_j=uv_j[valid]; rec['valid_depth_matches']=len(Pj)
        else:
            Pj=np.empty((0,3));uv_i=np.empty((0,2));uv_j=np.empty((0,2))
        if len(Pj)<4:
            rec['rejection_reason']='fewer_than_4_valid_depth_matches'
        else:
            # +0.5 puts target image observations in the same explicit pixel-centre convention as K.
            ok,rvec,tvec,inlier=cv2.solvePnPRansac(Pj.astype(np.float64),(uv_i+.5).astype(np.float64),K,None,
                iterationsCount=pcfg['iterations'],reprojectionError=pcfg['reprojection_threshold_px'],
                confidence=pcfg['confidence'],flags=cv2.SOLVEPNP_EPNP)
            inds=np.array([],dtype=int) if inlier is None else inlier.ravel()
            if ok and len(inds)>=4:
                ok2,rvec,tvec=cv2.solvePnP(Pj[inds].astype(np.float64),(uv_i[inds]+.5).astype(np.float64),K,None,rvec,tvec,True,flags=cv2.SOLVEPNP_ITERATIVE)
                R,_=cv2.Rodrigues(rvec); T=np.eye(4);T[:3,:3]=R;T[:3,3]=tvec.ravel()
                proj,_=cv2.projectPoints(Pj[inds],rvec,tvec,K,None); err=np.linalg.norm(proj.reshape(-1,2)-(uv_i[inds]+.5),axis=1)
                rec.update(pnp_inliers=len(inds),inlier_ratio=float(len(inds)/len(Pj)),reprojection_rmse_px=float(np.sqrt(np.mean(err**2))),
                           inlier_hull_fraction_i=hull_fraction(uv_i[inds],width,height),inlier_hull_fraction_j=hull_fraction(uv_j[inds],width,height))
                reasons=[]
                if len(inds)<pcfg['minimum_inliers']: reasons.append('minimum_inliers')
                if rec['inlier_ratio']<pcfg['minimum_inlier_ratio']: reasons.append('minimum_inlier_ratio')
                if not np.isfinite(T).all(): reasons.append('nonfinite_transform')
                orth=float(np.max(np.abs(R.T@R-np.eye(3)))); det=float(np.linalg.det(R))
                rec.update(rotation_orthogonality_max_abs=orth,rotation_det=det)
                if orth>1e-8 or abs(det-1)>1e-8: reasons.append('invalid_rotation')
                if not reasons:
                    rec.update(accepted=True,rejection_reason=None,T_ij_obs=T.tolist(),edge_weight=1.0)
                    accepted.append(rec.copy())
                    if split not in example_saved:
                        canvas=cv2.drawMatches(fi['image'],fi['kp'],fj['image'],fj['kp'],[matches_valid[k] for k in inds],None,flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
                        cv2.imwrite(str(OUT/'figures'/f'orb_pnp_matches_{split}.png'),canvas)
                        Pi_all,pi_valid=lift_source(uv_i,fi['depth'],K,*dcfg['range_m'])
                        np.savez_compressed(OUT/'observations'/f'example_3d_matches_{split}.npz',Pj=Pj[inds],Pi=Pi_all[inds],Pi_valid=pi_valid[inds],uv_i=uv_i[inds],uv_j=uv_j[inds],T_i_from_j=T)
                        example_saved.add(split)
                else: rec['rejection_reason']=';'.join(reasons)
            else: rec['rejection_reason']='solvePnPRansac_failed_or_too_few_inliers'
        rows.append(rec)
        if number%100==0: print('EDGE',number+1,'/',len(candidates),'accepted',len(accepted),flush=True)
    # This hash freezes observations before any GT pose is loaded by the later evaluation program.
    write_csv(OUT/'rgbd_edge_statistics.csv',[{k:v for k,v in r.items() if k!='T_ij_obs'} for r in rows])
    manifest={'protocol_sha256':sha256(OUT/'protocol_lock.json'),'estimator_input_sha256':sha256(OUT/'estimator_input_train_val_rgbd_only.json'),
              'coordinate_tests_sha256':sha256(OUT/'coordinate_convention_tests.json'),'GT_loaded':False,'test_loaded':False,
              'candidate_count':len(rows),'accepted_count':len(accepted),'opencv_version':cv2.__version__,'open3d_used':False,
              'seconds':time.monotonic()-start,'edges':accepted,'attempts':rows}
    write_json(OUT/'observations/rgbd_edge_manifest.json',manifest)
    lock={'manifest_sha256':sha256(OUT/'observations/rgbd_edge_manifest.json'),'statistics_sha256':sha256(OUT/'rgbd_edge_statistics.csv'),
          'accepted_edge_ids':[e['edge_id'] for e in accepted],'frozen_before_GT_evaluation':True,
          'GT_used_for_matching_PnP_selection_weighting_or_optimization':False}
    write_json(OUT/'observations/observation_lock.json',lock)
    print('OBSERVATIONS_FROZEN',len(accepted),'/',len(rows),lock['manifest_sha256'])

if __name__=='__main__': main()
