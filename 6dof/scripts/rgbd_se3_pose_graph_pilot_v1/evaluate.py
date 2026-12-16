from collections import defaultdict, deque
import math

import numpy as np
from scipy.optimize import least_squares

from common import *


SCALE=np.array([.05,.05,.05,math.radians(5),math.radians(5),math.radians(5)])


def components(nodes, edges):
    adj={n:set() for n in nodes}
    for e in edges: adj[e['frame_i']].add(e['frame_j']);adj[e['frame_j']].add(e['frame_i'])
    out=[]; seen=set()
    for n in nodes:
        if n in seen: continue
        q=[n];seen.add(n);part=[]
        while q:
            a=q.pop();part.append(a)
            for b in adj[a]:
                if b not in seen:seen.add(b);q.append(b)
        out.append(sorted(part))
    return sorted(out,key=lambda x:(-len(x),x[0]))


def chain(frames, edges):
    frames=sorted(frames,key=lambda f:f['trajectory_frame']); by={(e['frame_i'],e['frame_j']):e for e in edges if e['temporal_offset']==1}
    X={frames[0]['frame_id']:np.eye(4)}
    for a,b in zip(frames,frames[1:]):
        key=(a['frame_id'],b['frame_id'])
        if key not in by: break
        X[b['frame_id']]=X[a['frame_id']]@np.asarray(by[key]['T_ij_obs'])
    return X


def optimize_graph(chain_X, edges):
    ids=sorted(chain_X)
    lookup={v:i for i,v in enumerate(ids)}
    used=[e for e in edges if e['frame_i'] in lookup and e['frame_j'] in lookup]
    initial=np.stack([chain_X[i] for i in ids])
    def poses(x):
        delta=np.zeros((len(ids),6));delta[1:]=x.reshape(-1,6)
        return initial@np_exp(delta)
    def residual(x):
        X=poses(x);vals=[]
        for e in used:
            i,j=lookup[e['frame_i']],lookup[e['frame_j']];Z=np.asarray(e['T_ij_obs'])
            vals.append(np_log(np_inv(Z)@np_inv(X[i])@X[j])/SCALE)
        return np.concatenate(vals) if vals else np.empty(0)
    x0=np.zeros((len(ids)-1)*6)
    if len(ids)<=1 or not used:
        return ids,initial,None,np.empty(0),np.empty(0),used
    before=residual(x0)
    fit=least_squares(residual,x0,method='trf',jac='2-point',loss='huber',f_scale=1.0,max_nfev=500,xtol=1e-10,ftol=1e-10,gtol=1e-10)
    after=residual(fit.x)
    return ids,poses(fit.x),fit,before,after,used


def metrics(method,split,traj,ids,X,gt_by_id):
    gt=np.stack([gt_by_id[i] for i in ids]); pred=np.stack([gt[0]@x for x in X])
    dt,t,r=pose_error_rows(pred,gt)
    rpe_t=[];rpe_r=[]
    for k in range(len(ids)-1):
        gp=np_relative(gt[k],gt[k+1]);pp=np_relative(pred[k],pred[k+1]);rr=np_log(np_inv(gp)@pp)
        rpe_t.append(np.linalg.norm(rr[:3]));rpe_r.append(float(rot_error_deg(gp[:3,:3],pp[:3,:3])))
    path=sum(np.linalg.norm(gt[k+1,:3,3]-gt[k,:3,3]) for k in range(len(gt)-1))
    endpoint_t=float(t[-1]);endpoint_r=float(r[-1])
    return {'method':method,'split':split,'trajectory_id':traj,'recovered_frames':len(ids),'total_frames':15,'recovered_fraction':len(ids)/15,
            'translation_ATE_RMSE_m':float(np.sqrt(np.mean(t*t))),'translation_ATE_MAE_m':float(t.mean()),
            'rotation_ATE_RMSE_deg':float(np.sqrt(np.mean(r*r))),'rotation_ATE_MAE_deg':float(r.mean()),
            'x_RMSE_m':float(np.sqrt(np.mean(dt[:,0]**2))),'y_RMSE_m':float(np.sqrt(np.mean(dt[:,1]**2))),'z_RMSE_m':float(np.sqrt(np.mean(dt[:,2]**2))),
            'RPE_translation_RMSE_m':float(np.sqrt(np.mean(np.square(rpe_t)))) if rpe_t else None,
            'RPE_rotation_RMSE_deg':float(np.sqrt(np.mean(np.square(rpe_r)))) if rpe_r else None,
            'endpoint_translation_drift_m':endpoint_t,'endpoint_rotation_drift_deg':endpoint_r,
            'GT_path_length_m':float(path),'translation_drift_per_m':float(endpoint_t/path) if path>0 else None,
            'alignment':'first_GT_frame_only','multipoint_alignment':False}


def main():
    lock=read_json(OUT/'observations/observation_lock.json')
    if sha256(OUT/'observations/rgbd_edge_manifest.json')!=lock['manifest_sha256']: raise RuntimeError('observation manifest changed')
    if not lock['frozen_before_GT_evaluation']: raise RuntimeError('observations not frozen')
    manifest=read_json(OUT/'observations/rgbd_edge_manifest.json'); edges=manifest['edges']
    # This is the first program in the pipeline that reads train/val GT poses.
    full=read_json(DATA/'transforms.json')
    frames=[f for f in full['frames'] if f['split'] in ('train','val')]
    if any(f['split']=='test' for f in frames): raise RuntimeError('test loaded')
    gt={f['frame_id']:np.asarray(f['T_c2w'],float) for f in frames}
    groups=defaultdict(list)
    for f in frames:groups[(f['split'],f['trajectory_id'])].append(f)
    # Post-hoc relative-pose scoring; this cannot alter the frozen edge set or weights.
    relrows=[]
    for e in edges:
        zg=np_relative(gt[e['frame_i']],gt[e['frame_j']]);zo=np.asarray(e['T_ij_obs']);err=np_log(np_inv(zg)@zo)
        relrows.append({'split':e['split'],'trajectory_id':e['trajectory_id'],'edge_id':e['edge_id'],'frame_i':e['frame_i'],'frame_j':e['frame_j'],
          'temporal_offset':e['temporal_offset'],'translation_error_m':float(np.linalg.norm(err[:3])),
          'rotation_error_deg':float(rot_error_deg(zg[:3,:3],zo[:3,:3])),
          'rho_x_error_m':float(err[0]),'rho_y_error_m':float(err[1]),'rho_z_error_m':float(err[2]),
          'pnp_inliers':e['pnp_inliers'],'inlier_ratio':e['inlier_ratio'],'reprojection_rmse_px':e['reprojection_rmse_px']})
    write_csv(OUT/'relative_pose_train.csv',[r for r in relrows if r['split']=='train'])
    write_csv(OUT/'relative_pose_val.csv',[r for r in relrows if r['split']=='val'])
    allmetrics=[]; graphrows=[]; obsrows=[]; saved={}
    for (split,traj),fs in sorted(groups.items()):
        fs=sorted(fs,key=lambda x:x['trajectory_frame']);ids_all=[f['frame_id'] for f in fs]
        es=[e for e in edges if e['split']==split and e['trajectory_id']==traj]
        comps=components(ids_all,es); cX=chain(fs,es); chain_ids=sorted(cX)
        chain_arr=np.stack([cX[i] for i in chain_ids]); cm=metrics('chain',split,traj,chain_ids,chain_arr,gt);allmetrics.append(cm)
        pids,pX,fit,before,after,used=optimize_graph(cX,es); pm=metrics('pose_graph',split,traj,pids,pX,gt);allmetrics.append(pm)
        if fit is not None:
            s=np.linalg.svd(fit.jac,compute_uv=False);tol=s[0]*max(fit.jac.shape)*np.finfo(float).eps;rank=int((s>tol).sum());cond=float(s[0]/s[-1]) if s[-1]>tol else None
            H=fit.jac.T@fit.jac;hs=np.linalg.eigvalsh(H);h_rank=int((hs>max(hs[-1]*1e-12,1e-14)).sum());h_cond=float(hs[-1]/hs[0]) if hs[0]>max(hs[-1]*1e-12,1e-14) else None
            axis=np.linalg.norm(fit.jac.reshape(len(before),-1,6),axis=(0,1)) if len(before) else np.zeros(6)
            optinfo={'success':bool(fit.success),'status':int(fit.status),'message':fit.message,'nfev':fit.nfev,'cost':fit.cost,
              'jacobian_rank':rank,'jacobian_columns':fit.jac.shape[1],'jacobian_rows':fit.jac.shape[0],
              'jacobian_condition_number':cond,'jacobian_singular_values':s.tolist(),'information_rank':h_rank,
              'information_dimension':H.shape[0],'information_condition_number':h_cond,'axis_jacobian_norm':axis.tolist()}
        else: optinfo={'success':False,'reason':'insufficient_chain_or_edges'}
        br=before.reshape(-1,6) if len(before) else np.empty((0,6));ar=after.reshape(-1,6) if len(after) else np.empty((0,6))
        graphrows.append({'split':split,'trajectory_id':traj,'nodes':len(ids_all),'accepted_edges':len(es),'offset1_edges':sum(e['temporal_offset']==1 for e in es),
          'offset2_edges':sum(e['temporal_offset']==2 for e in es),'offset3_edges':sum(e['temporal_offset']==3 for e in es),
          'component_count':len(comps),'largest_component_nodes':len(comps[0]),'largest_component_fraction':len(comps[0])/len(ids_all),
          'cycle_rank':len(es)-len(ids_all)+len(comps),'chain_recovered_frames':len(chain_ids),'pose_graph_used_edges':len(used)})
        obsrows.append({'split':split,'trajectory_id':traj,**optinfo,
          'normalized_residual_RMSE_before':float(np.sqrt(np.mean(br*br))) if len(br) else None,
          'normalized_residual_RMSE_after':float(np.sqrt(np.mean(ar*ar))) if len(ar) else None})
        saved[(split,traj)]={'ids':pids,'chain':chain_arr,'pose_graph':pX,'gt':np.stack([gt[i] for i in pids]),'before':br,'after':ar}
    write_csv(OUT/'chain_trajectory_metrics.csv',[r for r in allmetrics if r['method']=='chain'])
    write_csv(OUT/'pose_graph_trajectory_metrics.csv',[r for r in allmetrics if r['method']=='pose_graph'])
    write_csv(OUT/'per_trajectory_results.csv',allmetrics)
    write_csv(OUT/'graph_connectivity.csv',graphrows)
    # Full spectra remain in JSON-compatible cells in this authoritative file.
    write_json(OUT/'jacobian_observability.json',{'per_trajectory':obsrows,'normalization':SCALE.tolist(),'anchor':'first frame fixed','GT_used':False})
    # A compact CSV with scalar observability fields.
    scalar=[]
    for r in obsrows:scalar.append({k:v for k,v in r.items() if not isinstance(v,(list,dict))})
    write_csv(OUT/'jacobian_observability.csv',scalar)
    def macro(method,split):
        rr=[x for x in allmetrics if x['method']==method and x['split']==split]
        keys=['translation_ATE_RMSE_m','translation_ATE_MAE_m','rotation_ATE_RMSE_deg','rotation_ATE_MAE_deg','RPE_translation_RMSE_m','RPE_rotation_RMSE_deg','endpoint_translation_drift_m','endpoint_rotation_drift_deg','translation_drift_per_m']
        return {k:float(np.mean([x[k] for x in rr if x[k] is not None])) for k in keys}
    comparisons=[]
    for split in ('train','val'):
        a,b=macro('chain',split),macro('pose_graph',split);row={'split':split}
        for k in a:row[f'chain_{k}']=a[k];row[f'pose_graph_{k}']=b[k];row[f'pose_graph_gain_pct_{k}']=100*(1-b[k]/a[k]) if a[k] else None
        comparisons.append(row)
    write_csv(OUT/'chain_vs_pose_graph.csv',comparisons)
    # Serialize trajectory arrays for plotting, not as checkpoints or optimization inputs.
    np.savez_compressed(OUT/'observations/trajectory_results.npz',**{f'{s}_{t}_{k}':v for (s,t),d in saved.items() for k,v in d.items() if k in ('chain','pose_graph','gt')})
    eval_lock={'observation_manifest_sha256':lock['manifest_sha256'],'observation_lock_sha256':sha256(OUT/'observations/observation_lock.json'),
               'relative_train_sha256':sha256(OUT/'relative_pose_train.csv'),'relative_val_sha256':sha256(OUT/'relative_pose_val.csv'),
               'test_loaded':False,'GT_use':'posthoc train/val evaluation only','edge_set_or_weight_changed_after_GT':False}
    write_json(OUT/'observations/evaluation_lock.json',eval_lock)
    print('EVALUATION_COMPLETE',comparisons)

if __name__=='__main__':main()
