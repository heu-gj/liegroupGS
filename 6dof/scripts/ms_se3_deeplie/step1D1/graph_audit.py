"""Frozen-edge, GT-free geometric information audit. No registration, filtering or optimization."""
from common import *
import numpy as np
BASE=ROOT/'6dof/outputs/se3_deeplie_crossview_loop_v1'
SD=torch.tensor([math.radians(5)]*3+[.05]*3,dtype=DT)

def dist(z):
    z=np.asarray(z,dtype=float)
    return dict(n=len(z),min=float(z.min()),median=float(np.median(z)),mean=float(z.mean()),p90=float(np.quantile(z,.9)),p95=float(np.quantile(z,.95)),max=float(z.max())) if len(z) else dict(n=0)
def hspectrum(H):
    e=torch.linalg.eigvalsh((H+H.T)/2);cut=max(1e-9,float(e.max())*1e-10);nz=e>cut
    return dict(dimension=H.shape[0],rank=int(nz.sum()),nullity=int((~nz).sum()),threshold=cut,eigenvalues=val(e),min_positive=float(e[nz].min()) if nz.any() else None,max_eigenvalue=float(e.max()),positive_condition=float(e[nz].max()/e[nz].min()) if nz.any() else None,significant_negative=int((e < -cut).sum()))
def main():
    setup();manifest=read(BASE/'rgbd_relative_pose_manifest.json');edges=manifest['edges'];index=read(BASE/'config/train_RGBD_only.json');ids=[f['frame_id'] for f in index['frames']];lookup={v:i for i,v in enumerate(ids)}
    obs=torch.tensor([e['T_ij_obs'] for e in edges]);assert not manifest['GT_or_noisy_pose_used_for_matching_or_measurement']
    lock=read(BASE/'observations/observation_lock.json');assert sha(BASE/'rgbd_relative_pose_manifest.json')==lock['manifest_sha256']
    # The legacy bundle also contains Gaussian arrays, deserialized read-only and discarded immediately.
    initpath=ROOT/'6dof/outputs/se3_deeplie_gs_local_v1/audit/shared_initialization.pt'
    bundle=torch.load(initpath,map_location='cpu',weights_only=True);initial=bundle['noisy_train_c2w'].double();assert bundle['train_frame_ids']==ids;del bundle
    initial_raw=initial.clone();u,_,vh=torch.linalg.svd(initial[:,:3,:3]);sign=torch.ones(len(initial),3);sign[:,-1]=torch.linalg.det(u@vh);rotation=(u*sign[:,None,:])@vh;initial=from_rt(rotation,initial[:,:3,3])
    write('noisy_pose_precision_adapter.json',dict(source_SHA256=sha(initpath),raw_orthogonality_max_error=float((initial_raw[:,:3,:3].transpose(-1,-2)@initial_raw[:,:3,:3]-torch.eye(3)).abs().max()),rotation_entry_max_correction=float((initial_raw[:,:3,:3]-rotation).abs().max()),translation_change=float((initial_raw[:,:3,3]-initial[:,:3,3]).abs().max()),operation='float64 polar projection on a disposable audit copy, to remove historical float32 roundoff only',history_state_modified=False,optimizer_steps=0,not_an_optimization_result=True))
    graph=read(BASE/'graph_feasibility.json')['augmented_4C'];N=len(ids);H=torch.zeros(6*N,6*N);Hscalar=torch.zeros_like(H);rows=[];allmatches=[]
    Jall=[];Wgeom=[];Wscalar=[]
    sigma_floor=.005
    write('graph_information_protocol.json',dict(source_manifest_sha256=sha(BASE/'rgbd_relative_pose_manifest.json'),source_noisy_pose_sha256=sha(initpath),source_edges=len(edges),nodes=N,
      metric='fixed-inlier isotropic point-to-point Gauss-Newton surrogate at measured Oij; no semantic correctness guarantee or calibrated covariance claim',
      point_residual='Oij Pj-Pi in camera i, right observation perturbation Oij Exp(delta_omega_v)',
      normalized_scale=val(SD),local_information='Iu=sum (R[-hat(Pj)*theta,.05 I])^T (...) / sigma^2; multiply historical quality scalar only for graph spectrum',
      sigma='max(0.005m, sqrt(sum||inlier_error||^2/max(3*n-6,1))) using frozen RGB-D inliers; not fitted using GT',
      graph_state='historical noisy camera matrices; disposable float64 polar rotation copy repairs documented float32 roundoff; no solve/pose optimization/robust fitting',
      meaningful_rank='full 6x6 edge information plus 6N graph Hessian; scalar Laplacian is insufficient',edges_filtered=False,weights_changed_in_history=False,GT_read=False))
    zero=torch.zeros(6)
    for k,e in enumerate(edges):
        p=Path(e['match_file']);z=np.load(p,allow_pickle=False);mask=z['inliers'].astype(bool);Pi=torch.tensor(z['Pi'][mask],dtype=DT);Pj=torch.tensor(z['Pj'][mask],dtype=DT);o=obs[k]
        residual=(o[:3,:3]@Pj.T).T+o[:3,3]-Pi
        sigma=max(sigma_floor,math.sqrt(float(residual.square().sum())/max(3*len(Pj)-6,1)))
        B=o[:3,:3]@torch.cat((-hat3(Pj)*SD[0],torch.eye(3).expand(len(Pj),3,3)*SD[3]),-1)
        W=torch.einsum('nki,nkj->ij',B,B)/(sigma*sigma)
        i,j=lookup[e['i']],lookup[e['j']];Ti,Tj=initial[i],initial[j];g=inverse(Ti)@Tj;E=inverse(o)@g
        Jbody=torch.autograd.functional.jacobian(lambda u:se3_log(E@se3_exp(u*SD))/SD,zero,vectorize=True)
        A=adjoint(inverse(g))*SD[None,:]/SD[:,None]
        Ji=-Jbody@A;Jj=Jbody;weight=e['quality_weight']
        for tgt,ww in [(H,W*weight),(Hscalar,torch.eye(6)*weight)]:
            si=slice(6*i,6*i+6);sj=slice(6*j,6*j+6)
            tgt[si,si]+=Ji.T@ww@Ji;tgt[sj,sj]+=Jj.T@ww@Jj;tgt[si,sj]+=Ji.T@ww@Jj;tgt[sj,si]+=Jj.T@ww@Ji
        sv=spectral(B.reshape(-1,6)/sigma);r=(residual.square().sum(-1).mean()).sqrt()
        rows.append(dict(edge_id=e['edge_id'],pair_type=e['pair_type'],i=e['i'],j=e['j'],inliers=len(Pj),valid_depth_correspondences=len(z['Pi']),raw_mutual_matches=e.get('mutual_ratio_matches'),
          depth_valid_correspondence_fraction=len(z['Pi'])/e['mutual_ratio_matches'] if e.get('mutual_ratio_matches',0) else None,
          inlier_ratio=e['inlier_ratio'],stored_inlier_RMSE_m=e['inlier_RMSE_m'],recomputed_inlier_RMSE_m=float(r),pixel_spread=e['pixel_inlier_hull_fraction'],
          quality_weight=weight,noise_sigma_surrogate_m=sigma,local_information_rank=sv['numeric_rank'],local_J_condition=sv['condition_full_input'],local_information_eigenvalues=val(torch.linalg.eigvalsh(W)),
          local_information_condition=sv['condition_full_input']**2 if sv['condition_full_input'] is not None else None,
          spatial_overlap_fraction='not_available: inlier ratio/pixel hull are correspondence support proxies, not dense visibility overlap',calibrated_covariance='not_available',GT_used=False))
        allmatches.append(dict(path=str(p),sha256=sha(p),size=p.stat().st_size));Jall.append(torch.cat((Ji,Jj),-1));Wgeom.append(W*weight);Wscalar.append(torch.eye(6)*weight)
        if k%300==0:print('GRAPH INFORMATION',k,'/',len(edges),flush=True)
    # Gauge basis: same world left motion expressed in each camera right-local coordinates.
    V=torch.cat([adjoint(inverse(t))*SD[None,:]/SD[:,None] for t in initial]);gauge_error=float((H@V).norm()/max(float(H.norm()*V.norm()),1e-12))
    anchorids=graph['anchors_frame_ids'];anchors=[lookup[v] for v in anchorids];free=[k for k in range(6*N) if k//6 not in anchors];onefree=[k for k in range(6*N) if k//6!=lookup[0]]
    spectra=dict(unanchored_geometry=hspectrum(H),unanchored_scalar_weight=hspectrum(Hscalar),one_anchor_geometry=hspectrum(H[onefree][:,onefree]),one_anchor_per_component_geometry=hspectrum(H[free][:,free]))
    summary=dict(existing_edges=len(edges),nodes=N,component_count=graph['component_count'],component_sizes=graph['component_sizes'],isolated_ids=graph['isolated_ids'],
       information_rank_counts={str(r):sum(e['local_information_rank']==r for e in rows) for r in sorted({e['local_information_rank'] for e in rows})},
       local_information_condition=dist([e['local_information_condition'] for e in rows if e['local_information_condition'] is not None]),
       local_noise_sigma_m=dist([e['noise_sigma_surrogate_m'] for e in rows]),inlier_RMSE_reproduction_max_error=max(abs(e['stored_inlier_RMSE_m']-e['recomputed_inlier_RMSE_m']) for e in rows),
       depth_valid_correspondence_fraction=dist([e['depth_valid_correspondence_fraction'] for e in rows if e['depth_valid_correspondence_fraction'] is not None]),
       inlier_ratio=dist([e['inlier_ratio'] for e in rows]),pixel_spread=dist([e['pixel_spread'] for e in rows]),
       gauge_dimension_topological_lower_bound=6*graph['component_count'],gauge_HV_relative_residual=gauge_error,anchor_policy='minimum ID per component fixed to exact noisy initial pose; no GT',anchor_ids=anchorids,
       spectra=spectra,semantic_outlier_detection='not_run: frozen inlier information can be rank6 for a wrong correspondence; rank does not establish correct geometry',
       actual_calibrated_information='not_available: surrogate ignores correspondences/depth correlation, heteroscedasticity and discrete match ambiguity',
       optimization='not_run',edge_selection='not_run',new_observations='not_run',raw_RGBD_extraction='not_run',Gaussian_state='existing bundle deserialized read-only only to recover noisy cameras; Gaussian arrays discarded, no rendering/updates',source_inputs=dict(manifest=str(BASE/'rgbd_relative_pose_manifest.json'),initialization=str(initpath)))
    assert summary['inlier_RMSE_reproduction_max_error']<1e-9
    assert spectra['unanchored_geometry']['nullity']>=24 and spectra['one_anchor_geometry']['nullity']>=18
    assert spectra['one_anchor_per_component_geometry']['rank']==len(free)
    write('graph_numerical_precision_diagnostic.json',dict(gauge_HV_relative_residual=gauge_error,initial_rotation_orthogonality_max_error=float((initial[:,:3,:3].transpose(-1,-2)@initial[:,:3,:3]-torch.eye(3)).abs().max()),initial_rotation_determinant_max_error=float((torch.linalg.det(initial[:,:3,:3])-1).abs().max()),spectrum_nullities={k:v['nullity'] for k,v in spectra.items()},strict_gauge_tolerance=1e-10))
    assert gauge_error<1e-10
    write('graph_information_audit.json',summary);csvwrite('observation_information_per_edge.csv',rows)
    write('RGBD_match_inputs.json',dict(files=allmatches,not_GT=True,used_only_for_information_audit=True))
    torch.save(dict(J_edge_normalized=torch.stack(Jall),information_edge_surrogate=torch.stack(Wgeom),H=H,Hscalar=Hscalar,frame_ids=ids,edges=[dict(id=e['edge_id'],i=e['i'],j=e['j']) for e in edges]),OUT/'graph_information_tensors.pt')
    print('GRAPH AUDIT COMPLETE',summary['information_rank_counts'],{k:(v['rank'],v['nullity'],v['positive_condition']) for k,v in spectra.items()},flush=True)
if __name__=='__main__':main()
