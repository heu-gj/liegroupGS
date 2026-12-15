from common import *

def probes(cfg,data):
 rng=np.random.default_rng(cfg['synthetic_seed']);n=cfg['samples_per_main_category'];x=data['train']['office_0'];ix=np.linspace(0,len(x['poses'])-1,n).astype(int);T=exact_pose(x['poses'][ix]);raw=x['poses'][ix]
 ranges={a:np.array(cfg[a]) for a in ['small_translation_range_m','large_translation_range_m','small_rotation_range_deg','large_rotation_range_deg']}
 def sample(key):return rng.uniform(*ranges[key],size=n)
 lo=sample('small_translation_range_m');hi=sample('large_translation_range_m');lr=sample('small_rotation_range_deg');hr=sample('large_rotation_range_deg')
 ta=rng.normal(size=(n,3));ra=rng.normal(size=(n,3));sets={}
 for name,d,r in [('pure_translation',hi,np.zeros(n)),('pure_rotation',np.zeros(n),hr),('small_t_small_r',lo,lr),('large_t_small_r',hi,lr),('small_t_large_r',lo,hr),('large_t_large_r',hi,hr)]:
  H,xi=perturbation(rng,n,d,r,ta,ra);sets[name]={'Ti':T,'Tj':T@H,'O':H,'factors':H[:,None],'xi':xi,'anchor_indices':ix,'frame_ids':[x['frame_ids'][i] for i in ix]}
 controls={
 'noncommuting_xy_rotations':[(np.zeros(n),hr,[1,0,0],[1,0,0]),(np.zeros(n),hr,[1,0,0],[0,1,0])],
 'rotation_translation_noncommuting':[(np.zeros(n),hr,[1,0,0],[0,0,1]),(hi,np.zeros(n),[1,0,0],[0,1,0])],
 'different_axis_xyz':[(lo,lr,[1,0,0],[1,0,0]),(lo,hr,[0,1,0],[0,1,0]),(lo,hr,[0,0,1],[0,0,1])],
 'near_pi179_179999':[(lo,np.linspace(179,179.999,n),[1,1,0],None)],
 'translation_rotation_alternating':[(lo,np.zeros(n),[1,0,0],[1,0,0]),(np.zeros(n),hr,[1,0,0],[0,1,0]),(hi,np.zeros(n),[0,1,0],[0,1,0])],
 'two_step_small':[(lo,lr,None,None),(lo,lr,None,None)]}
 for name,items in controls.items():
  factors=[];H=torch.eye(4,dtype=torch.float64).expand(n,4,4).clone()
  for d,r,ta2,ra2 in items:
   h,_=perturbation(rng,n,d,r,ta2,ra2);factors.append(h);H=H@h
  sets[name]={'Ti':T,'Tj':T@H,'O':H,'factors':torch.stack(factors,1),'xi':se3_log(H),'anchor_indices':ix,'frame_ids':[x['frame_ids'][i] for i in ix]}
 chains={};nc=cfg['chain_anchor_count'];anchor=exact_pose(x['poses'][np.linspace(0,len(x['poses'])-1,nc).astype(int)])
 for name in cfg['chain_groups']:
  fs=[];prev=None
  for step in range(max(cfg['chain_lengths'])):
   if name=='closed_inverse_pairs' and step%2:fs.append(inverse(prev));continue
   big=name=='large_random';d=rng.uniform(*(cfg['large_translation_range_m'] if big else cfg['small_translation_range_m']),size=nc);r=rng.uniform(*(cfg['large_rotation_range_deg'] if big else cfg['small_rotation_range_deg']),size=nc)
   fixed=name=='small_coherent';h,_=perturbation(rng,nc,d,r,[1,0,0] if fixed else None,[0,0,1] if fixed else None);fs.append(h);prev=h
  chains[name]={'Ti':anchor,'factors':torch.stack(fs,1)}
 torch.save({'sets':sets,'chains':chains},OUT/'raw/exact_synthetic_probes.pt')
 write(OUT/'audit/synthetic_probe_lock.json',{'path':str(OUT/'raw/exact_synthetic_probes.pt'),'sha256':sha(OUT/'raw/exact_synthetic_probes.pt'),'source':'office_0 TRAIN only','quantile_source':'office0/office1 TRAIN same-trajectory','anchor_rounding_max_rotation_adjustment':float((T[:,:3,:3]-raw[:,:3,:3]).abs().max()),'original_data_unchanged':True,'no_RGBD_motion':True})
 return sets,chains

def main():
 torch.set_num_threads(2);cfg=read(CFG/'protocol.json');data=torch.load(PRE/'frozen_data.pt',weights_only=True,map_location='cpu');sets,chains=probes(cfg,data);rows=[];comp=[];gradrows=[];graw={};fds=[]
 for seed in cfg['seeds']:
  for kind in ['A','B','C']:
   m=teacher(kind,seed);S=m.gauge().detach();den=math.sqrt(16);scale=torch.tensor(SCALES,dtype=torch.float64)
   for name,p in sets.items():
    Ti,Tj,O=p['Ti'],p['Tj'],p['O'];zi=enc(m,Ti,S);zj=enc(m,Tj,S);g=Ti@O@inverse(Ti);pred=act(m,g,zi,S);r=zj-pred;motion=(zj-zi).norm(dim=-1);absr=r.norm(dim=-1);hd=O[:,:3,3].norm(dim=-1);ha=angle(O);trueyi=m.reconstruct_pose(zj);actionyi=m.reconstruct_pose(pred)
    for i in range(len(Ti)):
     rows.append({'seed':seed,'kind':kind,'group':name,'sample':i,'anchor_frame_id':p['frame_ids'][i],'steps':p['factors'].shape[1],'translation_m':float(hd[i]),'rotation_deg':float(ha[i]),'t_log_rho_m':float(p['xi'][i,:3].norm()),'Vphi_coupling_m':float((O[i,:3,3]-p['xi'][i,:3]).norm()),'latent_residual_L2':float(absr[i]),'feature_RMS':float(absr[i]/den),'normalized_over_latent_displacement':float(absr[i]/motion[i].clamp_min(1e-12)),'latent_displacement_L2':float(motion[i]),'decoder_transport_vs_exactlatent_translation_m':float((trueyi[i,:3,3]-actionyi[i,:3,3]).norm()),'decoder_transport_vs_exactlatent_rotation_deg':float(rotation_geodesic(trueyi[i,:3,:3],actionyi[i,:3,:3])*180/math.pi),'teacher_decoder_translation_m':float((trueyi[i,:3,3]-Tj[i,:3,3]).norm()),'teacher_decoder_rotation_deg':float(rotation_geodesic(trueyi[i,:3,:3],Tj[i,:3,:3])*180/math.pi),'pose_math_TiO_vsTj_max':float((Ti[i]@O[i]-Tj[i]).abs().max())})
    # Fixed observations, independent endpoint updates. This is the existing mean16 squared equivariance residual.
    u=torch.zeros(len(Ti),2,6,dtype=torch.float64,requires_grad=True)
    def loss_at(v):
     a=Ti@se3_exp(v[:,0]*scale);b=Tj@se3_exp(v[:,1]*scale);rr=residual(m,S,O,a,b);return rr.square().mean(-1)
    lv=loss_at(u);grad=torch.autograd.grad(lv.sum(),u)[0];assert torch.isfinite(grad).all();graw[f'{seed}/{kind}/{name}']={'grad_dimless':grad.detach(),'loss':lv.detach(),'residual':r.detach(),'gradient_loss':'2B equivariance mean16 MSE, B/A diagnostic not trained objective'}
    for endpoint in range(2):
     for axis in range(6):
      gv=grad[:,endpoint,axis];gradrows.append({'seed':seed,'kind':kind,'group':name,'endpoint':['i','j'][endpoint],'axis':['rho_x','rho_y','rho_z','phi_x','phi_y','phi_z'][axis],'axis_unit':'50mm' if axis<3 else '5deg','samples':len(Ti),'loss_mean':float(lv.mean()),'gradient_signed_mean':float(gv.mean()),'gradient_RMS':float(gv.square().mean().sqrt()),'gradient_abs_mean':float(gv.abs().mean()),'gradient_positive_fraction':float((gv>0).double().mean()),'gradient_negative_fraction':float((gv<0).double().mean()),'translation_gradient_norm_mean':float(grad[:,endpoint,:3].norm(dim=-1).mean()),'rotation_gradient_norm_mean':float(grad[:,endpoint,3:].norm(dim=-1).mean()),'parameter_grads_none':True})
    ns=8;idx=torch.arange(ns);a0=Ti[idx];b0=Tj[idx];o0=O[idx]
    def ff(v):return residual(m,S,o0,a0@se3_exp(v[:,0]*scale),b0@se3_exp(v[:,1]*scale)).square().mean(-1)
    gg=grad[idx];fdchecks=[]
    for eps in cfg['FD_eps_dimensionless']:
     ng=torch.zeros_like(gg)
     for e in range(2):
      for ax in range(6):
       v=torch.zeros(ns,2,6,dtype=torch.float64);v[:,e,ax]=eps;ng[:,e,ax]=(ff(v)-ff(-v))/(2*eps)
     err=(ng-gg).abs().amax((1,2));gn=gg.abs().amax((1,2));passed=(err<=cfg['FD_absolute_tolerance']+cfg['FD_relative_tolerance']*gn)
     for i in range(ns):fds.append({'seed':seed,'kind':kind,'group':name,'sample':i,'epsilon':eps,'absolute_max_error':float(err[i]),'relative_error':float(err[i]/gn[i].clamp_min(1e-15)),'max_abs_autograd':float(gn[i]),'passed_absolute_plus_relative':bool(passed[i])})
     fdchecks.append(bool(passed.all()))
    if not all(fdchecks):raise RuntimeError(f'FD failure: {seed}/{kind}/{name}, preserve raw but do not interpret')
    # Group laws separately from encoder closure. Sequential true pose steps, left g_k order.
    cur=Ti;z=zi;M=torch.eye(16,dtype=torch.float64).expand(len(Ti),16,16).clone();cum=torch.eye(4,dtype=torch.float64).expand_as(Ti).clone()
    for k in range(p['factors'].shape[1]):
     h=p['factors'][:,k];nxt=cur@h;gl=nxt@inverse(cur);z=act(m,gl,z,S);M=m.motion_matrix(gl)@M;cur=nxt;cum=cum@h
    G=cur@inverse(Ti);directM=m.motion_matrix(G);idM=m.motion_matrix(torch.eye(4,dtype=torch.float64));invM=m.motion_matrix(inverse(G));back=act(m,inverse(G),enc(m,cur,S),S);right=m.right_motion_matrix(cum);right2=m.right_motion_matrix(inverse(cum))
    comm=0.
    if p['factors'].shape[1]>=2:
     h1,h2=p['factors'][:,0],p['factors'][:,1];comm=float((h1@h2-h2@h1).abs().max())
    comp.append({'seed':seed,'kind':kind,'group':name,'steps':p['factors'].shape[1],'SE3_Exp_Log_roundtrip_max':float((se3_exp(se3_log(O))-O).abs().max()),'SE3_pose_composition_max':float((cur-Tj).abs().max()),'latent_identity_matrix_max':float((idM-torch.eye(16)).abs().max()),'latent_group_composition_max':float((M-directM).abs().max()),'latent_inverse_matrix_max':float((invM@directM-torch.eye(16)).abs().max()),'right_inverse_matrix_max':float((right2@right-torch.eye(16)).abs().max()),'encoder_sequential_closure_feature_RMS':float((enc(m,cur,S)-z).square().mean().sqrt()),'sequential_transport_vs_direct_max':float((z-act(m,G,zi,S)).abs().max()),'inverse_encoder_closure_feature_RMS':float((back-zi).square().mean().sqrt()),'noncommuting_h1h2_vs_h2h1_max':comm,'A_interface':'existing analytic action' if kind=='A' else 'existing action; BnottrainedLie' if kind=='B' else 'trained LEFT action'})
   for chain,p in chains.items():
    Ti=p['Ti'];cur=Ti;zi=enc(m,Ti,S);z=zi.clone();Ms=torch.eye(16,dtype=torch.float64).expand(len(Ti),16,16).clone()
    for step in range(max(cfg['chain_lengths'])+1):
     if step in cfg['chain_lengths']:
      G=cur@inverse(Ti);rr=enc(m,cur,S)-z;direct=act(m,G,zi,S);materr=(Ms-m.motion_matrix(G)).abs().amax((-1,-2));ds=(cur[:,:3,3]-Ti[:,:3,3]).norm(dim=-1);ang=rotation_geodesic(cur[:,:3,:3],Ti[:,:3,:3])*180/math.pi
      for i in range(len(Ti)):comp.append({'seed':seed,'kind':kind,'group':'chain_'+chain,'sample':i,'steps':step,'translation_m':float(ds[i]),'rotation_deg':float(ang[i]),'latent_group_composition_max':float(materr[i]),'encoder_sequential_closure_feature_RMS':float(rr[i].square().mean().sqrt()),'sequential_transport_vs_direct_max':float((z[i]-direct[i]).abs().max()),'closed_chain_identity_physical_max':float((cur[i]-Ti[i]).abs().max()) if chain=='closed_inverse_pairs' and step%2==0 else None})
     if step<max(cfg['chain_lengths']):
      nxt=cur@p['factors'][:,step];G=nxt@inverse(cur);z=act(m,G,z,S);Ms=m.motion_matrix(G)@Ms;cur=nxt
   assert_frozen(m);print('SYNTHETIC_DONE',seed,kind,flush=True)
 csvwrite(OUT/'synthetic_equivariance_metrics.csv',rows);csvwrite(OUT/'group_composition_metrics.csv',comp);csvwrite(OUT/'per_axis_gradient_audit.csv',gradrows);csvwrite(OUT/'raw/gradient_finite_differences.csv',fds);torch.save(graw,OUT/'raw/exact_motion_gradients.pt');write(OUT/'audit/synthetic_checks.json',{'FD_all_passed':all(r['passed_absolute_plus_relative'] for r in fds),'FD_rows':len(fds),'synthetic_rows':len(rows),'group_rows':len(comp),'gradient_rows':len(gradrows),'all_models_frozen':True,'no_new_loss_training':'existing mean16 diagnostic only, no optimizer'});print('SYNTHETIC_COMPLETE',flush=True)
if __name__=='__main__':main()
