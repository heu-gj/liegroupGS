from common import *
import sys

def main():
 torch.set_num_threads(2);cfg=read(CFG/'protocol.json');assert read(OUT/'audit/synthetic_checks.json')['FD_all_passed'],'Do not interpret graph before exact-motion gradient checks pass'
 edges=read(C4/'rgbd_relative_pose_manifest.json')['edges'];old=read(B4/'rgbd_relative_pose_manifest.json')['edges'];byedge={e['edge_id']:e for e in edges}
 assert len(edges)==1347 and len(old)==192
 for e in old:
  assert byedge[e['edge_id']]['T_ij_obs']==e['T_ij_obs'] and byedge[e['edge_id']]['quality_weight']==e['quality_weight']
 tail=read(C4/'graph/tail_and_motion_scale_diagnosis.json')['per_edge_diagnostics'];tailmap={e['edge_id']:e for e in tail};data=torch.load(PRE/'frozen_data.pt',weights_only=True,map_location='cpu')['train']['office_0'];T=data['poses'];lookup={f:i for i,f in enumerate(data['frame_ids'])};ii=torch.tensor([lookup[e['i']] for e in edges]);jj=torch.tensor([lookup[e['j']] for e in edges]);O=torch.tensor([e['T_ij_obs'] for e in edges],dtype=torch.float64);w=torch.tensor([e['quality_weight'] for e in edges],dtype=torch.float64);q1,q3=np.quantile(w.numpy(),[.25,.75]);labels=[]
 for n,e in enumerate(edges):
  t=tailmap[e['edge_id']];tri=t['triangle_count'];bad=t['high_translation_triangle_count'];labels.append({'pair_type':e['pair_type'],'quality':'high' if w[n]>=q3 else 'low' if w[n]<=q1 else 'middle','cycle':'no_triangles' if not tri else 'zero_high_cycles' if bad==0 else 'majority_high_cycles' if bad/tri>=.5 else 'some_high_cycles','recorded_high_cycle_incident':bad>0,'triangle_count':tri,'high_translation_triangle_count':bad})
 write(OUT/'audit/graph_group_lock.json',{'manifest_sha256':sha(C4/'rgbd_relative_pose_manifest.json'),'quality_Q1':q1,'quality_Q3':q3,'edge_labels':dict(zip([e['edge_id'] for e in edges],labels)),'labels_use':'only existing geometric quality and cycle fields; noGT error','all_edges_preserved':1347,'weights_changed':False,'4B192_preserved_in4C':True})
 Ti,Tj=T[ii],T[jj];trueO=inverse(Ti)@Tj;err=inverse(O)@trueO;obsTE=err[:,:3,3].norm(dim=-1);obsRE=angle(err);rows=[];raw={};repro={}
 norm=read(C4/'config/loss_normalization.json')['normalizers'];initial=torch.load(ROOT/'outputs/se3_deeplie_gs_local_v1/audit/shared_initialization.pt',weights_only=True,map_location='cpu')['noisy_train_c2w'].double();scale=T.new_tensor(SCALES);prior=read(D1/'audit/constraint_stationarity.json')['seeds'];sys.path.insert(0,str(C4/'scripts'));from constraints4c import LeftConstraint,RelativeConstraint
 for seed in cfg['seeds']:
  for kind in ['A','B','C']:
   m=teacher(kind,seed);S=m.gauge().detach();zi=enc(m,Ti,S);zj=enc(m,Tj,S);zo=enc(m,Ti@O,S);pred=act(m,Ti@O@inverse(Ti),zi,S);rn=zo-pred;ro=zj-zo;rt=zj-pred;rtrue=zj-act(m,Ti@trueO@inverse(Ti),zi,S);decomp=(rt-rn-ro).abs().max();assert float(decomp)<1e-12
   nt=rt.square().sum(-1);nn=rn.square().sum(-1);no=ro.square().sum(-1);cross=2*(rn*ro).sum(-1);assert float((nt-nn-no-cross).abs().max())<1e-10
   raw[f'{seed}_{kind}']={'network_observed_satisfied':rn,'observation_reencoding':ro,'total_action_constraint':rt,'network_exactGTrelative_POSTHOC':rtrue}
   for n,e in enumerate(edges):
    rows.append({'seed':seed,'kind':kind,'edge_id':e['edge_id'],'i':e['i'],'j':e['j'],**labels[n],'is_original_4B':e['pair_type']=='adjacent_4B','quality_weight_unchanged':float(w[n]),'observed_translation_m':float(O[n,:3,3].norm()),'observed_rotation_deg':float(angle(O[n])),'posthoc_observation_GT_translation_error_m':float(obsTE[n]),'posthoc_observation_GT_rotation_error_deg':float(obsRE[n]),'network_equivariance_L2':float(nn[n].sqrt()),'observation_reencode_L2':float(no[n].sqrt()),'total_action_residual_L2':float(nt[n].sqrt()),'network_exactGTmotion_L2_POSTHOC':float(rtrue[n].norm()),'network_squared':float(nn[n]),'observation_squared':float(no[n]),'signed_interaction_2dot':float(cross[n]),'total_squared':float(nt[n]),'decomposition_abs_error':float(abs(nt[n]-nn[n]-no[n]-cross[n])),'actual4C_residual_type':'left_action' if kind=='C' else 'reencode' if kind=='B' else 'physical_embedding_reference_notP_Log','actual4C_residual_L2_if_BC':float(rt[n].norm()) if kind=='C' else float(ro[n].norm()) if kind=='B' else None})
   if kind=='C':
    # Independently reproduce historical4C-1 raw protocol, with exactly the historical poses, loss, normalizer, and weights.
    cc=LeftConstraint('C',O,w,m,norm['C']);u=torch.zeros(len(O),2,6,dtype=torch.float64,requires_grad=True)
    def eval_vec(v,a,b,obs=O):
     aa=a@se3_exp(v[:,0]*scale);bb=b@se3_exp(v[:,1]*scale);r=residual(m,S,obs,aa,bb);return w*2*(torch.sqrt(1+r.square().sum(-1)/norm['C'])-1)
    L=eval_vec(u,initial[ii],initial[jj]);g0=torch.autograd.grad(L.sum(),u)[0]
    reports={}
    for source,obs in [('RGBD_observed',O),('exact_train_GT_relative_POSTHOC_ONLY',trueO)]:
     u=torch.zeros(len(O),2,6,dtype=torch.float64,requires_grad=True);L=eval_vec(u,Ti,Ti@obs,obs);g=torch.autograd.grad(L.sum(),u)[0];rat=g.flatten(1).norm(dim=-1)/g0.flatten(1).norm(dim=-1).clamp_min(1e-12)
     observed={'false_force_norm_mean':float(g.flatten(1).norm(dim=-1).mean()),'false_force_over_noisy_initial_gradient_mean':float(rat.mean())};expected=prior[str(seed)][source]['C'];diff={k:abs(v-expected[k]) for k,v in observed.items()};assert max(diff.values())<1e-11
     reports[source]={'reproduced':observed,'historical':{k:expected[k] for k in observed},'difference':diff};raw[f'{seed}_C_{source}_satisfied_gradient']=g.detach()
    # Original historical class and helper produce the same loss and gradient (not only values).
    a=initial[ii[:8]];b=initial[jj[:8]];v=torch.zeros(8,2,6,dtype=torch.float64,requires_grad=True);oc=LeftConstraint('C',O[:8],w[:8],m,norm['C']);aa=a@se3_exp(v[:,0]*scale);bb=b@se3_exp(v[:,1]*scale);r_original=oc.residual(aa,bb);r_helper=residual(m,S,O[:8],aa,bb);diff=float((r_original-r_helper).abs().max());assert diff<1e-13;reports['original_class_residual_max_difference']=diff;repro[str(seed)]=reports
   assert_frozen(m)
  print('GRAPH_DONE',seed,flush=True)
 csvwrite(OUT/'graph_edge_diagnostic.csv',rows);torch.save(raw,OUT/'raw/graph_residual_vectors.pt');write(OUT/'audit/4c1_gradient_reproduction.json',{'passed':True,'seeds':repro,'same_frozen_losses_normalizers_weights':True,'all1347_edges':True,'GT_relative_diagnostic_only_not_new_observation':True});write(OUT/'audit/graph_decomposition.json',{'formula':'r_total=r_network+r_observation; ||r_total||²=||r_network||²+||r_observation||²+2dot(network,observation)','max_vector_identity_error':max(r['decomposition_abs_error'] for r in rows),'rows':len(rows),'meaning':'Exact descriptive decomposition in each latent space. Signed interaction can cancel; not causal contributions to optimization, not edge rejection.','B_action_not_training_objective':'B actual4C residual is observation_reencoding, not total_action; both fields explicit','A_physical_reference':'Existing physical embedding/action only, not learned-equivalence claim and not P log residual','no_edge_reestimation_selection_or_changes':True});print('GRAPH_COMPLETE',len(rows),flush=True)
if __name__=='__main__':main()
