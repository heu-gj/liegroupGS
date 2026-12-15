from common import *

def main():
 torch.set_num_threads(2);data=torch.load(PRE/'frozen_data.pt',weights_only=True,map_location='cpu');cfg=read(SIX/'configs/se3_deeplie_equivariance_improve_v1/protocol.json');cp=IM/'smoke/C0/trial0/resume_step100.pt';m,_=load_model(cp);S=m.gauge().detach();rows=[];real=[];generators=[];D=torch.autograd.functional.jacobian(lambda xi:m.motion_matrix(se3_exp(xi)),torch.zeros(6,dtype=torch.float64)).permute(2,0,1);G=torch.autograd.functional.jacobian(se3_exp,torch.zeros(6,dtype=torch.float64)).permute(2,0,1)
 for j,a in enumerate(['rho_x','rho_y','rho_z','phi_x','phi_y','phi_z']):
  xi=torch.zeros(6,dtype=torch.float64);xi[j]=.1;expo=torch.matrix_exp((D*xi[:,None,None]).sum(0));M=m.motion_matrix(se3_exp(xi));generators.append({'axis':a,'SE3_generator_skew_residual_Fro':float((G[j]+G[j].T).norm()),'latent_generator_skew_residual_Fro':float((D[j]+D[j].T).norm()),'latent_exponential_matches_existing_action_max':float((expo-M).abs().max()),'skew_required':'rotation3x3 yes; entireSE3/generator no, normalizercenterconjugation adds affine terms'})
 gaugeK=torch.zeros(16,16,dtype=torch.float64).index_put((m.upper_rows,m.upper_cols),m.gauge_upper);gaugeK=gaugeK-gaugeK.T;gauge_skew=float((gaugeK+gaugeK.T).abs().max());Serr=float((S.T@S-torch.eye(16)).abs().max())
 cases=[]
 for j in range(6):
  for amp in ([.005,.05,.5] if j<3 else [.5,5,30,90,179.9]):
   v=torch.zeros(6,dtype=torch.float64);v[j]=amp if j<3 else math.radians(amp);cases.append((['X_translation','Y_translation','Z_translation','cameraX_rotation','cameraY_rotation','cameraZ_rotation'][j],amp,[se3_exp(v)]))
 # Deterministic fullcoupling/noncommuting order tests, no data-driven tuning.
 p=torch.tensor([.05,-.03,.02,math.radians(5),math.radians(-3),math.radians(2)],dtype=torch.float64);a=torch.zeros(6,dtype=torch.float64);a[3]=math.radians(30);b=torch.zeros(6,dtype=torch.float64);b[4]=math.radians(45);H=se3_exp(p)
 cases += [('coupled',1,[H]),('inverse_closedloop',2,[H,inverse(H)]),('noncommuting_XY',2,[se3_exp(a),se3_exp(b)]),('noncommuting_YX',2,[se3_exp(b),se3_exp(a)]),('translation_rotation_three',3,[se3_exp(torch.tensor([.2,0,0,0,0,0],dtype=torch.float64)),se3_exp(a),se3_exp(b)]),('large_coupled',1,[se3_exp(torch.tensor([.8,-.4,.6,1.5,-1.2,1.0],dtype=torch.float64))])]
 for scene in ['office_0','office_1']:
  x=data['train'][scene];T=x['poses'];idx=np.linspace(0,len(T)-1,8).astype(int);anchors=T[idx].clone();anchors[:,:3,:3]=so3_exp(so3_log(anchors[:,:3,:3]));ref=T;lo=T[:,:3,3].min(0).values;hi=T[:,:3,3].max(0).values;theta=cfg['balanced_rotation_coverage_thresholds'][scene]
  for name,amp,ff in cases:
   O=torch.eye(4,dtype=torch.float64)
   for h in ff:O=O@h
   for ii,t in enumerate(anchors):
    cur=t;zi=enc(m,t,S);z=zi;M=torch.eye(16,dtype=torch.float64)
    for h in ff:
     nxt=cur@h;g=nxt@inverse(cur);z=act(m,g,z,S);M=m.motion_matrix(g)@M;cur=nxt
    direct=m.motion_matrix(cur@inverse(t));target=enc(m,cur,S);res=target-z;near=torch.acos(((cur[:3,:3].reshape(1,9)@ref[:,:3,:3].reshape(-1,9).T-1)/2).clamp(-1,1)).min()*180/math.pi;posbool=bool(((cur[:3,3]>=lo)&(cur[:3,3]<=hi)).all());closed=float((cur-t).abs().max()) if name=='inverse_closedloop' else None
    rows.append({'scene':scene,'source':'exact_synthetic_TRAIN_anchor','anchor_frame_id':x['frame_ids'][idx[ii]],'case':name,'magnitude_as_named':amp,'steps':len(ff),'translation_m':float(O[:3,3].norm()),'rotation_deg':float(so3_log(O[:3,:3]).norm()*180/math.pi),'rotation_OOD':float(near)>theta,'position_OOD':not posbool,'ID_OOD_rule':'samehistorical4C3train-onlyLOTOthresholds+TRAINAABB; labels diagnosticnotselection','feature_RMS':float(res.square().mean().sqrt()),'relative_error_over_latent_motion':float(res.norm()/(target-zi).norm().clamp_min(1e-12)) if name!='inverse_closedloop' else None,'group_composition_matrix_max':float((M-direct).abs().max()),'Exp_Log_pose_roundtrip_max':float((se3_exp(se3_log(O))-O).abs().max()),'identity_closure_pose_max':closed,'data_not_RGB':True})
  # Actual Replica trajectory samples: true captured consecutive poses; no synthetic perturbations.
  for split in ['train','val']:
   xx=data[split][scene];TT=xx['poses']
   for tid in sorted(set(xx['trajectory_ids'])):
    inds=[i for i,v in enumerate(xx['trajectory_ids']) if v==tid];start=TT[inds[0]];zstart=enc(m,start,S);z=zstart;cur=start
    for step,(i,j) in enumerate(zip(inds[:-1],inds[1:]),1):
     a,b=TT[i],TT[j];right=inverse(a)@b;g=b@inverse(a);za=enc(m,a,S);zb=enc(m,b,S);single=zb-act(m,g,za,S);z=act(m,g,z,S);cum=zb-z
     real.append({'scene':scene,'split':split,'trajectory_id':tid,'i':xx['frame_ids'][i],'j':xx['frame_ids'][j],'step_from_trajectory_start':step,'source':'actualReplica_CAPTURED_Tc2w consecutiveframeGT; diagnosticnotRGBDmeasurement','translation_m':float(right[:3,3].norm()),'rotation_deg':float(rotation_geodesic(a[:3,:3],b[:3,:3])*180/math.pi),'single_feature_RMS':float(single.square().mean().sqrt()),'sequential_to_captured_target_feature_RMS':float(cum.square().mean().sqrt()),'same_actual_trajectory':True})
 # Continuity atfixedcapturedtrainanchors comparing centraldifference to alreadyauditedJacobian.
 continuity=[]
 for scene in ['office_0','office_1']:
  t=data['train'][scene]['poses'][0];J=jac(m,t,S)
  for ax in range(6):
   for eps in [1e-2,1e-3,1e-4,1e-5]:
    u=torch.zeros(6,dtype=torch.float64);u[ax]=eps;v=enc(m,t@se3_exp(u*t.new_tensor(SCALE)),S)-enc(m,t,S);der=v/eps;continuity.append({'scene':scene,'axis':ax,'epsilon_dimensionless':eps,'latent_change_L2':float(v.norm()),'linearization_error_L2':float((der-J[:,ax]).norm()),'finite':bool(torch.isfinite(v).all())})
 csvwrite(OUT/'raw/new_six_axis_synthetic_motion.csv',rows);csvwrite(OUT/'raw/real_Replica_trajectory_motion.csv',real);csvwrite(OUT/'raw/motion_continuity.csv',continuity)
 write(OUT/'motion_validation.json',{'checkpoint':str(cp),'checkpoint_sha256':sha(cp),'scope':'newCPUdiagnostics ofhistoricalC0step100, notrerunold2B/4C3training','synthetic_rows':len(rows),'real_trajectory_rows':len(real),'six_axis_generators':generators,'gauge_skew_generator_max':gauge_skew,'gauge_S_orthogonality_max':Serr,'max_synthetic_Exp_Log_error':max(r['Exp_Log_pose_roundtrip_max'] for r in rows),'max_synthetic_matrixcomposition_error':max(r['group_composition_matrix_max'] for r in rows),'synthetic_identity_loop_max':max(r['identity_closure_pose_max'] for r in rows if r['identity_closure_pose_max'] is not None),'noncommuting_pose_XY_YX_max':float((se3_exp(a)@se3_exp(b)-se3_exp(b)@se3_exp(a)).abs().max()) if a.shape==(6,) else 'explicitXYnoncommutingcasepreservedinrows','actual_replica_single_RMS':stats([r['single_feature_RMS'] for r in real]),'synthetic_closure_not_gate_pass':'C0 encoder onlyapproximatelyequivariant, no newlowthresholdselected','all_continuity_finite':all(r['finite'] for r in continuity),'reuse_old_diagnostics':[str(D1/'group_composition_audit.json'),str(D2/'group_composition_metrics.csv'),str(IM/'audit/smoke_readonly_eval.json')],'test_numeric_used':False,'no_training':True});print('MOTION_VALIDATION_COMPLETE',len(rows),len(real),flush=True)
if __name__=='__main__':main()
