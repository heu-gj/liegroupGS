from common import *
from eval_core import quick_validation,gradient_rank,probes

def gradvector(loss,params,retain=True):
 gs=torch.autograd.grad(loss,params,retain_graph=retain,allow_unused=True);return torch.cat([(torch.zeros_like(p) if g is None else g).flatten() for p,g in zip(params,gs)])

def main():
 torch.set_num_threads(2);devguard=device_guard();write(OUT/'audit/GPU_preflight.json',devguard);cfg=protocol();data=cpu_data();assert read(OUT/'motion_sampling_audit.json')['all_balanced_generated_positions_in_trainAABB'];dev='cuda:0';pool={k:torch.load(OUT/f'data/{k}_pool.pt',weights_only=True,map_location='cpu') for k in ['original','balanced']};schedules=torch.load(OUT/'data/schedule_seed401.pt',weights_only=True,map_location='cpu');model=clone_initial(401,dev);params=list(model.parameters());encp=list(model.encoder.parameters());cal=[];paths=[]
 for i in range(8):
  ids=schedules['original'][i];a=pool['original']['pairs'][ids].to(dev);mask=(pool['original']['types'][ids]>0).float().to(dev);base,part=loss(model,a,mask,0);extra=part['extra_equivariance'];gb=gradvector(base,encp);ge=gradvector(extra,encp);bn=float(gb.norm());en=float(ge.norm());cal.append({'batch':i,'base_encoder_gradient_norm':bn,'extra_encoder_gradient_norm':en,'ratio':bn/max(en,1e-12),'gradient_cosine_base_extra':float(torch.nn.functional.cosine_similarity(gb,ge,dim=0))})
  if i==0:
   for name,L in [('base',base),('reconstruction',part['reconstruction']),('metric',part['metric']),('original_equivariance',part['equivariance']),('extra_equivariance',extra)]:
    v=gradvector(L,params);decoder=gradvector(L,list(model.decoder.parameters()));gauge=gradvector(L,[model.gauge_upper]);enc=gradvector(L,encp);paths.append({'term':name,'all_grad_norm':float(v.norm()),'encoder_grad_norm':float(enc.norm()),'decoder_grad_norm':float(decoder.norm()),'gauge_grad_norm':float(gauge.norm())})
 c0=.3*float(np.median([x['ratio'] for x in cal]));candidates=[c0/3,c0,3*c0];write(OUT/'equivariance_loss_audit.json',{'status':'train_only_gradient_calibration_done','lambda_candidates':candidates,'target_gradient_ratios':[.1,.3,.9],'calibration':cal,'gradient_paths':paths,'W_definition':'scalar geometric perpair normalization withtrainfrozenfloor, independentoflatent/S, cannotreducebyorthogonalbasischanges','extra_data_exposures':0,'extra_targets':'same96batch syntheticexactSE3pair subset; no additionalimagesorGTsignals','originalC_equivariance_retained_all4groups':True,'caveat':'Enhanced objective is a geometry-normalized reweighting of existing equivariance supervision, not a new group representation or independent observation'})
 probes();trials=[];smokeaudit=[];resumechecks=[]
 for group in ['C0','C1','C2','C3']:
  pop='balanced' if group in ['C1','C3'] else 'original';A=pool[pop]['pairs'].to(dev);ty=pool[pop]['types'].to(dev);sched=schedules[pop].to(dev);lams=candidates if group in ['C2','C3'] else [0.]
  for trial,lam in enumerate(lams):
   model=clone_initial(401,dev);opt=torch.optim.Adam(model.parameters(),lr=cfg['learning_rate']);d=OUT/f'smoke/{group}/trial{trial}';d.mkdir(parents=True,exist_ok=False);logs=[];start=time.monotonic();resume=None
   for step in range(1,201):
    batch=A[sched[step-1]];mask=(ty[sched[step-1]]>0).float();opt.zero_grad(set_to_none=True);L,parts=loss(model,batch,mask,lam);assert torch.isfinite(L) and float(parts['equivariance'])>0;L.backward();assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None);gn=float(torch.nn.utils.clip_grad_norm_(model.parameters(),10));opt.step()
    if step==100:
     path=d/'resume_step100.pt';torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'normalization':data['normalization'],'step':100,'group':group,'lambda':lam},path);res=clone_initial(401,dev);rop=torch.optim.Adam(res.parameters(),lr=cfg['learning_rate']);ck=torch.load(path,weights_only=True,map_location=dev);res.load_state_dict(ck['model'],strict=True);rop.load_state_dict(ck['optimizer']);resume=(res,rop)
    if step in [101,102]:
     res,rop=resume;rop.zero_grad(set_to_none=True);RL,_=loss(res,batch,mask,lam);RL.backward();torch.nn.utils.clip_grad_norm_(res.parameters(),10);rop.step();diff=max(float((p-q).abs().max()) for p,q in zip(model.parameters(),res.parameters()));assert diff<1e-6;resumechecks.append({'group':group,'trial':trial,'step':step,'resume_state_max_abs':diff,'optimizer_restored':True})
    if step in [1,50,100,150,200]:logs.append({'step':step,'loss':float(L),'extra':float(parts['extra_equivariance']),'equivariance':float(parts['equivariance']),'grad_norm':gn,'seconds':time.monotonic()-start})
   rec,eq,val=quick_validation(model,data);model.eval();cpu=copy.deepcopy(model).cpu().double().requires_grad_(False);TT=exact(data['train']['office_0']['poses'][torch.tensor([0,60,120,209])]);S=cpu.gauge().detach();rank=gradient_rank(cpu,TT,S);sv=cpu.motion_matrix(se3_exp(torch.tensor([.1,.2,-.1,.2,-.3,.1],dtype=torch.float64)));inv=cpu.motion_matrix(inverse(se3_exp(torch.tensor([.1,.2,-.1,.2,-.3,.1],dtype=torch.float64))));algebra=float((sv@inv-torch.eye(16,dtype=torch.float64)).abs().max());assert algebra<1e-10;assert all(r['rank']==6 for r in rank);assert all(v['code_total_variance']>=1e-4 and v['code_effective_rank']>=2 for v in val.values())
   # Actual input gradient in all6coordinates, plus FD onfixed exactprobe.
   u=torch.zeros(6,dtype=torch.float64,requires_grad=True);out=E(cpu,TT[0]@se3_exp(u*torch.tensor(SCALES)),S);J=torch.autograd.functional.jacobian(lambda q:E(cpu,TT[0]@se3_exp(q*torch.tensor(SCALES)),S),u);eps=1e-5;eye=torch.eye(6,dtype=torch.float64)*eps;fd=torch.stack([(E(cpu,TT[0]@se3_exp(e*torch.tensor(SCALES)),S)-E(cpu,TT[0]@se3_exp(-e*torch.tensor(SCALES)),S))/(2*eps) for e in eye],-1);fderr=float((J-fd).abs().max());assert fderr<1e-6 and bool((J.norm(dim=0)>0).all())
   rr={'group':group,'trial':trial,'lambda':lam,'steps':200,'train_seconds':time.monotonic()-start,'val_selection_rec':rec,'val_eq_physical_normalized_RMSE':eq,'per_scene':val,'rank6':True,'max_condition':max(r['condition'] for r in rank),'group_inverse_error':algebra,'input_FD_max_abs':fderr,'collapse':False,'checkpoint_resume_passed':True};trials.append(rr);write(d/'summary.json',rr);write(d/'loss_curve.json',logs);torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'normalization':data['normalization'],'step':200,'group':group,'lambda':lam},d/'final_smoke.pt');print('SMOKE_TRIAL_PASS',group,trial,'lam',lam,'rec',rec,'eq',eq,flush=True)
   del model,opt,cpu
  del A,ty,sched
 # Shared candidate selection gives equal search budget toC2/C3, no favorable pergroup weight.
 scores=[]
 for i,lam in enumerate(candidates):
  a=next(r for r in trials if r['group']=='C2' and r['trial']==i);b=next(r for r in trials if r['group']=='C3' and r['trial']==i);scores.append((.5*(a['val_eq_physical_normalized_RMSE']+b['val_eq_physical_normalized_RMSE']),i,lam))
 chosen=min(scores);selection={'lambda':chosen[2],'candidate_index':chosen[1],'scores':[{'candidate_index':i,'lambda':lam,'shared_C2_C3_val_eq':score} for score,i,lam in scores],'same_value_for_allseeds_C2C3':True,'formal_restarts_freshinitial':True,'pilot_steps_notformalbudget':{'C0':200,'C1':200,'C2':600,'C3':600},'no_test':True};write(OUT/'audit/lambda_selection.json',selection)
 for seed in cfg['seeds']:
  for group in cfg['groups']:
   conf={**cfg,'seed':seed,'group':group,'sampling':'balanced' if group in ['C1','C3'] else 'original','extra_lambda':chosen[2] if group in ['C2','C3'] else 0,'initial_checkpoint':str(OUT/f'data/initial_seed{seed}.pt'),'initial_sha256':sha(OUT/f'data/initial_seed{seed}.pt'),'protocol_sha256':sha(CFG/'protocol.json'),'sampling_schedule_sha256':sha(OUT/f'data/schedule_seed{seed}.pt')};write(OUT/f'training_configs/seed{seed}_{group}.json',conf)
 write(OUT/'audit/preflight_checks.json',{'passed':True,'device':devguard,'trials':trials,'resumechecks':resumechecks,'all_trials_rank6_finite_no_collapse':True,'gradient_paths':paths,'weight_selection':selection,'initialization_fresh_common_perseed':True,'training_data_sampling_frozen':True,'no_test':True});print('PREFLIGHT_ALL_PASS',selection,flush=True)
if __name__=='__main__':main()
