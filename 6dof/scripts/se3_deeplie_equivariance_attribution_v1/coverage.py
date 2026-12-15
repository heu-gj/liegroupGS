from common import *
from src.se3_deeplie_pretrain_v1.data import bins

def main():
 torch.set_num_threads(2);cfg=read(CFG/'protocol.json');oldcfg=read(ROOT/'configs/se3_deeplie_pretrain_v1/protocol.json');data=torch.load(PRE/'frozen_data.pt',weights_only=True,map_location='cpu');pool=torch.cat([x['pair_T'] for x in data['train'].values()]);O=inverse(pool[:,0])@pool[:,1];xi=se3_log(O);d=O[:,:3,3].norm(dim=-1);r=angle(O);sc=torch.cat([x['scale'] for x in data['train'].values()]);typ=torch.cat([x['type'] for x in data['train'].values()]);scene=np.concatenate([np.repeat(s,len(x['pair_T'])) for s,x in data['train'].items()]);same=torch.cat([torch.cat((x['same_trajectory_mask'],torch.zeros(len(x['pair_T'])-len(x['pairs']),dtype=torch.bool))) for x in data['train'].values()]);N=len(pool);masks={'all':np.ones(N,dtype=bool),'real_same':((typ==0)&same).numpy(),'real_cross':((typ==0)&~same).numpy(),'synthetic_translation':(typ==1).numpy(),'synthetic_rotation':(typ==2).numpy(),'synthetic_coupled':(typ==3).numpy()}
 for i,name in enumerate(['small','medium','large']):masks['scale_'+name]=(sc==i).numpy()
 for s in data['train']:masks['scene_'+s]=scene==s
 qds,qdL=cfg['small_translation_range_m'][1],cfg['large_translation_range_m'][0];qrs,qrL=cfg['small_rotation_range_deg'][1],cfg['large_rotation_range_deg'][0]
 for nm,mask in {'small_t_small_r':(d<=qds)&(r<=qrs),'large_t_small_r':(d>=qdL)&(r<=qrs),'small_t_large_r':(d<=qds)&(r>=qrL),'large_t_large_r':(d>=qdL)&(r>=qrL),'rot_over60deg':r>60,'rot_over90deg':r>90,'trans_over1m':d>1,'trans_over2m':d>2}.items():masks[nm]=mask.numpy()
 rows=[];direction=[];expoStore={};hist=[]
 def summarize(label,ww,sourceD=d,sourceR=r,sourceXi=xi,sourceO=O,sourceMasks=masks):
  w=np.asarray(ww,dtype=float);total=w.sum()
  for group,mask in sourceMasks.items():
   idx=np.where(mask)[0];ws=w[idx];row={'population':label,'group':group,'pool_items':len(idx),'unique_exposed_items':int((ws>0).sum()),'exposure_sum':float(ws.sum()),'exposure_fraction':float(ws.sum()/max(total,1))}
   if ws.sum()>0:
    for f,v in [('translation_m',sourceD),('rotation_deg',sourceR)]:
     st=dist(v[idx].numpy(),ws)
     for key in ['mean','p10','median','p90','max']:row[f+'_'+key]=st[key]
    rho=sourceXi[idx,:3].numpy();phi=sourceXi[idx,3:].numpy();tt=sourceO[idx,:3,3].numpy();axis=phi/np.maximum(np.linalg.norm(phi,axis=1,keepdims=True),1e-12);taxis=tt/np.maximum(np.linalg.norm(tt,axis=1,keepdims=True),1e-12);rsel=np.linalg.norm(phi,axis=1)>1e-8;tsel=np.linalg.norm(tt,axis=1)>1e-8
    sine=np.linalg.norm(np.cross(rho,phi),axis=1)/np.maximum(np.linalg.norm(rho,axis=1)*np.linalg.norm(phi,axis=1),1e-12);row['rho_phi_cross_sine_mean']=float(np.average(sine,weights=ws));row['Vphi_translation_difference_mean_m']=float(np.average(np.linalg.norm(tt-rho,axis=1),weights=ws));row['translation_rotation_magnitude_correlation']=None
    a=sourceD[idx].numpy();b=sourceR[idx].numpy();va=np.average((a-np.average(a,weights=ws))**2,weights=ws);vb=np.average((b-np.average(b,weights=ws))**2,weights=ws)
    if va*vb>1e-20:row['translation_rotation_magnitude_correlation']=float(np.average((a-np.average(a,weights=ws))*(b-np.average(b,weights=ws)),weights=ws)/math.sqrt(va*vb))
    for ax in range(3):
     row['rotation_axis_'+str(ax)+'_second_moment']=float(np.average(axis[rsel,ax]**2,weights=ws[rsel])) if ws[rsel].sum()>0 else None
     row['translation_direction_'+str(ax)+'_second_moment']=float(np.average(taxis[tsel,ax]**2,weights=ws[tsel])) if ws[tsel].sum()>0 else None
     row['rho_'+str(ax)+'_RMS_m']=float(np.sqrt(np.average(rho[:,ax]**2,weights=ws)));row['phi_'+str(ax)+'_RMS_deg']=float(np.sqrt(np.average(phi[:,ax]**2,weights=ws))*180/math.pi)
    for which,v,valid in [('rotation_axis',axis,rsel),('translation_axis',taxis,tsel)]:
     octant=(v[:,0]>=0).astype(int)+2*(v[:,1]>=0).astype(int)+4*(v[:,2]>=0).astype(int)
     for octa in range(8):direction.append({'population':label,'group':group,'direction':which,'octant':octa,'weighted_exposures':float(ws[(octant==octa)&valid].sum())})
   rows.append(row)
  for field,val,edges in [('translation_m',sourceD.numpy(),[0,.05,.1,.25,.5,1,2,3,5,10]),('rotation_deg',sourceR.numpy(),[0,1,3,5,10,20,30,60,90,120,150,180.00001])]:
   hh,_=np.histogram(val,bins=edges,weights=w)
   for lo,hi,count in zip(edges[:-1],edges[1:],hh):hist.append({'population':label,'quantity':field,'lower':lo,'upper':hi,'weighted_count':float(count),'fraction':float(count/max(total,1))})
 summarize('2B_available_pool',np.ones(N))
 # Reconstruct the exact saved schedules, rather than infer exposure from pool size.
 pools=[];off=0
 for s,x in data['train'].items():
  for scale in range(3):
   for ty in range(4):pools.append(torch.where((x['scale']==scale)&(x['type']==ty))[0].numpy()+off)
  off+=len(x['pair_T'])
 verify=[]
 for seed in cfg['seeds']:
  stored=torch.load(PRE/f'seed{seed}/training_schedule.pt',weights_only=True,map_location='cpu')['sample_indices'].numpy();rng=np.random.default_rng(seed+oldcfg['sampling']['seed']);regen=np.stack([np.concatenate([rng.choice(p,4,replace=True) for p in pools])[rng.permutation(96)] for _ in range(oldcfg['steps'])]);assert np.array_equal(stored,regen)
  st=hashlib.sha256(stored.tobytes()).hexdigest()
  for k in ['A','B','C']:
   e=next(e for e in read(OUT/'checkpoint_manifest.json')['entries'] if e['seed']==seed and e['kind']==k);assert st==e['training_schedule_sha256']
   best=e['selected_step'];cnt=np.bincount(stored[:best].ravel(),minlength=N);expoStore[f'{seed}_{k}_best{best}']=torch.from_numpy(cnt);summarize(f'2B_seed{seed}_{k}_best{best}',cnt)
  full=np.bincount(stored.ravel(),minlength=N);expoStore[f'{seed}_full5000']=torch.from_numpy(full);summarize(f'2B_seed{seed}_full5000',full);verify.append({'seed':seed,'saved_schedule_reconstructed_exactly':True,'steps':len(stored),'batch':stored.shape[1],'total_exposures':int(full.sum()),'schedule_sample_sha256':st,'unique_exposed_pool_items':int((full>0).sum()),'realized_exposures_not_estimated':True})
 for stage,path in [('4B',B4),('4C',C4)]:
  edges=read(path/'rgbd_relative_pose_manifest.json')['edges'];ob=torch.tensor([e['T_ij_obs'] for e in edges],dtype=torch.float64);dd=ob[:,:3,3].norm(dim=-1);rr=angle(ob);xx=se3_log(ob);bi=bins(dd,rr,data['bounds']);ms={'all':np.ones(len(ob),dtype=bool)}
  for i,name in enumerate(['small','medium','large']):ms['scale_'+name]=(bi==i).numpy()
  for key in ['adjacent_4B','intra_nonadjacent','cross_trajectory']:
   mask=np.array([e.get('pair_type','adjacent_4B')==key for e in edges]);ms[key]=mask
  for nm,mask in {'small_t_small_r':(dd<=qds)&(rr<=qrs),'large_t_small_r':(dd>=qdL)&(rr<=qrs),'small_t_large_r':(dd<=qds)&(rr>=qrL),'large_t_large_r':(dd>=qdL)&(rr>=qrL),'rot_over60deg':rr>60,'rot_over90deg':rr>90,'trans_over1m':dd>1,'trans_over2m':dd>2}.items():ms[nm]=mask.numpy()
  summarize(stage+'_frozen_observations',np.ones(len(ob)),dd,rr,xx,ob,ms)
 csvwrite(OUT/'training_motion_coverage.csv',rows);csvwrite(OUT/'raw/motion_direction_octants.csv',direction);csvwrite(OUT/'raw/motion_histograms.csv',hist);torch.save({'pool_right_motions':O,'pool_xi':xi,'distance_m':d,'angle_deg':r,'type':typ,'scale':sc,'scene':scene.tolist(),'counts':expoStore,'pool_masks':{k:torch.tensor(v) for k,v in masks.items()}},OUT/'raw/actual_training_exposure.pt');write(OUT/'audit/exposure_verification.json',{'passed':True,'schedules':verify,'available_pool_items':N,'train_only':True,'both_scenes_trained':True,'not_a_causal_attribution':'Coverage gaps may coexist with nonzero training-pair closure; weighted distributions alone cannot prove why encoder failed.','best_and_full_schedules_reported_separately':True});print('COVERAGE_COMPLETE',len(rows),verify,flush=True)
if __name__=='__main__':main()
