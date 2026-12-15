from common import *

def main():
 torch.set_num_threads(2);data=torch.load(PRE/'frozen_data.pt',weights_only=True,map_location='cpu');pairs=torch.cat([x['pair_T'] for x in data['train'].values()]);cov=torch.load(OUT/'raw/actual_training_exposure.pt',weights_only=True,map_location='cpu');typ=cov['type'];scale=cov['scale'];masks={k:v.numpy() for k,v in cov['pool_masks'].items()};rows=[];arrays={}
 for seed in [101,202,303]:
  for kind in ['B','C']:
   m=teacher(kind,seed);S=m.gauge().detach();vals=[];rat=[]
   for start in range(0,len(pairs),2048):
    ab=pairs[start:start+2048];Ti,Tj=ab[:,0],ab[:,1];zi=enc(m,Ti,S);zj=enc(m,Tj,S);rr=zj-act(m,Tj@inverse(Ti),zi,S);vals.append(rr.square().mean(-1).sqrt());rat.append(rr.norm(dim=-1)/(zj-zi).norm(dim=-1).clamp_min(1e-12))
   val=torch.cat(vals).numpy();ratio=torch.cat(rat).numpy();e=next(e for e in read(OUT/'checkpoint_manifest.json')['entries'] if e['seed']==seed and e['kind']==kind);best=e['selected_step'];counts=cov['counts'][f'{seed}_{kind}_best{best}'].numpy();arrays[f'{seed}_{kind}_feature_RMS']=val;arrays[f'{seed}_{kind}_motion_relative']=ratio;arrays[f'{seed}_{kind}_best_counts']=counts
   for group in ['all','real_same','real_cross','synthetic_translation','synthetic_rotation','synthetic_coupled']:
    for sc in ['all',0,1,2]:
     for exposed in ['all','exposure_positive','exposure_zero']:
      mask=masks[group].copy()
      if sc!='all':mask&=scale.numpy()==sc
      if exposed=='exposure_positive':mask&=counts>0
      if exposed=='exposure_zero':mask&=counts==0
      idx=np.where(mask)[0]
      if not len(idx):continue
      rows.append({'seed':seed,'kind':kind,'group':group,'scale':sc,'exposure_group':exposed,'pool_items':len(idx),'best_step':best,'exposure_sum_at_best':int(counts[idx].sum()),'feature_RMS_mean_unweighted':float(val[idx].mean()),'feature_RMS_RMS_unweighted':float(np.sqrt((val[idx]**2).mean())),'motion_relative_mean_unweighted':float(ratio[idx].mean()),'feature_RMS_exposure_weighted':float(np.average(val[idx],weights=counts[idx])) if counts[idx].sum()>0 else None})
   assert_frozen(m);print('POOL_EQUIVARIANCE_DONE',seed,kind,flush=True)
 np.savez_compressed(OUT/'raw/training_pair_equivariance.npz',**arrays);csvwrite(OUT/'raw/training_pair_bucket_diagnosis.csv',rows);write(OUT/'audit/training_pair_probe_lock.json',{'source':str(PRE/'frozen_data.pt'),'source_sha256':sha(PRE/'frozen_data.pt'),'ordering':'all office0 pair_T then alloffice1 pair_T; raw arrays align exactly withactual_training_exposure.pt','rows_per_array':len(pairs),'all_train_only':True,'existing_checkpoints_only':True,'no_GT_error_based_group_selection':True,'counts_at_each_selected_step':True});print('TRAINING_PAIR_AUDIT_COMPLETE',len(rows),flush=True)
if __name__=='__main__':main()
