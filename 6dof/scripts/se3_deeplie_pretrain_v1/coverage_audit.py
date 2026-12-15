"""Report support without changing bins or samples. Test only after selection lock."""
import argparse,torch
from src.se3_deeplie_pretrain_v1.common import *
from src.se3_deeplie_pretrain_v1.data import geom,TYPES

def report_split(scenes):
 out={}
 for scene,x in scenes.items():
  g=geom(x['pair_T'][:,0],x['pair_T'][:,1]);rows=[]
  for typ in range(4):
   for scale in range(3):
    mask=(x['type']==typ)&(x['scale']==scale);rows.append({'source':TYPES[typ],'scale':['small','medium','large'][scale],'count':int(mask.sum()),'displacement_m':stats(g['d'][mask].numpy()),'rotation_deg':stats(g['r'][mask].numpy())})
  out[scene]=rows
 return out

def main():
 p=argparse.ArgumentParser();p.add_argument('--test',action='store_true');a=p.parse_args();torch.set_num_threads(4);d=torch.load(OUT/'frozen_data.pt',weights_only=False);out={s:report_split(d[s]) for s in ['train','val']}
 if a.test:
  assert (OUT/'final_test_summary.json').exists();out['test']=report_split(torch.load(OUT/'final_test_geometric_probes.pt',weights_only=False))
 write_json(OUT/('final_motion_coverage_audit.json' if a.test else 'train_val_motion_coverage_audit.json'),{'boundaries_frozen':d['bounds'],'coverage':out,'samples_changed_in_response_to_heldout_coverage':False});print('COVERAGE_AUDIT_COMPLETE')
if __name__=='__main__':main()
