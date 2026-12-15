"""Pretraining integrity only: never change sampling using heldout pose proximity."""
import json,math,hashlib
import torch,numpy as np
from src.cameras.se3 import rotation_geodesic,inverse
from src.se3_deeplie_pretrain_v1.common import *
from src.se3_deeplie_pretrain_v1.data import split_data,pair_ids,pose_key

def relative_set(TT):
 h=inverse(TT[:,0])@TT[:,1];return {hashlib.sha256(np.round(x.numpy(),7).tobytes()).hexdigest() for x in h}

def main():
 torch.set_num_threads(4);data=torch.load(OUT/'frozen_data.pt',weights_only=False);report={}
 for scene,path in config()['scene_datasets'].items():
  meta=json.loads((ROOT/path/'transforms.json').read_text());train=data['train'][scene];syn=train['pair_T'][train['type']>0,1];realtrain=train['poses'];alltrain=torch.cat((realtrain,syn));kreal=relative_set(train['pair_T'][:train['observed_pair_count']]);ksyn=relative_set(train['pair_T'][train['type']>0]);entry={}
  for split in ['train','val','test']:
   fs,T=split_data(meta,split);dist=torch.cdist(alltrain[:,:3,3],T[:,:3,3]);ang=rotation_geodesic(alltrain[:,None,:3,:3],T[None,:,:3,:3])*180/math.pi;near=(dist<.05)&(ang<5);exact=set(pose_key(v.tolist()) for v in syn)&set(pose_key(v.tolist()) for v in T);p=pair_ids(len(T));kr=relative_set(torch.stack((T[p[:,0]],T[p[:,1]]),1));near_real=int(near[:len(realtrain)].sum());near_syn=int(near[len(realtrain):].sum());entry[split]={'real_train_pose_near_pairs_5cm5deg':near_real,'real_train_near_excluding_self':near_real-len(T) if split=='train' else near_real,'synthetic_train_target_near_pairs_5cm5deg':near_syn,'synthetic_train_exact_target_matches':len(exact),'train_real_relative_motion_equal_at_round7':len(kreal&kr),'train_synthetic_relative_motion_equal_at_round7':len(ksyn&kr),'note':'Equal relative motions with distinct endpoints are geometric repetition, not shared training images/poses. Synthetic anchors are train-only and never filtered or adjusted using heldout proximity.'}
  entry['train_synthetic_targets_unique']=len({pose_key(T.tolist()) for T in syn})==len(syn);entry['test_usage']='integrity audit requested before training only; no pose-error/model metric or tuning';report[scene]=entry
 write_json(OUT/'sampling_integrity_audit.json',report);manifest=json.loads((OUT/'data_sampling_manifest.json').read_text());manifest['supplementary_integrity_sha256']=sha(OUT/'sampling_integrity_audit.json');write_json(OUT/'data_sampling_manifest.json',manifest);freeze=json.loads((OUT/'protocol_freeze.json').read_text());freeze['data_manifest_sha256']=sha(OUT/'data_sampling_manifest.json');freeze['supplementary_integrity_sha256']=sha(OUT/'sampling_integrity_audit.json');write_json(OUT/'protocol_freeze.json',freeze);p=json.loads((OUT/'protocol_audit.json').read_text());p['data_manifest_sha256']=sha(OUT/'data_sampling_manifest.json');p['supplementary_integrity_audit']='sampling_integrity_audit.json';write_json(OUT/'protocol_audit.json',p);print('SAMPLING_INTEGRITY_FROZEN',flush=True)
if __name__=='__main__':main()
