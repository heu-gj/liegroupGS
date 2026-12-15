import json,itertools,math
import torch,numpy as np
from PIL import Image
from src.cameras.se3 import rotation_geodesic
from src.rgb_pose_encoder_pilot_v1.common import *
from src.rgb_pose_encoder_pilot_v1.data import frames,load_rgb,load_poses
from src.rgb_pose_encoder_pilot_v1.model import load_teacher,teacher_entry,make_model
from src.rgb_pose_encoder_pilot_v1.evaluation import metrics

def main():
 torch.set_num_threads(4);cfg=config();manifest=json.loads((ROOT/cfg['teacher_source']/'checkpoint_manifest.json').read_text());teacherlist=[]
 for seed in [101,202,303]:
  row={'seed':seed,'groups':{}}
  for kind in ['A','B','C']:
   e=teacher_entry(kind,seed);assert sha(ROOT/e['best_path'])==e['best_sha256'];p=torch.load(ROOT/e['best_path'],map_location='cpu',weights_only=False);row['groups'][kind]={**e,'latent_dim':p['config']['model']['latent_dim'],'normalization':{'center':p['normalization']['center'].tolist(),'scale':float(p['normalization']['scale'])},'decoder_output':'normalized translation3 and row-major first two rotation columns6, Gram-Schmidt to full R'}
  assert row['groups']['B']['normalization']==row['groups']['C']['normalization'];teacherlist.append(row)
 write_json(OUT/'teacher_pairing_audit.json',{'all9_checkpoints_verified':True,'paired_inventory':teacherlist,'pilot_selected_seed':101,'selection_reason':cfg['teacher_seed_reason'],'all_teacher_parameters_frozen':True,'A_RGB_direct_uses_no_teacher':'2B A listed for provenance but RGB A predicts physical pose directly'})
 root,meta,_=frames('train');splitframes={s:frames(s)[2] for s in ['train','val','test']};checks={};splits={}
 for split,fs in splitframes.items():
  assert len(fs)==(210 if split=='train' else 45);T=np.array([f['T_c2w'] for f in fs]);R=T[:,:3,:3];inv=np.array([f['T_w2c'] for f in fs]);checks[f'{split}_matrix_inverse']=bool(np.max(abs(T@inv-np.eye(4)))<1e-6);checks[f'{split}_orthogonal']=bool(np.max(abs(R.transpose(0,2,1)@R-np.eye(3)))<1e-6);checks[f'{split}_RGB_pose_correspondence']=all(sha(root/f['rgb'])==f['rgb_sha256'] and Image.open(root/f['rgb']).size==(160,120) and f['scene_id']=='office_0' and f['frame_id']==int(f['rgb'].split('/')[-1].split('.')[0]) for f in fs);splits[split]={'frame_ids':[f['frame_id'] for f in fs],'trajectory_ids':sorted({f['trajectory_id'] for f in fs}),'RGB_paths':[f['rgb'] for f in fs],'count':len(fs)}
 for sa,sb in itertools.combinations(splitframes,2):
  a,b=splitframes[sa],splitframes[sb];checks[f'{sa}_{sb}_ID_trajectory_hash_disjoint']=not ({f['frame_id'] for f in a}&{f['frame_id'] for f in b} or {f['trajectory_id'] for f in a}&{f['trajectory_id'] for f in b} or {f['rgb_sha256'] for f in a}&{f['rgb_sha256'] for f in b})
 assert all(checks.values());T=load_poses('train','cpu');center=T[:,:3,3].mean(0);scale=(T[:,:3,3]-center).square().sum(-1).mean().sqrt();stats={'center':center,'scale':scale};floor={}
 for kind in ['B','C']:
  teacher,_=load_teacher(kind);before=digest(teacher)
  with torch.no_grad():z=teacher(T);mean=z.mean(0);s=(z-mean).square().mean().sqrt();p=teacher.reconstruct_pose(z);stats[kind]={'mean':mean,'scale':s};floor[kind]={'train_teacher_latent_decoder':metrics(p,T),'latent_mean':mean.tolist(),'latent_scalar_RMS':float(s),'latent_coordinate_std':z.std(0).tolist(),'teacher_frozen_digest':before}
 torch.save(stats,OUT/'train_only_statistics.pt');write_json(OUT/'decoder_floor_train.json',floor);audit={'phase':'6DOF-3','scope':'office0, paired teacherseed101, one RGB seed401; no automatic office1 training','protocol':cfg,'dataset_manifest_sha256':sha(root/'transforms.json'),'K':meta['K'],'coordinate_convention':meta['coordinate_convention'],'splits':splits,'data_checks':checks,'normalization':'physical pose stats only office0 train; B/C latent stats only office0 train; pretrained teacher normalization was fitted on 2B train poses of two scenes and remains immutable','test_metadata_use':'ID/hash/convention integrity only; test RGB tensors and GT pose tensors are deferred until all model selections freeze','no_test_GT_initialization_alignment_or_optimization':True,'synthetic_RGB_added':False,'train_only_statistics_sha256':sha(OUT/'train_only_statistics.pt'),'hyperparameter_search':{'A':0,'B':0,'C':0},'frozen_teacher_and_decoder':True,'status':'audited_before_smoke'};write_json(OUT/'protocol_audit.json',audit)
 configs={}
 for kind in ['A','B','C']:
  torch.manual_seed(401);m=make_model(kind,stats);configs[kind]={'counts':m.counts(),'RGB_output_dim':9 if kind=='A' else 16,'teacher_seed':None if kind=='A' else 101,'teacher_checkpoint':None if kind=='A' else teacher_entry(kind),'teacher_stats':None if kind=='A' else {'mean':stats[kind]['mean'].tolist(),'scalar_scale':float(stats[kind]['scale'])}}
 assert configs['B']['counts']['RGB_trainable']==configs['C']['counts']['RGB_trainable'];write_json(OUT/'model_configuration.json',{'methods':configs,'RGB_backbone':cfg['RGB_backbone'],'same_backbone_all':True,'B_C_same_capacity':True,'B_C_same_loss':'latent normalized MSE + common physical t3 squared norm and SO3 geodesic squared, fixed unit weights','A_extra_difference':'direct physical baseline has9 output vs16 latent, no latent teacher loss; main controlled comparison B vs C','scene_normalization':{'center_m':center.tolist(),'scale_m':float(scale)},'no_RGB_pretrained_weights_or_download':True});print('AUDIT_AND_PREPARE_COMPLETE')
if __name__=='__main__':main()
