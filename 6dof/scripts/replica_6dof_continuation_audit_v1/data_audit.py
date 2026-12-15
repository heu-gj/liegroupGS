from common import *
from collections import Counter
from PIL import Image

def main():
 torch.set_num_threads(2);c=read(SIX/'configs/se3_deeplie_pretrain_v1/protocol.json');frozen=torch.load(PRE/'frozen_data.pt',weights_only=True,map_location='cpu');sources={};records=[];io=[]
 # Both original versions catalogued; nevermerge v1 rejected and v2 official.
 roots=[SIX/'data/processed/replica_office0_6dof_v1',SIX/'data/processed/replica_office0_6dof_v2',SIX/c['scene_datasets']['office_1']]
 for root in roots:
  p=root/'transforms.json'
  if not p.exists():records.append({'root':str(root),'available':False});continue
  d=read(p);scene=d.get('scene_id',d.get('scene'));frames=d['frames'];splits={}
  for split in ['train','val','test']:
   fs=[f for f in frames if f['split']==split];splits[split]={'count':len(fs),'trajectory_ids':sorted(set(f['trajectory_id'] for f in fs)),'frame_ids':[f['frame_id'] for f in fs]}
  allids=[f['frame_id'] for f in frames];traj={s:set(v['trajectory_ids']) for s,v in splits.items()};splitok=all(not(traj[a]&traj[b]) for a,b in [('train','val'),('train','test'),('val','test')]);maxRot=0.;maxInv=0.;maxCVGL=0.;poses=[];capture=[]
  for f in frames:
   T=np.array(f['T_c2w']);maxRot=max(maxRot,float(np.abs(T[:3,:3].T@T[:3,:3]-np.eye(3)).max()));W=f.get('T_w2c');G=f.get('T_c2w_habitat_opengl')
   if W is not None:maxInv=max(maxInv,float(np.abs(T@W-np.eye(4)).max()))
   if G is not None:maxCVGL=max(maxCVGL,float(np.abs(np.asarray(G)@np.diag([1,-1,-1,1])-T).max()))
   rp=root/f['rgb'];dp=root/f['depth'];row={'scene':scene,'dataset_root':str(root),'frame_id':f['frame_id'],'trajectory_id':f['trajectory_id'],'split':f['split'],'rgb_path':str(rp),'depth_path':str(dp),'rgb_exists':rp.is_file(),'depth_exists':dp.is_file(),'T_c2w_shape':list(T.shape),'all_pose_finite':bool(np.isfinite(T).all()),'rgb_sha_matches_metadata':None,'depth_sha_matches_metadata':None}
   if f.get('rgb_sha256') and rp.is_file():row['rgb_sha_matches_metadata']=sha(rp)==f['rgb_sha256']
   if f.get('depth_sha256') and dp.is_file():row['depth_sha_matches_metadata']=sha(dp)==f['depth_sha256']
   # Test only fileintegrity/labels schema, not distributions ormodel evaluation.
   if f['split'] in ['train','val']:
    poses.append(T);capture.append(f.get('capture_roll_pitch_yaw_deg'))
    with Image.open(rp) as im:row['RGB_size']=list(im.size)
   io.append(row)
  trainval=np.array(poses);cap=np.array(capture,dtype=float) if all(v is not None for v in capture) else None
  rec={'root':str(root),'available':True,'manifest_sha256':sha(p),'scene':scene,'raw_root':d.get('source_root'),'habitat_version':d.get('habitat_version'),'coordinate_convention':d.get('coordinate_convention'),'K':d['K'],'width':d['width'],'height':d['height'],'splits':splits,'trajectory_disjoint':splitok,'frame_ids_unique':len(allids)==len(set(allids)),'max_RtR_error_all_schema':maxRot,'max_Tc2w_Tw2c_error':maxInv,'max_CV_GL_conversion_error':maxCVGL,'trainval_xyz_ranges':{a:[float(trainval[:,i,3].min()),float(trainval[:,i,3].max())] for i,a in enumerate('xyz')},'trainval_recorded_roll_pitch_yaw_ranges_deg':{a:[float(cap[:,i].min()),float(cap[:,i].max()),float(cap[:,i].std())] for i,a in enumerate(['roll','pitch','yaw'])} if cap is not None else None,'test_used':'metadata schema/counts/IDs and filehash only; no numeric pose distribution, inference orselection','same_source_official_2B':str(root) in [str(SIX/v) for v in c['scene_datasets'].values()]}
  if rec['same_source_official_2B']:
   match={}
   for split in ['train','val']:
    actual=[f for f in frames if f['split']==split];x=frozen[split][scene];A=torch.tensor([f['T_c2w'] for f in actual],dtype=torch.float64);err=float((A-x['poses']).abs().max());match[split]={'frozen_ids_exact':x['frame_ids']==[f['frame_id'] for f in actual],'frozen_pose_max_abs_error':err,'frame_count':len(actual)};assert err==0 and match[split]['frozen_ids_exact']
   rec['frozen2B_match']=match
  records.append(rec)
 # Recover additionaldatasets referenced by history, do not evaluate any otherdataset.
 aug=read(SIX/'outputs/rgb_pose_trainonly_augmentation_v1/trainonly_augmentation_manifest.json');augkeys=list(aug);write(OUT/'audit/augmentation_scope_reference.json',{'path':str(SIX/'outputs/rgb_pose_trainonly_augmentation_v1/trainonly_augmentation_manifest.json'),'sha256':sha(SIX/'outputs/rgb_pose_trainonly_augmentation_v1/trainonly_augmentation_manifest.json'),'keys':augkeys,'scope':'840 RGB additions affect3E not2B/4C3 C0; do notmixdata size'})
 grid=read(SIX/'outputs/GridCell_SE3/step02_encoding_benchmark_v1/protocol_audit.json');write(OUT/'audit/dataset_audit.json',{'date':'2026-12-14','requested_root_unavailable':'/data1/users/zhangqun/projects/LiePoseGS','confirmed_root':str(ROOT),'authorisation':'user explicitly confirmedshares2','raw_Replica_root':read(SIX/'data/raw/replica_source.json')['read_only_external_root'],'raw_root_currently_exists':Path(read(SIX/'data/raw/replica_source.json')['read_only_external_root']).exists(),'datasets':records,'2B_frozen_data_sha256':sha(PRE/'frozen_data.pt'),'2B_manifest_sha256':sha(PRE/'data_sampling_manifest.json'),'GridCell_separate_split_difference':grid.get('split_difference_report'),'no_test_evaluation':True,'dataset_loader':str(SIX/'src/data/replica_dataset.py'),'other_local_scene_assets_not_evidence_of_experiment_usage':True});csvwrite(OUT/'raw/image_pose_integrity.csv',io);print('DATA_AUDIT_COMPLETE',len(records),'frames',len(io),'frozen2Bmatches',flush=True)
if __name__=='__main__':main()
