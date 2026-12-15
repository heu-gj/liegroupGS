from common import *

STAGES=[
('6DOF-1','replica_6dof_baseline_v1','office_0 v2','RGB-D-initialized 3DGS E0/E1/E2, full SE3 correction; E0 uses GT train cameras, test render Oracle'),
('6DOF-1B','replica_6dof_baseline_v1b','office_0 v2 + office_1 separate capture','multi-seed baseline/axis diagnosis; existing checkpoint conditional on scene/split'),
('6DOF-2A','se3_deeplie_v1','office_0 v2 TRAIN numeric poses + TRAIN RGB in frozen-scene diagnosis','pose-only 600-step smoke plus frozen Gaussian photometric diagnosis; no new RGB dataset'),
('6DOF-2B','se3_deeplie_pretrain_v1','office_0 v2 + office_1 TRAIN numeric poses','A/B/C full R+t 16D pose representation pretraining, GT pose supervision disclosed'),
('6DOF-3','rgb_pose_encoder_pilot_v1','office_0 v2','RGB -> full SE3 pilot, frozen Gaussian E0 Oracle scene, poor unseen-trajectory generalization'),
('6DOF-3D','rgb_pose_generalization_diagnosis_v1','office_0 v2 train/val only','read-only generalization/normalization/label diagnosis; not new training'),
('6DOF-3E','rgb_pose_trainonly_augmentation_v1','office_0 v2 210 TRAIN + 840 train-only renders','A0/A1 completed; B/C augmentation arms not_run_by_stage_gate; old split retained'),
('6DOF-4A','se3_deeplie_gs_local_v1','office_0 v2 TRAIN','noisy-anchor proximity priors, no independent relative observation; fullSE3+Gaussian experiment'),
('6DOF-4B','se3_deeplie_constraint_audit_v1','office_0 v2 210 TRAIN RGB-D','192 independent RGB-D relative edges, 18 components; constrained mechanism audit'),
('6DOF-4C','se3_deeplie_crossview_loop_v1','office_0 v2 210 TRAIN RGB-D','1347 observed edges incl768cross; 207-node component+3isolated; severe loop tail'),
('6DOF-4C-1','se3_deeplie_diagnosis_v1','office_0 v2 TRAIN + old pose-only synthetic','exact group matrices, approximate learned encoder closure; no new training'),
('MS Step1B','MS_SE3_DeepLie/step1B','no Replica RGB-D loaded','analytical SE3/math fixtures; not an office_0 reconstruction experiment'),
('MS Step1C','MS_SE3_DeepLie/step1C','new controlled synthetic SE3 tensors, not Replica observations','24D four-pose observations -> six-dimensional correction; not a Replica task checkpoint'),
('MS Step1D.0','MS_SE3_DeepLie/step1D.0','saved analytic SE3 probes only','CPU mathematical A/B/C/D audit; no encoder/Replica scene training')]

def main():
    setup();paths=[];matrix=[]
    for label,folder,data,note in STAGES:
        base=ROOT/'6dof/outputs'/folder;assert base.is_dir()
        docs=list(base.glob('*.md'));js=[p for p in base.glob('*.json') if not any(s in p.name for s in ['protected_before','protected_after','manifest','sha256','inventory'])]
        paths+=docs+js+list((base/'config').glob('*.json'))
        matrix.append(dict(stage=label,path=str(base),actual_data_scope=data,full_6DOF_geometry=True,uses_Replica_pixels=label in ['6DOF-1','6DOF-1B','6DOF-2A','6DOF-3','6DOF-3D','6DOF-3E','6DOF-4A','6DOF-4B','6DOF-4C'],note=note,
          historical_train_val_test='210/45/45, whole trajectories' if 'v2' in data else 'not_applicable: pose/math synthetic or pooled pose task',source_docs=[str(p) for p in docs]))
    paths += [ROOT/'6dof'/p for p in ['docs/coordinate_conventions.md','docs/replica_coordinate_correction.md','docs/evaluation_protocol.md','docs/reproduction.md','configs/replica_6dof_baseline.yaml','scripts/generate_replica_6dof.py','scripts/run_po3dgs_6dof.py','scripts/common.py','scripts/audit_replica_6dof.py','src/cameras/se3.py','src/data/replica_dataset.py','src/gs/renderer_6dof.py','src/gs/gaussian_model.py','src/se3_deeplie_v1/representation.py','src/ms_se3_deeplie_v1/se3_ops.py','src/ms_se3_deeplie_v1/analytical.py','src/ms_se3_deeplie_step1c/model.py','src/ms_se3_deeplie_step1c/losses.py','configs/se3_deeplie_pretrain_v1/protocol.json']]
    paths+=list((ROOT/'6dof/outputs/se3_deeplie_crossview_loop_v1/scripts').glob('*.py'))
    # Include old GridCell/Deep Lie source as a *non-reusable* structural contrast.
    old=ROOT/'3dof/src/lie/deep_lie.py'
    if old.exists():paths.append(old)
    for p in (ROOT/'3dof').glob('**/*grid*.py'):
        if '/legacy/' not in str(p):paths.append(p)
    files=[]
    for p in sorted(set(paths)):
        assert p.is_file(),str(p);s=p.read_text();files.append(dict(path=str(p),sha256=sha(p),size=p.stat().st_size,read_complete=True,line_count=len(s.splitlines())))
    # Read and verify existing immutable checkpoint manifests, no deserialization/forward.
    ck=[]
    base=ROOT/'6dof/outputs/replica_6dof_baseline_v1/pilot_seed0_v1';summary=read(base/'summary.json')
    for kind,r in summary['methods'].items():
        p=ROOT/'6dof'/r['checkpoint'];assert sha(p)==r['checkpoint_sha256'];ck.append(dict(stage='6DOF-1',kind=kind,path=str(p),sha256=sha(p),hash_matches=True,selected_step=r['selected_step'],reuse='scene engineering/reference only; E0 is GT-camera scene, not unknown-pose initialization',loaded=False))
    for stage in ['se3_deeplie_pretrain_v1','rgb_pose_encoder_pilot_v1','rgb_pose_trainonly_augmentation_v1']:
        mp=ROOT/'6dof/outputs'/stage/'checkpoint_manifest.json';manifest=read(mp);files.append(dict(path=str(mp),sha256=sha(mp),size=mp.stat().st_size,read_complete=True,line_count=len(mp.read_text().splitlines())))
        for row in manifest['entries']:
            if 'best_path' in row:filepath=row['best_path'];expected=row['best_sha256'];kind=row['kind'];step=row.get('best_step')
            else:filepath=row['path'];expected=row['sha256'];kind=row['group']+'/'+row['kind'];step=row.get('step')
            p=Path(filepath) if Path(filepath).is_absolute() else ROOT/'6dof'/filepath
            actual=sha(p);assert actual==expected
            ck.append(dict(stage=stage,kind=kind,path=str(p),sha256=actual,hash_matches=True,selected_step=step,seed=row.get('seed',row.get('RGB_seed')),reuse='frozen conditional diagnostic only, not GridCell3D checkpoint or proof of unknown-pose performance',loaded=False))
    write('historical_experiment_audit.json',dict(stages=matrix,files=files,coordinate_actual='T_c2w OpenCV; T_w2c=inverse for gsplat; canonical +Y up; saved full R,t',legacy_twist='rho_phi=[v,omega], meters/radians; right T Exp',MS_twist='omega_v; explicit permutation adapter mandatory',
       mathematical_vs_RGBD='MS1B/1C/1D0 fullSE3 algebra/synthetic does not mean they used Replica images',checkpoints=ck,checkpoint_payloads_deserialized=False,legacy_source_modified=False))
    write('artifact_inventory.json',dict(date='2026-11-27',read_historical_text_files=files,read_count=len(files),read_Replica_captures='replica_data_audit.json + additional_Replica_capture_audit.json',checkpoint_byte_verification_count=len(ck),
      directory_map=[dict(requested=str(p),resolved=str(p.resolve())) for p in NEW_LOGICAL],python_executable=sys.executable,python_version=sys.version,torch_version=torch.__version__,CUDA_initialized=torch.cuda.is_initialized(),no_training=True))
    csvwrite('historical_experiment_matrix.csv',matrix)
    print('HISTORY AUDIT COMPLETE',len(matrix),'stages',len(files),'files',len(ck),'checkpoint byte hashes verified',flush=True)
if __name__=='__main__':main()
