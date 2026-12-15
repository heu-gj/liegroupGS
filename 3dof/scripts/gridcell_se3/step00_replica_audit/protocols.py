from common import *
from collections import defaultdict
import importlib.util

def split_proposal():
    d=read(DATA/'transforms.json');fs=d['frames'];poses=read(OUT/'pose_distribution.json')
    historical={s:[f['frame_id'] for f in fs if f['split']==s] for s in ['train','val','test']};group={s:sorted({f['trajectory_id'] for f in fs if f['split']==s}) for s in historical}
    labels=np.array(['train']*14+['val']*3+['test']*3)[np.random.default_rng(0).permutation(20)]
    assert all(f['split']==labels[int(f['trajectory_id'].split('_')[-1])] for f in fs)
    guardpairs=[r for r in poses['cross_trajectory_near_pairs'] if r['cross_split'] and r['translation_m']<=.1 and r['rotation_deg']<=10]
    excluded=sorted({r[k] for r in guardpairs for k in ['id_a','id_b']});proposed={s:[i for i in ids if i not in excluded] for s,ids in historical.items()}
    # Trajectory-group alternative, with original TRAIN membership immutable.
    held=group['val']+group['test'];constraints=[(r['trajectory_a'],r['trajectory_b']) for r in guardpairs];options=[]
    for valgroup in itertools.combinations(sorted(held),3):
        valset=set(valgroup);testset=set(held)-valset
        if any((a in valset)!=(b in valset) for a,b in constraints):continue
        changes=len(valset.symmetric_difference(set(group['val'])));key=hashlib.sha256(('20261127|'+'|'.join(valgroup)).encode()).hexdigest();options.append((changes,key,sorted(valset),sorted(testset)))
    options.sort();alternative=options[0] if options else None
    write('split_proposal.json',dict(status='proposal_only_not_applied',source_manifest_sha256=sha(DATA/'transforms.json'),scene='office_0',capture_seed=0,historical_assignment_seed=0,proposal_tie_seed=20261127,
      historical=dict(counts={s:len(v) for s,v in historical.items()},frame_ids=historical,trajectory_ids=group,whole_trajectory_assignment_reproduced=True),
      recommended=dict(name='whole_trajectory_v2_with_symmetric_near_pose_guard',unit='entire trajectory stays in one split; near-duplicate cross-split endpoints quarantined, no frame reassigned',frame_ids=proposed,counts={s:len(v) for s,v in proposed.items()},trajectory_ids=group,quarantine_frame_ids=excluded,
        near_pose_guard=dict(translation_m=.1,rotation_deg=10,logic='AND',rule='quarantine both endpoints of every cross-split close pair, deterministic and label-geometry-only; no model score',pairs=guardpairs),
        rationale='retain all original TRAIN trajectories and prevent the observed val/test near pose pair; no old file edited; no RGB/depth used from quarantine in optimization or evaluation'),
      alternative_300_frame_trajectory_partition=dict(status='proposal_only',original_train_unchanged=True,validation_trajectory_ids=alternative[2],test_trajectory_ids=alternative[3],changed_trajectory_count=alternative[0],rule='enumerate 3/3 heldout trajectory partitions; force every guard-linked pair same split; minimize changes to old labels, deterministic SHA seed tie',validation_frame_ids=[f['frame_id'] for f in fs if f['trajectory_id'] in alternative[2]],test_frame_ids=[f['frame_id'] for f in fs if f['trajectory_id'] in alternative[3]]) if alternative else dict(status='not_feasible'),
      adjacency_leakage_check='No trajectory contributes frames to multiple splits; consecutive frame_id across distinct trajectories is not a timestamp or adjacent physical frame',
      residual_risks=['Same-scene surfaces and trajectories overlap spatially; this is reconstruction interpolation, not spatial extrapolation','0.1m/10deg is an engineering guard, not a universal proof of no visual near duplicates','Original val/test already used historically; new name does not create a blind test','Any old augmentation must remain tied to source TRAIN trajectory and excluded from heldout; default not included'],
      spatial_region_holdout=dict(status='not_run',scope='optional future separate extrapolation track after train-region, boundary buffer and visibility rules fixed; no GT/model-performance-driven region selection now'),
      no_source_split_modified=True,no_new_dataset_written=True))

def noise_protocol():
    d=read(DATA/'transforms.json');T=torch.tensor([f['T_c2w'] for f in d['frames']]);N=len(T);levels=[(.05,5),(.1,10)];seeds=[2026112701,2026112702,2026112703];samples={};records=[]
    for seed in seeds:
        rng=np.random.default_rng(seed);rawW=torch.from_numpy(rng.normal(size=(N,3)));rawV=torch.from_numpy(rng.normal(size=(N,3)))
        for length,deg in levels:
            w=rawW*(math.radians(deg)/rawW.norm(dim=-1).square().mean().sqrt());v=rawV.clone()
            raw=se3_exp(torch.cat((w,v),-1));v*=length/raw[:,:3,3].norm(dim=-1).square().mean().sqrt();xi=torch.cat((w,v),-1);delta=se3_exp(xi);noisy=T@delta
            measured_t=(noisy[:,:3,3]-T[:,:3,3]).norm(dim=-1);measured_r=rotation_geodesic(T[:,:3,:3],noisy[:,:3,:3])*180/math.pi
            recovered=se3_log(inverse(T)@noisy);roundtrip=float((se3_exp(recovered)-delta).abs().max());R=noisy[:,:3,:3];orth=float((R.transpose(-1,-2)@R-torch.eye(3)).abs().max())
            assert abs(float(measured_t.square().mean().sqrt())-length)<1e-12 and abs(float(measured_r.square().mean().sqrt())-deg)<1e-9 and orth<1e-12
            key=f'seed{seed}_{int(length*1000)}mm_{deg}deg';samples[key+'_xi_omega_v']=xi.numpy();samples[key+'_delta_T']=delta.numpy()
            records.append(dict(seed=seed,translation_target_RMS_m=length,rotation_target_RMS_deg=deg,scope='300 pose audit-only perturbations, not applied to source or supplied as training data',
              physical_translation_m=stats(measured_t),rotation_geodesic_deg=stats(measured_r),twist_v_norm_m=stats(v.norm(dim=-1)),world_delta_xyz_RMS=np.sqrt(np.mean((noisy[:,:3,3]-T[:,:3,3]).numpy()**2,axis=0)).tolist(),
              camera_delta_xyz_RMS=np.sqrt(np.mean(delta[:,:3,3].numpy()**2,axis=0)).tolist(),rotation_axis_second_moment=(w/w.norm(dim=-1,keepdim=True)).T@(w/w.norm(dim=-1,keepdim=True))/N,
              rotation_orthogonality_error=orth,ExpLog_matrix_roundtrip_max_error=roundtrip,per_split={s:dict(n=sum(f['split']==s for f in d['frames']),translation_RMS_m=float(measured_t[[f['split']==s for f in d['frames']]].square().mean().sqrt()),rotation_RMS_deg=float(measured_r[[f['split']==s for f in d['frames']]].square().mean().sqrt())) for s in ['train','val','test']}))
    np.savez_compressed(OUT/'noise_audit_samples.npz',**samples)
    write('noise_protocol.json',dict(status='protocol_plus_CPU_audit_probe_only',convention='T_c2w, column points, xi=[omega(rad),v(m)]',perturbation='T_noisy=T_clean Exp(xi); right-multiplied camera-local',
      rotation_noise_frame='original clean camera local frame; isotropic rotation-vector direction',translation_noise_frame='Exp displacement V(omega)v in original clean camera local frame; world displacement R_clean Vv',
      amplitude_definition='empirical RMS of physical Euclidean camera-centre displacement and SO3 geodesic angle, not per-axis sigma and not every-frame fixed magnitude',
      generation='independent isotropic Gaussian raw blocks; rescale omega RMS to target; use actual Exp to rescale v until physical translation RMS equals target; never edit matrix elements',
      paired_levels='same raw vectors per seed for both levels, but independently correct V-coupled v scale',seeds=seeds,N_per_probe=N,records=records,
      proposed_training_scope='noise only TRAIN optimization cameras; validation/test GT used only in explicitly labelled Oracle rendering/evaluation; if estimating heldout cameras, predeclare a separate inference protocol',
      audit_vs_future='Full300 audit probes verify generator statistics only. Future training must normalize on TRAIN only and regenerate from frozen IDs/seed; heldout labels never set TRAIN noise scale. No source camera file or checkpoint changed.',
      saved_probe_file='noise_audit_samples.npz',new_training_dataset_written=False,optimizer_steps=0,GPU_used=False,linearized_v_equals_physical_t_claimed=False))

def other_data():
    discovery=read(OUT/'dataset_discovery.json');rows=[]
    for info in discovery['project_dataset_manifests']:
        p=Path(info['path']);d=read(p)
        if p.parent in [DATA,ROOT/'6dof/data/processed/replica_office0_6dof_v1']:continue
        bad=[];ratios=[];hashbad=[];shapes=[]
        for f in d['frames']:
            rgb=p.parent/f['rgb'];depth=p.parent/f['depth'];im=np.array(Image.open(rgb).convert('RGB'));z=np.load(depth,allow_pickle=False);shapes.append((list(im.shape),list(z.shape)))
            if im.shape[:2]!=z.shape:bad.append(f['frame_id'])
            if sha(rgb)!=f['rgb_sha256'] or sha(depth)!=f['depth_sha256']:hashbad.append(f['frame_id'])
            ratios.append(float((np.isfinite(z)&(z>.15)&(z<20)).mean()))
        rows.append(dict(path=str(p.parent),scene_id=d['scene_id'],N=len(d['frames']),RGB_count=len(list((p.parent/'rgb').glob('*'))),depth_count=len(list((p.parent/'depth').glob('*'))),shape_mismatch=bad,hash_mismatch=hashbad,valid_depth_015_20=stats(ratios),split_counts={s:sum(f['split']==s for f in d['frames']) for s in sorted({f['split'] for f in d['frames']})},first_frame_keys=list(d['frames'][0]),
          reuse='secondary scene only' if d['scene_id']=='office_1' else 'train-only rendered augmentation; exclude by default from new primary dataset; source-anchor provenance mandatory',
          manifest_status=d.get('status','not_specified'),note='Manifest status can be pre-audit; finalization/validation reports take precedence for eligibility, never infer approval from file existence'))
    write('additional_Replica_capture_audit.json',dict(captures=rows,all_files_opened_and_hash_checked=True,no_training=True))

if __name__=='__main__':setup();split_proposal();noise_protocol();other_data();print('SPLIT / NOISE / OTHER REPLICA AUDIT COMPLETE',flush=True)
