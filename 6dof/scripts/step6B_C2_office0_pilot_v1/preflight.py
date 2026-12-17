"""Verify historical C1 assets and run office_0-only chart diagnostics on CPU."""
from collections import defaultdict
import csv
from pathlib import Path
import os
import subprocess
import sys

import numpy as np
import torch
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
SIX = HERE.parents[1]
ROOT = SIX.parent
NAME = HERE.name
OUT = SIX / 'outputs/MS_SE3_DeepLie' / NAME

# Import Step6B-R2's preflight helpers without running either historical entry point.
sys.path.insert(0, str(HERE.parent / 'step6B_R2_remediation_v1'))
from run import check_augmentation, chart_transforms, old
from core import normalizer, schedule, window_pool
from src.se3_deeplie_v1.representation import PoseRepresentation

SCENE = 'office_0'
SEEDS = (101, 202, 303)
pilot = old.pilot
sha = pilot.sha256
read = pilot.read_json


def write(name, value):
    pilot.write_json(OUT / name, value)


def csv_write(name, fields, rows):
    with (OUT / name).open('x', newline='') as file:
        writer = csv.DictWriter(file, fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def inventory():
    result = {}
    for top in (ROOT / '3dof', SIX):
        for folder, dirs, files in os.walk(top):
            dirs[:] = [d for d in dirs if d not in (NAME, '__pycache__', '.git')]
            for f in files:
                if f.endswith('.pyc'):
                    continue
                p = Path(folder) / f
                s = p.lstat()
                result[str(p.relative_to(ROOT))] = [s.st_size, s.st_mtime_ns, s.st_mode, s.st_ino]
    return result


def scenes():
    # This historical binary only contains train/val, packaged jointly. Use only office_0.
    path = pilot.PRE / 'frozen_data.pt'
    old.track(path, read(pilot.PRE / 'protocol_freeze.json')['data_sha256'])
    raw = torch.load(path, map_location='cpu', weights_only=True)
    assert set(raw) == {'train', 'val', 'bounds', 'normalization', 'training_only'}
    manifest = old.verified_json(pilot.PRE / 'data_sampling_manifest.json')
    index = {}
    for split in ('train', 'val'):
        saved = raw[split][SCENE]
        m = manifest['split_lists'][SCENE][split]
        assert saved['frame_ids'] == m['frame_ids']
        assert sorted(set(saved['trajectory_ids'])) == m['trajectory_ids']
        assert len(saved['poses']) == {'train':210, 'val':45}[split]
        index[SCENE, split] = dict(T=saved['poses'].double(), id=np.array(saved['frame_ids']),
                                  trajectory=np.array(saved['trajectory_ids']))
    return index, manifest, np.deg2rad(raw['bounds']['r_median_deg'])


def checkpoint_assets(settings, index):
    summary = old.verified_json(old.A6 / 'training_summary.json')
    receipt = old.verified_json(old.A6 / 'delivery_verification.json')['artifact_sha256']
    protocol_sha = sha(old.A6 / 'protocol.json')
    train = index[SCENE, 'train']
    pools = window_pool(train, 'train')
    n = normalizer(train)
    actual_seeds = sorted(int(k.split('/')[1]) for k in summary['runs']
                          if k.startswith(SCENE + '/') and k.endswith('/C1'))
    assert actual_seeds == settings['seeds'] == list(SEEDS)
    assert settings['training']['steps'] == 5000 and settings['training']['batch'] == 96
    assert summary['steps_per_run'] == 5000
    models, checked = {}, {}
    for seed in actual_seeds:
        run = summary['runs'][f'{SCENE}/{seed}/C1']
        run_path = old.A6 / run['path']
        schedule_path = run_path.parent / 'sample_schedule.npz'
        schedule_sha = old.track(schedule_path, run['schedule_sha256'])
        regenerated = schedule(pools, seed, SCENE, 5000)
        with np.load(schedule_path, allow_pickle=False) as stored:
            assert set(stored.files) == {k for k in regenerated if k.endswith('_ids')}
            assert all(np.array_equal(stored[k], regenerated[k]) for k in stored.files)
            shapes = {k:list(stored[k].shape) for k in stored.files}
        logs = run_path / 'training.jsonl'
        old.track(logs, receipt[str(logs.relative_to(old.A6))])
        records = [line for line in logs.read_text().splitlines() if line]
        import json
        assert [json.loads(line)['step'] for line in records] == list(range(1,5001))
        artifacts = {}
        for step in (0, 5000):
            p = run_path / f'step{step:04d}.pt'
            h = old.track(p, run['checkpoint_hashes'][str(step)])
            ck = torch.load(p, map_location='cpu', weights_only=True)
            assert (ck['scene'], ck['seed'], ck['step'], ck['method']) == (SCENE, seed, step, 'C1')
            assert ck['protocol_sha256'] == protocol_sha and ck['schedule_sha256'] == schedule_sha
            model = PoseRepresentation('C', **n)
            model.load_state_dict(ck['model'], strict=True)
            assert torch.equal(model.normalizer.center, n['center'].float())
            assert torch.equal(model.normalizer.scale, n['scale'].float())
            artifacts[str(step)] = dict(path=str(p.relative_to(ROOT)), sha256=h)
            if step == 5000:
                models[seed] = model.double().eval().requires_grad_(False)
        checked[str(seed)] = dict(checkpoints=artifacts, schedule_sha256=schedule_sha,
            schedule_path=str(schedule_path.relative_to(ROOT)), schedule_shapes=shapes,
            matches_regenerated_schedule=True, rows_in_training_log=len(records),
            training_log=str(logs.relative_to(ROOT)), train_normalizer=dict(center=n['center'].tolist(), scale=float(n['scale'])),
            first_logged_update=json.loads(records[0])['step'])
    return models, checked


def geometry_support(index, manifest, normalizer_model, rotation_scale):
    train = index[SCENE,'train']
    origin = train['T']
    tracks = train['trajectory']
    norm = normalizer_model.normalizer
    transforms = chart_transforms(norm.center)
    augmented_poses = (transforms[:,None] @ origin).flatten(0,1)
    empty = dict(real=origin, real_groups=tracks, synthetic=origin[:0], synthetic_groups=tracks[:0])
    domain = old.TrainDomain(empty, norm, rotation_scale)
    _, _, aug = old.pose_features(augmented_poses, norm, rotation_scale)
    aug_tags = np.tile(tracks, len(transforms))
    historical = old.verified_json(old.OUT / 'input_distribution_audit.json')
    anchor = torch.tensor(historical['chart_A'], dtype=torch.float64)
    archived = historical['entries'][f'{SCENE}/101/C1']
    radius = domain.support_threshold
    assert abs(radius-archived['calibration']['joint_nn_threshold']) < 1e-12
    assert abs(radius-3.0530212550470055) < 1e-12
    calibration = np.concatenate([cdist(domain.real[tracks==tid],aug[aug_tags!=tid]).min(1)
                                  for tid in sorted(set(tracks))])
    alternate = float(np.quantile(calibration,.95))
    root = SIX / Path(manifest['sources'][SCENE]['path']).parent
    frames, _ = old.allowed_index(SCENE,root,index)
    groups = defaultdict(list)
    for frame in frames:
        groups[frame['split'],frame['trajectory_id']].append(frame)
    for seq in groups.values():
        seq.sort(key=lambda f:f['trajectory_frame'])
    graph = old.verified_json(old.OUT / 'pnp_edges_train_val.json')
    cases, samples = [], []
    metrics = ('c1_original', 'augmented_frozen_radius', 'augmented_recalibrated')
    for split in ('train','val'):
        queries = defaultdict(list)
        for entry in graph:
            if (entry['scene'],entry['split']) != (SCENE,split):
                continue
            tid = entry['trajectory']
            chain = pilot.step5a.chain(groups[split,tid], entry['A'])
            for edge in entry['A']:
                i,j = edge['frame_i'],edge['frame_j']
                if i in chain and j in chain:
                    ui = anchor @ torch.from_numpy(chain[i])
                    uj = anchor @ torch.from_numpy(chain[j])
                    obs = ui @ torch.tensor(edge['T_ij_obs'],dtype=torch.float64)
                    queries[tid].append((edge['edge_id'],torch.stack((ui,uj,obs))))
        for h, endpoint in enumerate(('source','initial_target','observed_target')):
            pooled = []
            for tid, points in sorted(queries.items()):
                edge_id, P = zip(*points)
                T = torch.stack(P)[:,h]
                _,_,features = old.pose_features(T,norm,rotation_scale)
                exclude = tid if split == 'train' else None
                d,_,_ = domain.nearest(features,exclude)
                q = cdist(features, aug if exclude is None else aug[aug_tags!=tid]).min(1)
                assert np.all(q <= d + 1e-12)
                supported = np.column_stack((d<=radius,q<=radius,q<=alternate))
                for k,e in enumerate(edge_id):
                    samples.append(dict(split=split,trajectory=tid,endpoint=endpoint,edge_id=e,
                                        original_nn_distance=d[k],augmented_nn_distance=q[k]))
                pooled.append(supported)
                cases.append(coverage(split,tid,endpoint,metrics,supported))
            cases.append(coverage(split,'pooled',endpoint,metrics,np.concatenate(pooled)))
    lookup = {(r['split'],r['trajectory'],r['endpoint']):r for r in cases}
    for (split,tid,endpoint),r in lookup.items():
        h = archived['rows'].get(f'A/{split}/{tid}/{endpoint}')
        if h:
            assert h['count'] == r['observations'] and abs(h['support']-r['c1_original_rate'])<1e-14
    training = lookup['train','pooled','observed_target']
    validation = lookup['val','pooled','observed_target']
    for r, expected in ((training,(468,419,448,399)),(validation,(105,105,105,84))):
        assert (r['observations'], *(r[k+'_n'] for k in metrics)) == expected
    axis_order = ['x_m','y_m','z_m','rx_rad','ry_rad','rz_rad']
    def axis_summary(T):
        rot_as_T = T.clone()
        rot_as_T[:,:3,3] = 0
        phi = old.se3_log(rot_as_T)[:,3:]
        coords = torch.cat((T[:,:3,3]-norm.center,phi),dim=1)
        return {k:dict(std=float(values.std()),p05=float(torch.quantile(values,.05)),
                       p95=float(torch.quantile(values,.95))) for k,values in zip(axis_order,coords.T)}
    gate_cases = [r for r in cases if (r['split']=='train' and r['trajectory']=='pooled') or
                  (r['split']=='val' and r['trajectory']!='pooled')]
    details = dict(original_radius=radius, train_only_p95_recalibrated_radius=alternate, support_gate=.90,
        historical_train_obs=training, historical_val_obs=validation,
        augmented_reference_primary_gate=all(r['augmented_frozen_radius_rate']>=.9 for r in gate_cases),
        augmented_reference_sensitivity_gate=all(r['augmented_recalibrated_rate']>=.9 for r in gate_cases),
        evaluated_endpoints=len(samples), training_frames=len(origin),
        expanded_reference_frames=len(augmented_poses), expanded_reference_is_not_a_trained_model=True,
        training_reference_distribution=dict(original=axis_summary(origin),augmented=axis_summary(augmented_poses)),
        rotation_axis_convention='world absolute rotation principal log, radians; descriptive coordinates',
        per_trajectory=cases)
    return details, cases, samples


def coverage(split, tid, endpoint, metrics, supported):
    row = dict(split=split, trajectory=tid, endpoint=endpoint, observations=len(supported))
    for name, col in zip(metrics, supported.T):
        row[name + '_n'] = int(col.sum())
        row[name + '_rate'] = float(col.mean())
    return row


def orientation_indices(window_ids, rng):
    """Keys identify a contiguous window by length and the original window ID."""
    _, reverse = np.unique(window_ids, axis=0, return_inverse=True)
    count = int(reverse.max()) + 1
    return rng.integers(24, size=count)[reverse]


def check_sampling(ids_file):
    with np.load(ids_file, allow_pickle=False) as stored:
        arrays = {int(k.removeprefix('long_k').removesuffix('_ids')):stored[k] for k in stored if k.startswith('long_k')}
        arrays[1] = stored['adjacent_ids']
    a, b = (np.random.default_rng(np.random.SeedSequence(401, spawn_key=(0,))) for _ in range(2))
    counts = np.zeros(24,dtype=int)
    duplicate_count = 0
    for step in range(100):
        keys = np.concatenate([np.column_stack((np.full(len(ids[step]),k),ids[step]))
                               for k,ids in sorted(arrays.items())])
        x = orientation_indices(keys,a)
        assert np.array_equal(x,orientation_indices(keys,b))
        assert len(x) == len(keys) == 144
        distinct = np.unique(keys,axis=0)
        assert len(np.unique(np.column_stack((keys,x)),axis=0)) == len(distinct)
        counts += np.bincount(x,minlength=24)
        duplicate_count += len(keys) - len(distinct)
    return dict(status='dry_run_only', historical_schedule_seed=101, augmentation_rng_seed=401,
                batches_checked=100, duplicate_window_slots_checked=duplicate_count,
                orientation_counts=counts.tolist(), gradients_updated=0)


def historical_metrics():
    groups = {
        'per_trajectory_motion.csv': ('c1_vs_c2_equivariance.csv', ('scenario','c1_seed','c2_seed','k','trajectory','c1_normalized_rmse','c2_normalized_rmse','status')),
        'per_scene_seed_metrics.csv': ('c1_vs_c2_pose_recovery.csv', ('scenario','c1_seed','c2_seed','c1_translation_rmse_m','c1_rotation_rmse_deg','c2_translation_rmse_m','c2_rotation_rmse_deg','status'))
    }
    blocked = 'blocked_missing_paired_step6a_seed401'
    for source, (target, fields) in groups.items():
        path = old.A6 / source
        old.track(path)
        with path.open(newline='') as file:
            historical = [r for r in csv.DictReader(file) if r['scene']==SCENE and r['method']=='C1']
        rows = []
        if 'k' in fields:
            for r in historical:
                if int(r['k']) in (1,3,5,8,10):
                    rows.append(dict(scenario='historical_reference_only',c1_seed=r['seed'],k=r['k'],
                        trajectory=r['trajectory'],c1_normalized_rmse=r['normalized_rmse'],status='unpaired_reference'))
            for k, tid in sorted({(r['k'],r['trajectory']) for r in rows},key=lambda x:(int(x[0]),x[1])):
                rows.append(dict(scenario='requested_pair',c1_seed=401,c2_seed=401,k=k,trajectory=tid,status=blocked))
        else:
            for r in historical:
                rows.append(dict(scenario='historical_reference_only',c1_seed=r['seed'],
                    c1_translation_rmse_m=r['translation_rmse_m'],c1_rotation_rmse_deg=r['rotation_rmse_deg'],
                    status='unpaired_reference'))
            rows.append(dict(scenario='requested_pair',c1_seed=401,c2_seed=401,status=blocked))
        csv_write(target,fields,rows)


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    cfg = read(SIX/'configs'/NAME/'protocol_lock.json')
    assert old.git('rev-parse','HEAD') == cfg['base_commit']
    initial = inventory()
    write('protocol_lock.json',cfg)
    for name in ('diagnosis.md','c2_mathematical_derivation.md','decision.json'):
        old.track(SIX/'results/step6B_R2_remediation_v1'/name)
    for name in ('augmentation.py','run.py'):
        old.track(HERE.parent/'step6B_R2_remediation_v1'/name)
    for name in ('core.py','run.py','report.py'):
        old.track(HERE.parent/'step6A_relative_sequence_v1'/name)
    for p in (SIX/'src/cameras/se3.py', SIX/'src/se3_deeplie_v1/representation.py',
              SIX/'src/se3_deeplie_v1/losses.py', HERE.parent/'step6B_multiview_geometry_v1/preflight.py'):
        old.track(p)
    settings = old.verified_json(old.A6/'protocol.json')
    config_path = SIX/'configs/step6A_relative_sequence_v1/protocol.json'
    old.track(config_path,(old.A6/'protocol.sha256').read_text().strip())
    assert sha(config_path)==sha(old.A6/'protocol.json')
    index, manifest, rotation_scale = scenes()
    models, checked = checkpoint_assets(settings,index)
    seed = cfg['paired_seed_required']
    # This entry point only investigates the historical stop condition and performs a dry run.
    assert str(seed) not in checked and seed not in settings['seeds']
    assert not (old.A6/'formal'/SCENE/f'seed{seed}').exists()
    prior_c1_path = SIX/'outputs/se3_deeplie_equivariance_improve_v1/training_configs/seed401_C1.json'
    earlier = old.verified_json(prior_c1_path)
    assert earlier['stage']=='6DOF-4C-3' and earlier['seed']==401
    write('checkpoint_manifest.json',dict(requested_seed=seed, missing=['C1 step0000','C1 fixed schedule','C1 step5000'],
        historical_office0_step6a_seeds=checked, c2_checkpoints=[], updates=0,
        other_seed401=dict(path=str(prior_c1_path.relative_to(ROOT)), stage=earlier['stage'],
                           seed=earlier['seed'], balanced_synthetic_fraction=earlier['balanced_synthetic_fraction'],
                           matches_step6a=False)))
    from core import jacobian_audit
    dry_run = check_sampling(ROOT/checked['101']['schedule_path'])
    math = {str(s):check_augmentation(index[SCENE,'train'],m,settings) for s,m in models.items()}
    val = index[SCENE,'val']
    jac = {str(s):jacobian_audit(m,val['T']) for s,m in models.items()}
    assert all(j['min_rank']==6 and j['fd_max'] <= settings['evaluation']['smoke']['jacobian_fd_abs'] for j in jac.values())
    write('c2_augmentation_audit.json',dict(office0_geometry_checks_historical_c1=math,
        repeated_window_sampling_dry_run=dry_run, c2_trained=False, smoke_optimizer_updates=0))
    write('jacobian_audit.json',dict(historical_office0_c1_validation=jac,
        validation_trajectories=sorted(set(val['trajectory'])), c2_status='not_trained'))
    support, rows, samples = geometry_support(index,manifest,models[101],rotation_scale)
    write('support_rate_reproduction.json',support)
    csv_write('support_by_trajectory.csv', list(rows[0]), rows)
    csv_write('support_endpoint_distances.csv',list(samples[0]),samples)
    historical_metrics()
    csv_write('training_log.csv',('step','seed','status','loss','reconstruction','metric','variance_floor','base_eq','extra_eq','grad_norm'),[])
    gpu = subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.used,memory.total,utilization.gpu','--format=csv,noheader'],text=True).splitlines()
    write('execution_resources.json',dict(preflight_device='CPU',preflight_threads=2,gpu_preflight_snapshot=gpu,
        training_device=None,training_seconds=None,training_peak_mib=None,actual_optimizer_updates=0))
    write('decision.json',dict(status='blocked_preflight', reason='missing Step6A C1 office_0 seed401 paired artifacts',
        outcome_ABC=None, historical_c1_seeds=list(SEEDS), requested_seed=seed,
        geometric_support_reproduced=True, c2_model_input_gate=None, c2_retains_multistep_gain=None,
        c2_pose_nondegradation=None, smoke_run=False, formal_updates=0,
        advance_to_three_seeds=False, restart_office0_step6b=False, test_opened=False))
    assert inventory()==initial
    assert all(sha(ROOT/p)==h for p,h in old.SOURCES.items())
    write('protection_verification.json',dict(history_metadata_entries=len(initial), history_metadata_unchanged=True,
        hashes_verified=len(old.SOURCES), source_sha256=old.SOURCES, test_opened=False,
        office1_executed=False, optimizer_steps=0))
    print('Verified historical assets and office_0 coverage. Training blocked: no Step6A C1 seed401.',flush=True)


if __name__ == '__main__':
    main()
