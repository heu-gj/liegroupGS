"""Read-only Step6B-R2 preflight. No optimizer or evaluation of test records."""
from collections import Counter, defaultdict
import csv
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
NAME = HERE.name
SIX = HERE.parents[1]
ROOT = SIX.parent
OUT = SIX / 'outputs/MS_SE3_DeepLie' / NAME
R1 = SIX / 'outputs/MS_SE3_DeepLie/step6B_R1_preflight_diagnosis_v1'
sys.path.insert(0, str(HERE.parent / 'step6B_multiview_geometry_v1'))
import preflight as old
from core import window_pool
from augmentation import chart_transforms, orient_windows

pilot = old.pilot
SCENES = ('office_0', 'office_1')
SEEDS = (101, 202, 303)


def write_csv(name, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (OUT / name).open('x', newline='') as stream:
        writer = csv.DictWriter(stream, columns, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def write_json(name, data):
    pilot.write_json(OUT / name, data)


def inventory():
    records = {}
    for top in (ROOT / '3dof', SIX):
        for folder, dirs, files in os.walk(top):
            dirs[:] = [d for d in dirs if d not in (NAME, '__pycache__', '.git')]
            for name in files:
                if name.endswith('.pyc'):
                    continue
                path = Path(folder) / name
                st = path.lstat()
                records[path.relative_to(ROOT)] = (st.st_size, st.st_mtime_ns, st.st_mode, st.st_ino)
    return records


def historical_assets():
    files = {}
    for folder in (old.OUT, R1, old.A6):
        for name in ('source_hashes.json', 'delivery_verification.json', 'archive_manifest.json'):
            path = folder / name
            if path.is_file():
                files[path] = None
                artifact = pilot.read_json(path)
                if name == 'source_hashes.json':
                    files.update({ROOT / rel: digest for rel, digest in artifact.items()})
                if isinstance(artifact.get('local_artifacts'), dict):
                    files.update({folder / rel: digest for rel, digest in artifact['local_artifacts'].items()})
        for base in ('scripts', 'configs', 'results', 'figures'):
            files.update({p: None for p in (SIX / base / folder.name).rglob('*')
                          if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc'})
    result = {}
    for p, expected in sorted(files.items()):
        assert 'test' not in p.parts and 'final_test' not in p.name, p
        actual = pilot.sha256(p)
        assert expected is None or actual == expected, p
        result[p] = actual
    return result


def candidate_graphs(groups, path, config, protocol, historical):
    scope = 'office_1'
    ids = sorted(tid for scene, split, tid in groups if (scene, split) == (scope, 'val'))
    incumbents = {key[2] for key in historical if key[:2] == (scope, 'val')}
    graph_rows, graph_audit = [], {}
    excluded = protocol['excluded_trajectory']
    configuration = dict(config, pairs={'offsets': protocol['window_offsets']})
    center = tuple(config['K'][:2, 2])
    for tid in ids:
        if tid == excluded:
            continue
        key = scope, 'val', tid
        frames = groups[key]
        features = old.feature_cache(frames, path, configuration, old.matcher)
        cv2.setRNGSeed(0)
        rows, graphs, info, arrays = old.trajectory(
            *key, frames, features, configuration,
            pilot.read_json(old.OUT / 'protocol.json')['match_split'], old.matcher, pilot.step5a)
        if key in historical:
            for subset in ('full', 'A'):
                archived = historical[key][subset]
                assert [e['edge_id'] for e in graphs[subset]] == [e['edge_id'] for e in archived]
                assert all(np.allclose(x['T_ij_obs'], y['T_ij_obs'], rtol=0, atol=1e-10)
                           for x, y in zip(graphs[subset], archived))
        frames_quality = []
        for frame in frames:
            n = frame['frame_id']
            uv = features[n]['uv']
            quadrants = Counter(np.sum((uv >= center) * [1, 2], axis=1).tolist())
            depth = np.load(path / frame['depth'], allow_pickle=False)
            lo, hi = config['depth']['range_m']
            valid = np.isfinite(depth) & (depth >= lo) & (depth <= hi)
            frames_quality.append({'frame_id': n, 'rgb_sha256': frame['rgb_sha256'],
                'depth_sha256': frame['depth_sha256'], 'orb_keypoints': len(uv),
                'valid_depth_fraction': float(valid.mean()),
                'orb_quadrant_counts': [quadrants[j] for j in range(4)]})
        largest = max(map(len, info['A']['components']))
        chain = len(info['A']['chain_nodes'])
        eval_edges = info['A']['B_supported_accepted_edges']
        independent = info['cross_split_components'] == 0 and info['B_components'] > 0
        graph_pass = largest >= protocol['minimum_largest_component'] and chain >= protocol['minimum_prefix_chain'] and independent and eval_edges > 0
        eligible = tid not in incumbents
        graph_rows.append(dict(trajectory=tid, split='validation', frames=len(frames),
            verified_rgbd_frames=len(frames_quality), orb_keypoints_median=float(np.median([r['orb_keypoints'] for r in frames_quality])),
            depth_valid_fraction_mean=float(np.mean([r['valid_depth_fraction'] for r in frames_quality])),
            orb_quadrants_occupied_mean=float(np.mean([np.count_nonzero(r['orb_quadrant_counts']) for r in frames_quality])),
            n_pairs=len(rows), descriptor_matches_median=float(np.median([r['descriptor_matches'] for r in rows])),
            ransac_inliers_full_median=float(np.median([r['full_inliers'] for r in rows])),
            ransac_inliers_a_median=float(np.median([r['A_inliers'] for r in rows])),
            full_accepted=info['full']['edges'], full_pnp_acceptance=info['full']['edges']/len(rows),
            a_accepted=info['A']['edges'], a_pnp_acceptance=info['A']['edges']/len(rows),
            a_match_instances=sum(r['A_matches'] for r in rows),
            b_match_instances=sum(r['B_matches'] for r in rows),
            a_largest_component=largest, a_prefix_chain=chain, b_eval_on_a_edges=eval_edges,
            ab_independent=independent, graph_pass=graph_pass, eligible_replacement=eligible,
            disposition='incumbent_validation_trajectory' if not eligible else 'eligible'))
        np.savez_compressed(OUT / f'{tid}_membership.npz', **arrays)
        graph_audit[tid] = dict(graph=info, frame_quality=frames_quality, pair_quality=rows,
                               observation_edges=graphs)
    passing = [r['trajectory'] for r in graph_rows if r['eligible_replacement'] and r['graph_pass']]
    replacement = dict(registered_validation_pool=ids, original_step6b_trajectories=sorted(incumbents),
        excluded_trajectory=excluded, candidates_after_exclusion=[r['trajectory'] for r in graph_rows],
        eligible_passing_trajectories=passing, selected=passing[0] if passing else None,
        policy=protocol['replacement_selection'],
        no_train_reassignment=True, test_opened=False, gt_used_for_screening=False)
    return graph_rows, graph_audit, replacement


def check_augmentation(training, model, settings):
    poses = training['T']
    transforms = chart_transforms(model.normalizer.center)
    assert len(transforms) == len(torch.unique(transforms, dim=0)) == 24
    checks = {}
    def error(name, left, right):
        residual = float((left-right).abs().max())
        checks[name] = max(checks.get(name, 0.), residual)
    R = transforms[:, :3, :3]
    error('orthogonality', R.transpose(-2, -1) @ R, torch.eye(3, dtype=R.dtype))
    error('determinant', torch.linalg.det(R), 1.)
    error('chart_pivot_translation', model.normalizer.left(transforms)[:, :3, 3], 0.)
    lengths = (1, 2, 3, 5, 8, 10)
    windows_checked = 0
    for k in lengths:
        if k < 8:
            ix = window_pool(training, 'train')[k][0]
        else:
            ix = np.asarray([i for tid in sorted(set(training['trajectory']))
                    for ids in [np.flatnonzero(training['trajectory'] == tid)]
                    for i in np.lib.stride_tricks.sliding_window_view(
                        ids[np.argsort(training['id'][ids])], k + 1)])
        # At least one start per trajectory is checked at each horizon.
        take = np.arange(0, len(ix), 15-k)
        window = poses[ix[take]]
        W = window.repeat(len(transforms), 1, 1, 1)
        ids = torch.arange(len(transforms)).repeat_interleave(len(window))
        H = transforms[ids]
        aug = orient_windows(W, transforms, ids)
        u, v = W[:, :-1], W[:, 1:]
        x, y = aug[:, :-1], aug[:, 1:]
        Z = old.inverse(u) @ v
        g = v @ old.inverse(u)
        gp = y @ old.inverse(x)
        error('right_label', old.inverse(x) @ y, Z)
        error('left_label', gp, H[:, None] @ g @ old.inverse(H[:, None]))
        error('left_action_conjugacy', model.motion_matrix(gp),
              model.motion_matrix(H)[:, None] @ model.motion_matrix(g) @ model.motion_matrix(old.inverse(H))[:, None])
        product = torch.eye(16, dtype=W.dtype).expand(len(W), 16, 16)
        for op in model.motion_matrix(gp).unbind(dim=1):
            product = op @ product
        endpoint = aug[:, -1] @ old.inverse(aug[:, 0])
        error('latent_multistep', product, model.motion_matrix(endpoint))
        error('latent_forward_matches_matrix', model.action(endpoint, model.encode(aug[:, 0])),
              (product @ model.encode(aug[:, 0]).unsqueeze(-1)).squeeze(-1))
        exact = model.exact_physical_reference(aug[:, 0])
        error('physical_embedding', model.action(endpoint, exact), model.exact_physical_reference(aug[:, -1]))
        error('right_update', H[:, None] @ (u @ old.se3_exp(old.se3_log(Z))), x @ Z)
        windows_checked += len(W)
    # Frozen C1 sensitivity is diagnostic only. A trained C2 Jacobian has not been obtained.
    samples = poses[::15].repeat(len(transforms), 1, 1)
    samples = transforms.repeat_interleave(len(poses[::15]), dim=0) @ samples
    sr = torch.tensor([.05] * 3 + [np.deg2rad(5)] * 3, dtype=poses.dtype)
    zero = torch.zeros(6, dtype=poses.dtype)
    def encode_perturbed(delta):
        return model.encode(samples @ old.se3_exp(delta * sr))
    jac = torch.autograd.functional.jacobian(encode_perturbed, zero, vectorize=True, strategy='forward-mode')
    # Cross-check all local columns with central differences, on the same normalized coordinates.
    eps = 1e-5
    eye = torch.eye(6, dtype=poses.dtype)
    fd = torch.stack([(encode_perturbed(eps*b) - encode_perturbed(-eps*b))/(2*eps) for b in eye], dim=-1)
    sigma = torch.linalg.svdvals(jac)
    rank = (sigma > 1e-7*sigma[:, :1]).sum(-1)
    tol = settings['evaluation']['smoke']
    assert all(value <= tol['math_max_abs'] for value in checks.values()), checks
    fd_error = float((fd-jac).abs().max())
    assert fd_error <= tol['jacobian_fd_abs'] and int(rank.min()) == 6
    return dict(rigid_transforms=transforms.tolist(), windows_checked=windows_checked, train_window_lengths=list(lengths),
        maximum_absolute_errors=checks, jacobian_model='frozen C1 on augmented train poses',
        jacobian_sample_count=len(samples), jacobian_min_rank=int(rank.min()),
        jacobian_fd_max=fd_error, jacobian_max_condition=float((sigma[:, 0]/sigma[:, -1]).max()))


def endpoint_support(idx, groups, archived, models, protocol):
    historical = pilot.read_json(old.OUT / 'input_distribution_audit.json')
    anchor = torch.tensor(historical['chart_A'], dtype=torch.float64)
    ref, angle = old.read_reference()
    rotation_scale = np.deg2rad(angle)
    per_case, per_endpoint = [], []
    for scene in SCENES:
        data = ref[scene]
        assert np.array_equal(data['real'].numpy(), idx[scene, 'train']['T'].numpy())
        empty = dict(data, synthetic=data['synthetic'][:0], synthetic_groups=data['synthetic_groups'][:0])
        records = defaultdict(list)
        for (s, split, tid), graph in archived.items():
            if s != scene:
                continue
            chain = pilot.step5a.chain(groups[s, split, tid], graph['A'])
            for e in graph['A']:
                i, j = e['frame_i'], e['frame_j']
                if i in chain and j in chain:
                    source = anchor @ torch.from_numpy(chain[i])
                    target = anchor @ torch.from_numpy(chain[j])
                    observed = source @ torch.tensor(e['T_ij_obs'], dtype=torch.float64)
                    records[split].append((tid, e['edge_id'], torch.stack((source, target, observed))))
        for seed in SEEDS:
            norm = models[scene, seed, 'C1'].normalizer
            domain = old.TrainDomain(empty, norm, rotation_scale)
            radius = domain.support_threshold
            original = historical['entries'][f'{scene}/{seed}/C1']
            assert abs(radius-original['calibration']['joint_nn_threshold']) < 1e-12
            H = chart_transforms(norm.center)
            rotated = (H[:, None] @ data['real']).flatten(0, 1)
            _, _, augmented = old.pose_features(rotated, norm, rotation_scale)
            train_tags = data['real_groups']
            aug_tags = np.tile(train_tags, len(H))
            augmented_loto = np.concatenate([
                cdist(domain.real[train_tags == t], augmented[aug_tags != t]).min(axis=1)
                for t in sorted(set(train_tags))])
            # The unchanged train-only calibration rule gives an alternate reference radius.
            alt_radius = float(np.quantile(augmented_loto, .95))
            for split, samples in records.items():
                tags = np.array([tid for tid, _, _ in samples])
                T = torch.stack([v for _, _, v in samples])
                for index, endpoint in enumerate(('source', 'initial_target', 'observed_target')):
                    _, _, queries = old.pose_features(T[:, index], norm, rotation_scale)
                    c1, aug = np.empty(len(queries)), np.empty(len(queries))
                    for tid in sorted(set(tags)):
                        select = tags == tid
                        exclude = tid if split == 'train' else None
                        c1[select] = domain.nearest(queries[select], exclude)[0]
                        pool = augmented if exclude is None else augmented[aug_tags != exclude]
                        aug[select] = cdist(queries[select], pool).min(axis=1)
                    assert np.all(aug <= c1 + 1e-12)
                    for n, (tid, eid, _) in enumerate(samples):
                        per_endpoint.append(dict(scene=scene, seed=seed, split=split, trajectory=tid,
                            edge_id=eid, endpoint=endpoint, c1_distance=c1[n], augmentation_distance=aug[n],
                            historical_radius=radius, augmented_loto_radius=alt_radius))
                    for tid in ('pooled', *sorted(set(tags))):
                        use = np.ones(len(tags), dtype=bool) if tid == 'pooled' else tags == tid
                        count = int(use.sum())
                        old_ok = int((c1[use] <= radius).sum())
                        fixed = int((aug[use] <= radius).sum())
                        recal = int((aug[use] <= alt_radius).sum())
                        historic = original['rows'].get(f'A/{split}/{tid}/{endpoint}')
                        if historic:
                            assert historic['count'] == count and abs(historic['support'] - old_ok/count) < 1e-14
                        per_case.append(dict(scene=scene, seed=seed, split=split, trajectory=tid,
                            endpoint=endpoint, n=count, c1_supported=old_ok, c1_rate=old_ok/count,
                            augmented_reference_supported_fixed_radius=fixed,
                            augmented_reference_rate_fixed_radius=fixed/count,
                            augmented_reference_supported_recalibrated_radius=recal,
                            augmented_reference_rate_recalibrated_radius=recal/count,
                            historical_radius=radius, augmented_loto_radius=alt_radius, support_floor=protocol['minimum_support'],
                            c1_mmd_to_historical_reference=domain.mmd(queries[use], tid if split=='train' and tid!='pooled' else None),
                            historical_mmd_threshold=domain.mmd_threshold,
                            c2_model_status='not_trained_independent_validation_replacement_unavailable'))
            missing = set(idx[scene, 'val']['trajectory']) - {x[0] for x in records['val']}
            for tid in sorted(missing):
                per_case.append(dict(scene=scene, seed=seed, split='val', trajectory=tid,
                    endpoint='observed_target', n=0, c2_model_status='unobservable_chain'))
    check = next(r for r in per_case if r['scene']=='office_0' and r['seed']==101 and
                 r['split']=='train' and r['trajectory']=='pooled' and r['endpoint']=='observed_target')
    assert (check['c1_supported'],check['n']) == (419,468)
    return per_case, per_endpoint


def frozen_comparison():
    def read(filename):
        with (old.A6 / filename).open(newline='') as handle:
            return list(csv.DictReader(handle))
    frozen = 'historical_step6a_test_sealed'
    c2_status = 'not_run_independent_validation_replacement_unavailable'
    lengths = [dict(scene=r['scene'],seed=r['seed'],k=r['k'], val_windows=r['n'],
                    c1_normalized_equivariance_rmse=r['normalized_rmse'],
                    c1_status=frozen, c2_normalized_equivariance_rmse='', c2_status=c2_status)
               for r in read('sequence_length_metrics.csv') if r['method']=='C1' and r['k'] in ('3','5','8','10')]
    geometry = {(r['scene'],r['seed']):r for r in read('latent_geometry_metrics.csv') if r['method']=='C1'}
    scores = []
    for r in read('per_scene_seed_metrics.csv'):
        if r['method'] != 'C1':
            continue
        s = geometry[r['scene'], r['seed']]
        scores.append(dict(scene=r['scene'], seed=r['seed'], c1_val_translation_rmse_m=r['translation_rmse_m'],
                           c1_val_rotation_rmse_deg=r['rotation_rmse_deg'],
                           c1_train_translation_rmse_m=r['train_translation_rmse_m'],
                           c1_train_rotation_rmse_deg=r['train_rotation_rmse_deg'],
                           c1_val_jacobian_min_rank=s['jacobian_min_rank'],
                           c1_val_jacobian_condition_max=s['jacobian_condition_max'], c1_status=frozen,
                           c2_val_translation_rmse_m='', c2_val_rotation_rmse_deg='',
                           c2_val_jacobian_min_rank='', c2_status=c2_status))
    return lengths, scores


def main():
    start = time.perf_counter()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    protocol = pilot.read_json(OUT/'protocol.json')
    assert pilot.sha256(OUT/'protocol.json') == (OUT/'protocol.sha256').read_text().strip()
    assert old.git('rev-parse', 'HEAD') == protocol['historical_commit']
    initial = inventory()
    historic = historical_assets()
    for rel in ('source_hashes.json', 'decision.json'):
        old.track(R1/rel)
    old.track(pilot.PRE/'frozen_data.pt', pilot.read_json(pilot.PRE/'protocol_freeze.json')['data_sha256'])
    _, idx, meta = old.load_data()
    groups = defaultdict(list)
    configurations, roots = {}, {}
    settings = old.verified_json(old.A6/'protocol.json')
    config = old.verified_json(pilot.STEP5A/'protocol_lock.json')
    for scene in SCENES:
        root = SIX / Path(meta['sources'][scene]['path']).parent
        frames, header = old.allowed_index(scene, root, idx)
        for f in frames:
            groups[scene, f['split'], f['trajectory_id']].append(f)
        configurations[scene] = dict(config, K=np.array(header['K']), height=header['height'], width=header['width'])
        roots[scene] = root
    for frames in groups.values():
        frames.sort(key=lambda frame: frame['trajectory_frame'])
    archived = {(g['scene'],g['split'],g['trajectory']):g for g in old.verified_json(old.OUT/'pnp_edges_train_val.json')}
    rows, graph, replacement = candidate_graphs(groups, roots['office_1'], configurations['office_1'], protocol, archived)
    write_csv('candidate_trajectory_screening.csv', rows)
    write_json('replacement_trajectory_manifest.json', replacement)
    write_json('replacement_graph_audit.json', graph)
    print('Registered trajectories and replacement:', replacement, flush=True)
    models = old.model_assets(idx)
    # Record six frozen checkpoint identities before all numerical probes.
    model_ledger = {key: value for key, value in old.MODEL_CHECKS.items() if key.endswith('/C1')}
    write_json('checkpoint_manifest.json', model_ledger)
    augmentation = {f'{scene}/{seed}': check_augmentation(idx[scene,'train'],models[scene,seed,'C1'],settings)
                    for scene in SCENES for seed in SEEDS}
    write_json('c2_augmentation_audit.json', dict(geometry_checks=augmentation, retained_seeds=list(SEEDS),
        step6a_formal_budget_per_scene_seed=5000, c2_formal_training_steps=0, c2_trained=False,
        device='CPU', threads=2, wall_time_seconds=time.perf_counter()-start,
        data_lineage='Train-only scene poses, six frozen C1 checkpoints, no RGB synthesis',
        status='augmentation_math_verified_model_not_trained'))
    supports, endpoints = endpoint_support(idx, groups, archived, models, protocol)
    write_csv('c1_c2_support_comparison.csv', supports)
    write_csv('endpoint_support_raw.csv', endpoints)
    lengths, poses = frozen_comparison()
    write_csv('c1_c2_equivariance_comparison.csv', lengths)
    write_csv('c1_c2_pose_recovery.csv', poses)
    for rel, digest in old.SOURCES.items():
        historic[ROOT/rel] = digest
    same = all(pilot.sha256(path)==digest for path,digest in historic.items())
    after = inventory()
    assert same and initial == after
    write_json('protected_files_verification.json', dict(sha256_verified=len(historic), metadata_verified=len(initial),
        history_unchanged=True, test_records_decoded=False, test_rgbd_opened=False, checkpoint_writes=0))
    write_json('source_hashes.json', {str(p.relative_to(ROOT)):h for p,h in historic.items()})
    write_json('decision.json', dict(replacement_found=replacement['selected'] is not None,
        ab_independence_verified_for_screened_incumbents=all(r['ab_independent'] for r in rows),
        c1_input_gate=False, c1_blocking_cohort='office_0/train/pooled/observed_target 419/468',
        c2_group_action_math_pass=True, c2_input_gate=None, c2_model_trained=False,
        c2_preserves_step6a_multistep_gain=None, restart_step6b=False,
        blocked_by='No independently registered replacement validation trajectory',
        test_access=False, g0_g5_runs=0, gaussian_runs=0))
    print('Numeric checks and support audit complete', flush=True)


if __name__ == '__main__':
    main()
