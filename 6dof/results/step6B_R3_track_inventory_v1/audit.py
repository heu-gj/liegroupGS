"""Inventory the original office_1 capture without opening sealed data."""
import csv
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np

OUT = Path(__file__).resolve().parent
SIX = OUT.parents[1]
ROOT = SIX.parent
RESULTS = SIX / 'results'
BASE = SIX / 'outputs/replica_6dof_baseline_v1b'
PRE = SIX / 'outputs/se3_deeplie_pretrain_v1'
MS = SIX / 'outputs/MS_SE3_DeepLie'
A6 = MS / 'step6A_relative_sequence_v1'
B6 = MS / 'step6B_multiview_geometry_v1'
R1 = RESULTS / 'step6B_R1_preflight_diagnosis_v1'
R2 = RESULTS / 'step6B_R2_remediation_v1'
SEEDS = (101, 202, 303)
METHODS = ('B', 'C0', 'C1')


def read(path):
    return json.loads(path.read_text())


def digest(path):
    h = sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def save(name, data):
    with (OUT / name).open('x') as handle:
        json.dump(data, handle, indent=2)
        handle.write('\n')


def write_csv(name, rows, columns=None):
    with (OUT / name).open('x', newline='') as handle:
        writer = csv.DictWriter(handle, columns or list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def status(path):
    stat = path.lstat()
    return [stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_mode, stat.st_ino]


def history_state(scene):
    states = {}
    for top in (ROOT/'3dof', SIX, scene):
        for folder, dirs, files in os.walk(top):
            dirs[:] = [name for name in dirs if name not in (OUT.name, '__pycache__', '.git')]
            for name in files:
                if not name.endswith('.pyc'):
                    path = Path(folder)/name
                    states[path] = status(path)
    return states


def original_capture(config, log):
    n = config['frames_per_trajectory']
    items = re.findall(r'^CAPTURED (\d+) (train|val|test) (\d+)$', log, flags=re.M)
    assert len(items) == config['trajectory_count']
    assert [int(i) for i, _, _ in items] == list(range(len(items)))
    assert [int(end) for _, _, end in items] == list(range(n, n*(len(items)+1), n))
    assert [sum(split == s for _, split, _ in items) for s in ('train','val','test')] == config['split_trajectory_counts']
    return {f'traj_{int(i):03d}': (split, list(range(int(end)-n, int(end)))) for i, split, end in items}


def source_inventory(config, scene):
    # Discover other office_1 roots and manifests by pathname only.
    parents = (Path(config['replica_root']).parent, ROOT)
    command = ['rg', '--files', '--hidden', '--no-ignore', '-g', '!**/.git/**',
               '-g', '!**/__pycache__/**', '-g', 'transforms*.json',
               '-g', '*office_1*', '-g', '*office1*']
    discovered = []
    for parent in parents:
        listing = subprocess.check_output([*command, str(parent)], text=True).splitlines()
        discovered.extend(sorted(str(p) for p in map(Path, listing)
                                 if p.name.startswith('transforms') or 'office_1' in p.name or 'office1' in p.name))
    sibling_dirs = {str(root): sorted(d.name for d in root.iterdir() if d.is_dir())
                    for root in (parents[0]/'habitat_replica', parents[0]/'replica_colmap')}
    return dict(search_roots=[str(p) for p in parents], discovered_path_count=len(discovered),
                path_inventory=sorted(set(discovered)), scene_asset_root=str(scene),
                raw_scene_files=sorted(str(p.relative_to(scene)) for p in scene.rglob('*') if p.is_file()),
                sibling_capture_layout=sibling_dirs,
                original_archive_description=str(parents[0]/'Replica-Dataset/README.md'),
                archive_parts_inspected_by_name_only=sorted(p.name for p in (parents[0]/'Replica-Dataset').glob('replica_v1_0.tar.gz.part*')))


def scheduled_exposure(train_routes):
    train = {k: ids for k, ids in train_routes.items()}
    # core.window_pool builds contiguous windows in trajectory ID then frame order.
    tags = {k: np.asarray([tid for tid, ids in sorted(train.items()) for _ in range(len(ids)-k)])
            for k in (1,2,3,5)}
    manifest = read(A6/'training_summary.json')
    historical = read(A6/'sampling_audit.json')
    proofs, totals = {}, Counter()
    for seed in SEEDS:
        root = A6/'formal/office_1'/f'seed{seed}'
        path = root/'sample_schedule.npz'
        actual = digest(path)
        models = {}
        for method in METHODS:
            row = manifest['runs'][f'office_1/{seed}/{method}']
            assert row['schedule_sha256'] == actual
            models[method] = row['checkpoint_hashes']['5000']
        counts = {}
        with np.load(path, allow_pickle=False) as archive:
            for k in tags:
                key = 'adjacent_ids' if k == 1 else f'long_k{k}_ids'
                indices = archive[key]
                assert indices.shape == (5000, 96 if k == 1 else 16)
                assert indices.min() >= 0 and indices.max() < len(tags[k])
                observed = Counter(tags[k][indices.ravel()].tolist())
                assert observed == historical[f'office_1/{seed}']['events'][key]['tracks']
                assert observed.keys() == train.keys()
                counts[key] = dict(sorted(observed.items()))
                if k == 1:
                    totals.update(observed)
        proofs[str(seed)] = dict(schedule=str(path.relative_to(ROOT)), sha256=actual, windows_per_trajectory=counts,
                                final_checkpoint_sha256=models)
    return proofs, totals


def main():
    config_path = BASE/'configs/office1.json'
    config = read(config_path)
    scene = Path(config['replica_root']) / config['scene']
    dataset = SIX / config['dataset_dir']
    initial_state = history_state(scene)
    capture = original_capture(config, (BASE/'office1_capture.log').read_text())
    sealed_ids = {i for split, ids in capture.values() if split == 'test' for i in ids}
    def rgbd(frame):
        return dataset/f'rgb/{frame:06}.png', dataset/f'depth/{frame:06}.npy'
    sealed = {p for i in sealed_ids for p in rgbd(i)}
    sealed.add(dataset/'transforms.json')
    sealed_before = {str(path.relative_to(ROOT)):status(path) for path in sorted(sealed)}
    assert not any(p.is_symlink() for p in sealed)
    historic = {ROOT/p: h for p,h in read(R2/'source_hashes.json').items()}
    assert historic.keys().isdisjoint(sealed)
    assert all('final_test' not in p.name and 'test' not in p.parts for p in historic)
    paths = {config_path, BASE/'office1_capture.log', BASE/'configs/office1_yup.stage_config.json',
             BASE/'configs/replica_yup.scene_dataset_config.json', SIX/'scripts/generate_replica_6dof.py',
             PRE/'data_sampling_manifest.json', A6/'training_summary.json', A6/'sampling_audit.json',
             R2/'source_hashes.json', R2/'decision.json', R2/'replacement_trajectory_manifest.json',
             R2/'c1_c2_support_comparison.csv', R2/'replacement_graph_audit.json',
             R1/'office1_candidate_graph.json', B6/'protocol.json',
             B6/'match_split_manifest.json', B6/'pnp_edges_train_val.json',
             scene.parent.parent/'Replica-Dataset/README.md'}
    paths.update(A6/'formal/office_1'/f'seed{s}'/'sample_schedule.npz' for s in SEEDS)
    paths.update(p for p in scene.rglob('*') if p.is_file())
    assert paths.isdisjoint(sealed)
    for p in sorted(historic.keys() | paths):
        actual = digest(p)
        assert p not in historic or historic[p] == actual, p
        historic[p] = actual
    discovery = source_inventory(config, scene)
    split_index = read(PRE/'data_sampling_manifest.json')['split_lists']['office_1']
    assert set(split_index) == {'train','val'}
    for split in ('train','val'):
        ids = {tid: frames for tid, (s,frames) in capture.items() if s==split}
        assert set(split_index[split]['trajectory_ids']) == ids.keys()
        assert set(split_index[split]['frame_ids']) == {f for frames in ids.values() for f in frames}
    archived = read(B6/'pnp_edges_train_val.json')
    old_validation = {g['trajectory'] for g in archived if g['scene']=='office_1' and g['split']=='val'}
    assert old_validation == set(split_index['val']['trajectory_ids'])
    assert old_validation == set(read(R2/'replacement_trajectory_manifest.json')['original_step6b_trajectories'])
    train = {tid:ids for tid,(split,ids) in capture.items() if split == 'train'}
    schedules, counts = scheduled_exposure(train)
    allowed_disks = {p for _,frames in capture.values() for i in frames for p in rgbd(i)}
    disk_files = {p for folder in ('rgb','depth') for p in (dataset/folder).iterdir()}
    assert disk_files == allowed_disks
    rows = []
    for trajectory,(split,frames) in sorted(capture.items()):
        is_train = trajectory in train
        classified = {'train':'step6a_trained','val':'step6b_validation','test':'sealed_test'}[split]
        for i in frames:
            for p in rgbd(i):
                assert status(p)[0] > 0
                if split != 'test':
                    assert p in historic
        rows.append(dict(trajectory_id=trajectory, frames=len(frames), split=split, classification=classified,
            rgb_files=len(frames), depth_files=len(frames),
            rgb_integrity='stat_only_sealed' if split=='test' else 'sha256_matches_capture',
            depth_integrity='stat_only_sealed' if split=='test' else 'sha256_matches_capture',
            step6a_B_trained=is_train, step6a_C0_trained=is_train, step6a_C1_trained=is_train,
            normalization_member=is_train, known_train_reference_member=is_train,
            existing_validation=trajectory in old_validation, sealed_test=split=='test',
            adjacent_exposures_across_seeds_per_method=counts.get(trajectory,0),
            independent_validation=False, exclusion_reason=classified))
    assert len(rows) == 20
    write_csv('trajectory_inventory.csv', rows)
    write_csv('candidate_screening.csv', [], ['trajectory_id','frames','orb_keypoints','mutual_matches',
        'ransac_inliers','ab_component_overlap','a_largest_component','a_prefix_chain',
        'b_evaluation_edges','graph_pass','status'])
    save('independence_audit.json', dict(source_inventory=discovery, scene='office_1',
        capture_config=str(config_path.relative_to(ROOT)), ledger=str((BASE/'office1_capture.log').relative_to(ROOT)),
        frame_accounting=dict(original=300, train=210, val=45, sealed_test=45, unexpected_files=0),
        step6a_actual_schedules=schedules, normalizer='Step6A core.normalizer uses all 210 office_1 train positions; 2B uses train-only pooled poses',
        train_reference='2B real/synthetic training anchor provenance and Step6B C1 real-train reference; excluded full original train trajectories',
        split_metadata_only_for_test=True, rgbd_payloads_opened_for_test=0, pose_records_decoded_for_test=0,
        train_val_rgbd_sha256_verified=510))
    legacy = read(B6/'match_split_manifest.json')
    previous = {}
    for item in legacy['tracks']:
        if item['scene']=='office_1' and item['split']=='val':
            previous[item['trajectory']] = dict(largest_A=max(map(len,item['A']['components'])),
                prefix_A=len(item['A']['chain_nodes']), independent_B_edges=item['A']['B_supported_accepted_edges'],
                shared_components=item['cross_split_components'], provenance='historical_Step6B_only')
    assert set(previous) == old_validation
    gate = dict(frames=15, largest_A_min=14, prefix_A_min=14, shared_components_max=0, independent_B_edges_min=1)
    save('coverage_summary.json', dict(original_gate=gate, historical_validation=previous, candidate_observations=[],
         candidate_test_status='no_eligible_candidate', new_orb_runs=0, new_pnp_runs=0, gt_used_in_candidate_selection=False))
    save('replacement_trajectory_manifest.json', dict(status='NO_INDEPENDENT_REPLACEMENT_AVAILABLE',
         registered=False, selected=None, ordering='lowest eligible passing trajectory ID',
         existing_validation_retained=sorted(old_validation), original_split_modified=False,
         note='This receipt does not register a new validation track.'))
    save('decision.json', dict(status='NO_INDEPENDENT_REPLACEMENT_AVAILABLE', capture_trajectories=20,
         train_trajectories=len(train), validation_trajectories=len(old_validation),
         sealed_trajectories=sum(split=='test' for split,_ in capture.values()), independent_candidates=0,
         candidate_gate_passes=0, c2_formal_training_eligible=False, g0_g5_started=False, gaussian_started=False,
         c1_support=dict(numerator=419, denominator=468, minimum=.9), c2_augmented_support_at_historical_radius=448/468,
         c2_augmented_support_at_recalibrated_radius=399/468, c2_multistep_metrics=None))
    for p,h in sorted(historic.items()):
        assert digest(p)==h,p
    assert initial_state==history_state(scene)
    assert all(status(ROOT/path)==state for path,state in sealed_before.items())
    save('historical_sha256.json', {str(p):h for p,h in sorted(historic.items())})
    save('protection_verification.json', dict(verified_sha256=len(historic), predecessor_sha256=len(read(R2/'source_hashes.json')),
        verified_historical_file_stat=len(initial_state), sealed_file_stat_verified=len(sealed_before),
        sealed_metadata=sealed_before, seal_policy='lstat only on sealed payloads and mixed transforms; no hashes read from these files',
        train_rgbd_and_models_unchanged=True, test_rgb_depth_gt_content_opened=False, history_files_modified=0))
    print('NO_INDEPENDENT_REPLACEMENT_AVAILABLE')


if __name__ == '__main__':
    main()
