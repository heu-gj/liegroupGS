"""Step5B-2 read-only preflight. The historical solver is executed only on a synthetic graph."""
import csv
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'step5b_deep_lie_pose_graph_v1'))
import pilot
from src.cameras.se3 import inverse, rotation_geodesic, se3_exp, se3_log

NAME = 'step5b2_observation_aware_uncertainty_pilot_v1'
SIX = pilot.SIX
ROOT = SIX.parent
OUT = SIX / 'outputs' / NAME
STEP5B = SIX / 'results/step5b_deep_lie_pose_graph_v1'
GEOMETRY = SIX / 'results/step5b1a_latent_geometry_audit_v1'
BASE = '7fdc94fae3499aa34a29fa0ca9c5d70d1312c7da'
QUALITY = ('keypoints_i', 'keypoints_j', 'descriptor_matches', 'valid_depth_matches',
           'pnp_inliers', 'inlier_ratio', 'reprojection_rmse_px',
           'inlier_hull_fraction_i', 'inlier_hull_fraction_j')
FIELDS = ('translation_ATE_RMSE_m', 'rotation_ATE_RMSE_deg',
          'RPE_translation_RMSE_m', 'RPE_rotation_RMSE_deg')
METHODS = ('M1', 'M2', 'M3')


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


def write_json(name, data):
    pilot.write_json(OUT / name, data)


def write_csv(name, rows, columns=None):
    columns = columns or list(dict.fromkeys(key for row in rows for key in row))
    with (OUT / name).open('x', newline='') as stream:
        writer = csv.DictWriter(stream, columns, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def metadata():
    result = {}
    for top in (ROOT / '3dof', SIX):
        for directory, dirs, files in os.walk(top):
            dirs[:] = [d for d in dirs if d not in (NAME, '.git', '__pycache__')]
            for file in files:
                if file.endswith('.pyc'):
                    continue
                path = Path(directory) / file
                st = path.lstat()
                result[str(path.relative_to(ROOT))] = [st.st_size, st.st_mtime_ns, st.st_mode, st.st_ino]
    return result


def protect():
    inherited = pilot.read_json(GEOMETRY / 'historical_asset_sha256.json')['sha256']
    # The historical list includes a test probe binary. Leave it to the stat-only audit.
    paths = {ROOT / k for k in inherited if 'final_test_geometric_probes' not in k}
    for directory in (GEOMETRY, SIX / 'outputs' / GEOMETRY.name, SIX / 'figures' / GEOMETRY.name):
        paths.update(p for p in directory.rglob('*') if p.is_file())
    paths.update([
        SIX / 'scripts/rgbd_se3_pose_graph_pilot_v1/common.py',
        SIX / 'configs/se3_deeplie_pretrain_v1/protocol.json',
        SIX / 'src/se3_deeplie_pretrain_v1/data.py',
        SIX / 'outputs/se3_deeplie_pretrain_v1/motion_distribution.json',
        Path(pilot.__file__), Path(__file__),
    ])
    return {str(p.relative_to(ROOT)): pilot.sha256(p) for p in sorted(paths)}


def summarize(values):
    x = np.asarray(values, dtype=float)
    assert np.isfinite(x).all()
    q = np.quantile(x, [0, .5, .9, 1.])
    return dict(min=float(q[0]), median=float(q[1]), p90=float(q[2]), max=float(q[3]),
                rms=float(np.sqrt(np.mean(x * x))))


def label_audit(groups, edges):
    gt = pilot.allowed_gt(groups, 'train')
    train = [e for e in edges if e['split'] == 'train']
    assert len(train) == 508 and len(gt) == 210
    lookup = {f['frame_id']: key[1] for key, frames in groups.items() if key[0] == 'train' for f in frames}
    assert all(lookup[e['frame_i']] == lookup[e['frame_j']] == e['trajectory_id'] for e in train)
    Ti = torch.from_numpy(np.stack([gt[e['frame_i']] for e in train]))
    Tj = torch.from_numpy(np.stack([gt[e['frame_j']] for e in train]))
    Z = pilot.tensors(train)
    Zgt = inverse(Ti) @ Tj
    error = se3_log(inverse(Zgt) @ Z) / pilot.SCALE
    exact = float(se3_log(inverse(Zgt) @ Zgt).abs().max())
    assert exact < 1e-10 and torch.isfinite(error).all()
    quality = np.asarray([[e[k] for k in QUALITY] for e in train])
    assert np.isfinite(quality).all() and (quality >= 0).all()
    energy = error.square().sum(dim=1)
    stats = {
        'relative_error': 'Log(inverse(Zgt) @ Zobs) / D, Zgt=inverse(Ti) @ Tj, [rho,phi]',
        'D': pilot.SCALE.tolist(), 'train_labels': len(energy),
        'train_trajectory_counts': dict(sorted(Counter(e['trajectory_id'] for e in train).items())),
        'energy_summary': summarize(energy.numpy()), 'sigma2_target_energy_over_6': summarize(energy.numpy()/6),
        'exact_observation_sanity_max_abs_log': exact,
        'quality_train': {k: summarize(quality[:, i]) for i, k in enumerate(QUALITY)},
        'validation_GT_loaded': False, 'used_in_inference': False,
    }
    return Z, stats


def model_audit(Z):
    ref = pilot.read_json(GEOMETRY / 'protocol_lock.json')['teacher_assets']
    entries = pilot.read_json(STEP5B / 'training_config.json')['teacher_entries']
    pose_ckpt = pilot.read_json(STEP5B / 'checkpoint_manifest.json')
    anchors = {}
    state = {}
    models = {}
    latent = {}
    for seed in pilot.SEEDS:
        for method, kind in [('P1', 'C'), ('P2', 'B')]:
            key = f'{seed}_{method}'
            entry = entries[f'{seed}/{kind}']
            assert entry['best_sha256'] == ref[key]['sha256'] == pose_ckpt[key]['teacher_sha']
            assert entry['best_path'] == ref[key]['path']
            model, ck = pilot.teacher(entry)
            assert len(list(model.encoder)) == 5 and model.latent_dim == 16
            assert not any(p.requires_grad for p in model.parameters())
            assert (ck['data_sha256'], ck['initialization_digest'], ck['schedule_sha256']) == (
                ref[key]['train_data'], ref[key]['initializer'], ref[key]['schedule'])
            center = model.normalizer.center
            scale = model.normalizer.scale
            assert center.tolist() == ref[key]['normalizer_center'] and float(scale) == ref[key]['normalizer_scale']
            # This is the existing Step5B pose chart, not a new input picked for training.
            chart = pilot.Latent(model, Z)
            anchors[key] = chart.anchor
            state[key] = {
                'checkpoint': entry['best_path'], 'sha256': entry['best_sha256'],
                'kind': kind, 'step': ck['step'], 'normalizer_center_m': center.tolist(),
                'normalizer_isotropic_scale_m': float(scale), 'latent_dim': model.latent_dim,
                'parameter_counts': model.parameter_counts(), 'training_scene_config': ck['config']['scene_datasets'],
                'initialization_digest': ck['initialization_digest'], 'schedule_sha256': ck['schedule_sha256'],
            }
            models[key] = model
            z = model(chart.anchor @ Z)
            frozen = model(chart.anchor)
            actual_rel = inverse(chart.anchor) @ (chart.anchor @ Z)
            assert torch.isfinite(z).all() and float((actual_rel-Z).abs().max()) < 1e-12
            latent[key] = {
                'count': len(z), 'normalized_chart_response_from_anchor': summarize(
                    torch.linalg.vector_norm(z-frozen, dim=1).numpy()),
                'historical_step5b_train_axis_response_scale': chart.scale,
            }
    assert all(torch.equal(a, anchors['101_P1']) for a in anchors.values())
    for seed in pilot.SEEDS:
        a,b=(state[f'{seed}_{k}'] for k in ('P1','P2'))
        for key in ('parameter_counts','initialization_digest','schedule_sha256','training_scene_config'):
            assert a[key]==b[key]
    m = models['101_P1']
    anchor = anchors['101_P1']
    nr = lambda T: m.normalizer.pose(T)[:, :3, 3].norm(dim=1).numpy()
    relative_angles = rotation_geodesic(torch.eye(3,dtype=Z.dtype),Z[:, :3, :3])*180/np.pi
    return dict(teachers=state, chart_responses=latent, train_edges=len(Z),
                input_layout='absolute T_c2w. [(t-center)/scale, row-major R flattened]',
                expected_historical_real_train_normalized_translation_centroid=[0,0,0],
                expected_historical_real_train_normalized_translation_rms=1.,
                raw_relative_translation_under_absolute_normalizer=summarize(nr(Z)),
                existing_chart_translation_under_absolute_normalizer=summarize(nr(anchor @ Z)),
                observed_local_rotation_deg=summarize(relative_angles.numpy()),
                frozen_chart_A=anchor.tolist(),
                raw_relative_allowed=False, chart_geometric_convention_verified=True,
                chart_input_distribution_matched=False,
                chart_reason='Single canonical A, near-AZ translations and orientation around a single anchor are not the broad absolute-pose training distribution. Distances measured on frozen train RGB-D only. No validated alternative mapping selected.')


def graph_audit():
    # Inconsistent triangle with all transforms synthetic. High weights should change the optimum.
    def t(x):
        return se3_exp(torch.tensor([x, 0, 0, 0, 0, 0],dtype=torch.float64)).numpy()
    chain = {0:t(0), 1:t(.09), 2:t(.18)}
    plain = [
        dict(frame_i=0, frame_j=1, T_ij_obs=t(.09), edge_weight=1.),
        dict(frame_i=1, frame_j=2, T_ij_obs=t(.09), edge_weight=1.),
        dict(frame_i=0, frame_j=2, T_ij_obs=t(.24), edge_weight=1.),
    ]
    skew = [dict(e, edge_weight=w) for e,w in zip(plain,(.01,.01,100.))]
    a = pilot.step5a.optimize_graph(chain,plain)
    b = pilot.step5a.optimize_graph(chain,skew)
    assert a[2].success and b[2].success and a[2].cost > 0
    legacy_change = float(np.max(np.abs(a[1]-b[1])))
    initial = torch.from_numpy(np.stack(list(chain.values())))
    c,ca = pilot.solve((list(chain),initial,plain),None)
    d,db = pilot.solve((list(chain),initial,skew),None)
    step5b_change = float(np.max(np.abs(c-d)))
    assert ca['success'] and db['success'] and ca['cost'] > 0
    assert legacy_change == step5b_change == 0.
    return dict(passed=False,synthetic_only=True,
        weights_a=[1.,1.,1.],weights_b=[.01,.01,100.],
        source_step5a='6dof/scripts/rgbd_se3_pose_graph_pilot_v1/evaluate.py:38',
        source_step5b='6dof/scripts/step5b_deep_lie_pose_graph_v1/pilot.py:204',
        step5a_pose_max_abs_delta=legacy_change,step5a_costs=[a[2].cost,b[2].cost],
        step5b_pose_max_abs_delta=step5b_change,step5b_costs=[ca['cost'],db['cost']],
        physical_residual='Log(inv(Z_obs) inv(Xi) Xj) / D, componentwise Huber 1',
        edge_weight_semantics='metadata only. Step5A does not consume it. Step5B production input loader requires edge_weight==1; its solver does not consume per-edge weights.',
        learned_variance_graph_conversion='unavailable in existing interface', multiply_scope='neither whole residual nor any component',
        future_option='Explicitly register edge precision 1/sigma2 and its placement relative to the robust loss. Multiplying Huber cost outside and whitening by 1/sigma inside the Huber threshold are different objectives. Unit weights must reproduce P0.')


def ledger():
    old = pilot.read_csv(pilot.STEP5A/'pose_graph_trajectory_metrics.csv')
    baseline = [r for r in old if r['split']=='val']
    assert len(baseline)==3 and all(int(r['recovered_frames'])==15 for r in baseline)
    rows = [dict(method='P0', source='Step5A frozen', status='historical_reference', seed=None,
                 trajectory=r['trajectory_id'], **{k:float(r[k]) for k in FIELDS}) for r in baseline]
    macro = {k:float(np.mean([r[k] for r in rows])) for k in FIELDS}
    blocked = 'not_run_preflight_blocked'
    pending = [dict(method=m,seed=s,status=blocked) for m in METHODS for s in pilot.SEEDS]
    write_csv('baseline_comparison.csv',[dict(method='P0',status='historical_reference',**macro)]+
              [dict(method=m,status=blocked) for m in METHODS])
    write_csv('per_trajectory_results.csv',rows+[dict(row,trajectory=t['trajectory']) for row in pending for t in rows])
    write_csv('seed_comparison.csv',pending)
    write_csv('uncertainty_calibration.csv',pending,columns=['method','seed','status','spearman','nll','mean_pred_variance','mean_target_variance'])
    return macro


def main():
    start = time.perf_counter()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    head = git('rev-parse','HEAD')
    branch = git('branch','--show-current')
    remote = git('ls-remote','origin','refs/heads/main').split()[0]
    assert head == remote == BASE and branch == 'main'
    status = git('status','--porcelain=v1')
    assert status in ('', f'?? 6dof/scripts/{NAME}/'), status
    OUT.mkdir(exist_ok=False)
    m0,sha0 = metadata(),protect()
    write_json('historical_asset_sha256.json',sha0)
    groups,_ = pilot.inputs()
    edges = pilot.read_json(pilot.OBS)['edges']
    archived = SIX/'results/rgbd_se3_pose_graph_pilot_v1/observations/rgbd_edge_manifest.json'
    assert pilot.sha256(archived) == pilot.EDGE_SHA
    counts = dict(Counter(e['split'] for e in edges))
    assert counts == {'train':508,'val':111} and sum(e['split']=='val' and e['temporal_offset']==1 for e in edges)==42
    Z, labels = label_audit(groups,edges)
    models = model_audit(Z)
    solver = graph_audit()
    write_json('train_supervision_audit.json',labels)
    write_json('encoder_input_audit.json',models)
    write_json('pose_graph_weight_interface_audit.json',solver)
    macro = ledger()
    protocol = {
        'status':'blocked_at_preflight', 'baseline_step5a_commit':pilot.BASE, 'repository_commit':head,
        'edge_manifest_sha256':pilot.EDGE_SHA, 'edge_counts':counts,
        'historical_assets_manifest_sha256':pilot.sha256(OUT/'historical_asset_sha256.json'),
        'head_comparisons':{'P0':'frozen physical', 'M1':'quality', 'M2':'quality + 2B-B', 'M3':'quality + 2B-C'},
        'planned_head':'Linear(32), SiLU, Linear(1); positive scalar variance, no encoder updates',
        'quality_fields':QUALITY,'forbidden_features':['GT','frame_id','edge_id','trajectory_id','GT error'],
        'train_target':labels['relative_error'],'D':labels['D'],'NLL':'0.5 * (energy / sigma2 + 6 * log(sigma2))',
        'training_plan_reference_only':'14 train trajectories for grouped internal selection of regularization and stopping, then refit on all 508 train edges. No split or hyperparameter selected.',
        'seeds':pilot.SEEDS,'external_validation_use':'planned final evaluation only; not run',
        'decision_thresholds':{'ate_improvement_min':.05,'other_ate_max_degradation':.02,
            'comparisons':['M3 vs P0','M3 vs M1','M3 vs M2'],'reproducibility':'across trajectories and seeds',
            'evaluated':False},
        'preflight_required':'supervision, matched checkpoint, valid and compatible feature mapping, and weighted physical graph interface',
        'failure_action':'stop before training, do not reinterpret as outcome A/B/C/D',
        'reproduce':f'CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 /data1/users/zhangqun/conda-envs/py310/bin/python 6dof/scripts/{NAME}/preflight.py',
        'execution_note':'Requires original input assets, preflight base HEAD, and a fresh output directory.',
    }
    write_json('protocol_lock.json',protocol)
    decision = {
        'status':'blocked_at_preflight','research_outcome_A_B_C_D':None,
        'passed':False,'supervision_ready':True,'checkpoint_integrity_passed':True,
        'direct_relative_encoder_valid':False,'historical_chart_coordinate_valid':True,
        'historical_chart_training_distribution_matched':False,
        'existing_pose_graph_variable_weights_supported':False,
        'stop_reasons':['frozen physical solver ignores edge_weight','historical fixed chart is a shifted encoder input distribution'],
        'heads_trained':0,'new_validation_graph_solves':0,'five_percent_two_percent_gate_evaluated':False,
    }
    write_json('decision.json',decision)
    write_json('summary.json',dict(decision=decision,train_labels=508,train_trajectories=14,val_edges=111,val_trajectories=3,
        historical_P0_only_macro=macro, blocked_groups=METHODS,no_new_validation_metrics=True,figures_generated=0))
    text = f"""# Step5B-2 前置审计

**未通过。根据附件的停止规则，本阶段结束于前置审计。**

| 审计项 | 结论 |
|---|---|
| 训练标签 | 14 条训练轨迹、508 条接受边均可生成有限的归一化六维误差 |
| 冻结模型 | 101、202、303 各一对 B/C，六个 SHA-256 与 5B、5B-1A 清单一致 |
| 相对运动输入 | 原始 Z 不符合绝对位姿编码器的输入定义。历史 A Z 在坐标上成立，仍存在输入分布偏移 |
| 可变物理边权 | Step5A 和 Step5B 的现有求解入口均不消费逐边权重 |
| 外部验证 | 仅核对冻结边计数，外部验证 GT 未解析 |
| 训练启动 | 0 个预测头，0 次参数更新 |

源基线为 Step5A 的 {pilot.BASE}。本次从本地与远端一致的 {head} 开始。冻结边哈希为 {pilot.EDGE_SHA}。列出的 9 个观测质量字段在全部训练接受边上有限。训练标签使用 D=[0.05 m × 3, 5° × 3] 和项目原始 Log，保持 [rho, phi] 顺序。等观测与真值一致时 Log 最大绝对值 {labels['exact_observation_sanity_max_abs_log']:.2e}。

## 相对运动输入

已发布的 B/C 冻结模型训练于 Replica office_0/office_1 的绝对 T_c2w 及由 train anchor 生成的合成端点。MLP 输入是以世界位置中心和单一尺度归一化的位置，以及按行展开的完整旋转矩阵。所有模型 latent 16 维，11985 参数。Z 将 j 相机坐标映射到 i，相对 Z 的原点与朝向属于 i 相机。原始 Z 直接调用 E 时，数值被当作世界位姿解释。

Step5B 使用固定 A，位姿 A Z 满足 inv(A)(A Z)=Z。该方法在数学上可生成合法的绝对矩阵，且不需要实际 GT anchor。全部 508 条训练 RGB-D 边均可得到有限的 E(A Z)。与历史真实训练姿态按构造为 1.000 的归一化位置 RMS 相比，A Z 的 RMS 为 {models['existing_chart_translation_under_absolute_normalizer']['rms']:.3f}。A Z 的旋转围绕同一个 A，局地观测角度中位数 {models['observed_local_rotation_deg']['median']:.2f}°。该集中现象表明历史 chart 输入与真实训练绝对位姿分布不同。此处未以人工更换 A、添加近似绝对位姿或新增特征来绕过输入审计。

## 物理边权接口

Step5A evaluate.optimize_graph 直接拼接各边的缩放 SE(3) Log，再应用逐分量 Huber。edge_weight 保留在清单中。Step5B pilot.inputs 要求 edge_weight 固定为 1，pilot.solve 的自定义 robust 回调只把固定 GRAPH_WEIGHT 乘到末尾的 latent 项。

在一个不一致的三节点合成闭环上，把三条边的权重从 [1,1,1] 换成 [0.01,0.01,100]，两个历史求解器的最终位姿逐元素最大变化都为 0，目标值也分别完全一致。未触及任何 Replica 边、真实验证图或历史输出。

如另立后续协议，预测方差 sigma² 的二次型对应精度 1/sigma²。把精度乘在 Huber 外侧与把残差按 1/sigma 白化后送入 Huber，会改变不同的量。当前历史接口不存在这一步，不能把写入 edge_weight 当作已生效。后续若批准修改接口，应先冻结鲁棒权的放置方式，并验证单位权重复现 Step5A，异权影响合成图。

## 交付状态

known 的 P0 只引用 Step5A 历史结果。M1/M2/M3 行以 not_run_preflight_blocked 标记。没有新增校准曲线、NLL、相关系数或定位指标，因此也没有对应的实测图。5%/2% 门槛仍保留，A/B/C/D 仅适用于执行完训练和验证的实验。建议保持 3DGS 暂停，先解决可变权接口和合法输入分布。
"""
    (OUT/'preflight_report.md').write_text(text,encoding='utf-8')
    (OUT/'diagnosis.md').write_text(f"""# Step5B-2 诊断

前置审计阻断，本轮没有新的科学判定。预测方差无法通过原有接口作用于物理 SE(3) 图。合成闭环从等权换到明显异权后，原求解结果完全一致。训练标签充分用于开展下一步小规模拟合，但拟合本身无法完成当前要求的定位对照。

已有 Deep Lie 可以通过历史固定 chart 表达相对运动的端点。它直接接受绝对相机位姿，且现有 chart 将输入集中在训练位置中心附近。坐标合法性和与预训练分布的适配性需要分别满足。采用不经映射的相对矩阵，或根据外部验证结果选择映射，都不能作为本轮公平比较的基础。

P0 的历史验证轨迹宏平均为 {macro[FIELDS[0]]:.5f} m / {macro[FIELDS[1]]:.4f}° ATE。M1/M2/M3 均未运行，当前没有最佳不确定性模型或新定位方法。没有数据支持 Deep Lie 的额外收益，5%/2% 定位门槛未经检验。先明确逐边精度在鲁棒代价中的作用，并审核可复用的输入映射，再考虑重新做预检。

[详细前置审计](preflight_report.md) · [接口证据](pose_graph_weight_interface_audit.json) · [输入分布证据](encoder_input_audit.json)
""",encoding='utf-8')
    m1,sha1 = metadata(),protect()
    changes = sorted(k for k in m0.keys() | m1.keys() if m0.get(k)!=m1.get(k))
    changed_hashes = sorted(k for k in sha0.keys() | sha1.keys() if sha0.get(k)!=sha1.get(k))
    assert not changes and not changed_hashes
    write_json('delivery_verification.json',dict(
        audit_delivery_passed=True, experiment_preflight_passed=False,
        metadata_paths_verified=len(m0),protected_sha256_count=len(sha0),metadata_changes=changes,
        historical_sha256_changes=changed_hashes,old_edge_manifest_unmodified=True,
        test_pose_records_decoded=0,test_data_files_opened=0,val_gt_records_decoded=0,
        heads_trained=0,optimizer_parameter_updates=0,synthetic_graph_calls=4,
        replica_graph_calls=0,cpu_threads=2,wall_seconds=time.perf_counter()-start,
        omitted_unavailable=['calibration plot', 'four-arm localization plot'],
        baseline_commit=head,source_sha256=pilot.sha256(Path(__file__))))
    print('STOPPED_AT_PREFLIGHT', 'train labels',len(Z),'protected files',len(sha0),
          'metadata paths',len(m0),'seconds',round(time.perf_counter()-start,2),flush=True)


if __name__ == '__main__':
    main()
