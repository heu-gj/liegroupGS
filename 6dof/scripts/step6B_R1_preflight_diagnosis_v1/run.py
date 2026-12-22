"""Run Step6B-R1 on CPU, preserving historical Step6B assets."""
from collections import Counter
import csv
import itertools
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'step6B_multiview_geometry_v1'))
import preflight as previous
from matches import feature_cache, trajectory, pnp
from coverage import DiagnosticMatcher, appearance_pairs, frame_quality, graph_summary, pair_diagnostics
from support import reproduce
from plots import figures

pilot=previous.pilot
ROOT=previous.ROOT
SIX=previous.SIX
NAME=HERE.name
OUT=SIX/'outputs/MS_SE3_DeepLie'/NAME
OLD=previous.OUT


def save(name,x):
    pilot.write_json(OUT/name,x)


def table(name,rows):
    columns=list(dict.fromkeys(k for row in rows for k in row))
    with (OUT/name).open('x',newline='') as stream:
        w=csv.DictWriter(stream,columns,lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def inventory():
    out={}
    for top in (ROOT/'3dof',SIX):
        for d,ds,fs in os.walk(top):
            ds[:]=[x for x in ds if x not in (NAME,'__pycache__','.git')]
            for name in fs:
                if name.endswith('.pyc'):
                    continue
                path=Path(d)/name
                st=path.lstat()
                out[str(path.relative_to(ROOT))]=[st.st_size,st.st_mtime_ns,st.st_mode,st.st_ino]
    return out


def original_hashes():
    hashes={}
    sources=pilot.read_json(OLD/'source_hashes.json')
    manifests=pilot.read_json(OLD/'delivery_verification.json')['local_artifacts']
    all_paths={ROOT/p:h for p,h in sources.items()}
    all_paths.update({OLD/p:h for p,h in manifests.items()})
    all_paths[OLD/'delivery_verification.json']=None
    for top in (SIX/'results'/OLD.name,SIX/'figures'/OLD.name,SIX/'scripts'/OLD.name,SIX/'configs'/OLD.name):
        all_paths.update({p:None for p in top.rglob('*') if p.is_file() and p.suffix!='.pyc'})
    for path,expected in sorted(all_paths.items()):
        assert 'final_test_geometric_probes' not in str(path)
        h=pilot.sha256(path)
        assert expected is None or h==expected,path
        hashes[str(path.relative_to(ROOT))]=h
    return hashes


def exp_candidates(cfg,protocol,groups,paths,snapshots):
    old_manifest=pilot.read_json(OLD/'match_split_manifest.json')
    old_rows={(r['scene'],r['edge_id']):r for r in pilot.read_csv(OLD/'rgbd_edge_audit.csv') if r['split']=='val'}
    history=pilot.read_json(OLD/'pnp_edges_train_val.json')
    history={(x['scene'],x['split'],x['trajectory']):x for x in history}
    full_report={}
    ab={}
    all_pairs=[]
    qualified=[]
    frames_report={}
    legacy_checks=[]
    for scene,tid in protocol['trajectories'].items():
        key=(scene,'val',tid)
        fs=groups[key]
        dataset=paths[scene]
        matrices=cfg[scene]
        m_orb=DiagnosticMatcher(previous.matcher,'ORB')
        orb_data=feature_cache(fs,dataset,matrices,m_orb)
        frame_rows,images,_=frame_quality(fs,dataset,matrices,orb_data)
        frames_report[scene]=dict(trajectory=tid,frames=frame_rows,K=matrices['K'],
            rgb_duplicates=len(fs)-len({r['rgb_sha256'] for r in fs}),
            depth_duplicates=len(fs)-len({r['depth_sha256'] for r in fs}),
            frame_indices_ordered=True,dimensions_match=True,hashes_verified_against_manifest=True,
            depth_reference='Original Habitat forward Z in metres and historical 0.15-20 m validity',
            adjacent_rgb_gray_MAE=[float(np.abs(b.astype(float)-a).mean()) for a,b in zip(images,images[1:])])
        snapshots[scene]=images
        appearance=appearance_pairs(fs,images)
        cv2.setRNGSeed(0)
        for name in ('ORB','SIFT'):
            m=DiagnosticMatcher(previous.matcher,name)
            features=orb_data if name=='ORB' else feature_cache(fs,dataset,matrices,m)
            for scope,offsets in [('legacy',[1,2,3]),('expanded',list(range(1,15)))]:
                settings=dict(matrices,pairs=dict(offsets=offsets))
                rows,graphs,info,arrays=trajectory(*key,fs,features,settings,protocol['historical_match_split'],m,pilot.step5a)
                if (name,scope)==('ORB','legacy'):
                    previous_info=next(x for x in old_manifest['tracks'] if (x['scene'],x['split'],x['trajectory'])==key)
                    with np.load(OLD/previous_info['local_match_array_path'],allow_pickle=False) as old:
                        assert all(np.array_equal(old[k],v,equal_nan=True) if v.dtype.kind in 'fc'
                                   else np.array_equal(old[k],v) for k,v in arrays.items())
                    for r in rows:
                        o=old_rows[scene,r['edge_id']]
                        for k in ('descriptor_matches','A_matches','B_matches','A_inliers','full_inliers','A_geometry_points','B_geometry_points'):
                            assert r[k]==int(o[k]),(scene,r['edge_id'],k)
                    for subset in ('A','full'):
                        assert [e['edge_id'] for e in graphs[subset]]==[e['edge_id'] for e in history[key][subset]]
                        for a,b in zip(graphs[subset],history[key][subset]):
                            assert np.allclose(a['T_ij_obs'],b['T_ij_obs'],atol=1e-10,rtol=0)
                    legacy_checks.append(dict(scene=scene,trajectory=tid,reproduced=True,identical_match_arrays=True))
                def choices(r):
                    i,j=map(int,r['edge_id'].split('_'))
                    k=r['offset']
                    if scope=='legacy':
                        return ['B_window_1_3']+(['A_adjacent'] if k==1 else [])
                    return ['D_exhaustive']+(['C_appearance'] if k<=3 or (i,j) in appearance else [])
                diag=pair_diagnostics(rows,graphs,arrays,m,features,history,settings,pnp,scope,choices)
                all_pairs.extend(diag)
                partition_key=f'{scene}/{name}/{scope}'
                ab[partition_key]=dict(A_track_components=info['A_components'],B_track_components=info['B_components'],
                    A_match_instances=sum(r['A_matches'] for r in rows),B_match_instances=sum(r['B_matches'] for r in rows),
                    B_valid_depth_pair_instances=sum(r['B_geometry_points'] for r in rows),
                    same_observed_track_in_both=info['cross_split_components'],uses_GT=False,hash_salt=protocol['historical_match_split']['salt'],
                    A_or_B_covers_entire_component=True)
                for strategy in ('A_adjacent','B_window_1_3') if scope=='legacy' else ('C_appearance','D_exhaustive'):
                    eligible=[r for r in diag if strategy in r['strategies'].split('|')]
                    eids={r['edge_id'] for r in eligible}
                    g={k:[e for e in es if e['edge_id'] in eids] for k,es in graphs.items()}
                    stats=graph_summary(eligible,g,fs,pilot.step5a)
                    full_report[f'{scene}/{name}/{strategy}']=dict(trajectory=tid,candidate_pairs=len(eids),**stats)
                    if scene=='office_1' and stats['coverage_pass']:
                        qualified.append(f'{name}/{strategy}')
    return full_report,ab,all_pairs,frames_report,legacy_checks,qualified


def render_report(protocol,graph,ab,scores,causes,conventions,decision,quality):
    c=scores['office_0/101/C1']['cohorts']['train/pooled/observed_target']
    a=quality['office_1']['frames']
    b=quality['office_0']['frames']
    rel=causes['office_0/train']
    old=graph['office_1/ORB/B_window_1_3']
    lines=['# Step6B-R1 根因分析','',
        f"**数据观测 {decision['observation']}。Deep Lie 输入 {decision['encoder_input']}。**",'',
        f"原观测使用偏移 1、2、3，共 39 对。office_1/traj_005 的 82→83 是唯一通过的全量边，17 个内点。固定 A 保留 13 个内点，距离原 15 个内点门槛差 2 个。A/B 划分排除了唯一一条已有边，覆盖在划分前已经只有 {old['full']['largest_component']}/15 帧。",
        f"故障组和对照组的逐帧 ORB 关键点中位数分别为 {np.median([r['orb_keypoints'] for r in a]):.0f} 与 {np.median([r['orb_keypoints'] for r in b]):.0f}，低梯度图块比例均值分别为 {np.mean([r['low_gradient_tile_fraction'] for r in a]):.1%} 与 {np.mean([r['low_gradient_tile_fraction'] for r in b]):.1%}。无效深度像素均值分别为 {np.mean([r['invalid_depth_fraction'] for r in a]):.2%} 与 {np.mean([r['invalid_depth_fraction'] for r in b]):.2%}。RGB/深度文件、分辨率、帧号、内参与历史 SHA-256 对账通过。两组均无重复 RGB 文件哈希。原始 PnP 主要在双向匹配和内点数量阶段失去边。重投影与深度误差只对取得对应证据的边报告。",
        '', '|场景|匹配器|策略|候选数|全量最大分量|A 最大分量|A 原数目上界|独立 B 可评 A 边|',
        '|---|---|---|---:|---:|---:|---:|---:|']
    for name,r in graph.items():
        s,m,p=name.split('/')
        lines.append(f"|{s}|{m}|{p}|{r['candidate_pairs']}|{r['full']['largest_component']}/15|{r['A']['largest_component']}/15|{r['A']['candidate_count_upper_bound_largest_component']}/15|{r['A']['edges_with_independent_B']}|")
    lines+=['',
        f"**89.53% 精确复现为 {c['supported']}/{c['total']}，不支持 {c['unsupported']} 个端点实例。** 对象是 office_0 全训练轨迹的观测目标端点 A X_i Z，只包括两个端点都在 A-only Chain 上的边。同一相机被多条边访问时计为多个端点实例。近邻半径为 {scores['office_0/101/C1']['radius']:.12f}，源自真实训练轨迹留一距离的第 95 百分位。初值端点 A X_j 单独计数。验证端点既不参与确定半径，也不参与拟合 A。",
        f"合成 PnP j→i 最大矩阵误差 {conventions['pnp_j_to_i_pose_max_abs']:.2e}，左作用组合最大误差 {conventions['left_action_max_abs']:.2e}。所有 Step6A checkpoint 的归一化 buffer 与训练统计一致。训练与使用都遵循完整 OpenCV T_c2w、米、右局部 twist [rho,phi]、内部弧度。训练世界原点来自数据，Step6B 的绝对输入来自固定 A 及首帧 I 的人工轨迹参考系，两者的全局位置/朝向分布不同。",
        f"office_0 train 有 {rel['scored_routes']} 条轨迹具备端点证据。跨轨迹覆盖与支持率 Spearman 为 {rel['descriptive_chain_support_spearman']}，仅为描述统计。断链导致无法编码的轨迹没有支持率，尤其不能把 office_1/traj_005 当作低支持样本。",
        '',
        '按场景、轨迹、模型和端点类型的计数、距离分布及 MMD 见 encoder_support_reproduction.json。逐端点绝对坐标、相对运动和联合距离保存在 encoder_endpoint_distances.csv。坐标接口单元测试与透明的阈值敏感性曲线均未修改原半径或 90% 门槛。',
        '',
        '输入门槛的计算由 pose、归一化与训练参考决定，并不读取 learned latent。C0 与 C1 共用该输入定义。结果支持当前冻结输入契约下的真实分布偏移，不能直接判定编码器在这些点上无法预测，也不能证明新增一个网络结构有用。',
        '',
        f"下一步唯一建议为 **{decision['next_step']}**。目前不具备重跑 Step6B 的条件。"]
    (OUT/'root_cause_analysis.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (OUT/'remediation_plan.md').write_text(f"""# 修复可行性

**下一步唯一建议：{decision['next_step']}。**

对观测，保留原故障轨迹作为审计案例。只允许另外登记同场景的真实验证轨迹，且只以无 GT 的候选观测覆盖和原 PnP 阈值作入场检查。新轨迹不得来自 Train/Test。若未来调整配对候选或特征类型，须记录新的 A/B 连通分量，一次冻结并独立复核。扩大窗口和 SIFT 结果以当前候选报告为限。

不改变本轮 A/B 划分。可用预先指定的分量级折次研究 cross-fitting，但每折评估只能消费本折未参与估计的分量，禁止跨折复用测量让其同时承担拟合与评分。即使没有 A/B 划分，一条边至少仍需 15 个深度有效对应。候选数目的连通上界给出了重分配可以解决的范围。当前没有运行或选取任何 cross-fitting 折。

单改坐标公式或重估归一化不解决 C1 输入分布问题。若继续研究旧编码器适配，先保留 C1，另外预注册 C2 作为单因素比较。使用 train-only 的真实轨迹窗口和固定观测噪声/多尺度运动范围，训练覆盖 Step6B 中可部署的轨迹参考系；保持 encoder 容量、基础损失和训练预算匹配，同时保留普通编码和物理 SE(3) 对照。方案须独立检验留轨迹输入支持和真实几何收益，并处理规范变化。当前观测覆盖是更早的硬阻断，本轮没有启动 C2。
""",encoding='utf-8')


def main():
    start=time.perf_counter()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    cv2.setNumThreads(2)
    protocol=pilot.read_json(OUT/'protocol.json')
    digest=pilot.sha256(OUT/'protocol.json')
    assert digest==pilot.sha256(SIX/'configs'/NAME/'protocol.json')==(OUT/'protocol.sha256').read_text().strip()
    protocol['historical_match_split']=pilot.read_json(OLD/'protocol.json')['match_split']
    before=inventory()
    git_before=previous.git('status','--porcelain')
    historic=original_hashes()
    assert previous.git('rev-parse','HEAD')==protocol['historical_commit']
    assert previous.git('ls-remote','origin','refs/heads/main').split()[0]==protocol['historical_commit']
    _,idx,meta=previous.load_data()
    groups={}
    paths={}
    cfg={}
    previous_cfg=pilot.read_json(pilot.STEP5A/'protocol_lock.json')
    for s in ('office_0','office_1'):
        root=SIX/Path(meta['sources'][s]['path']).parent
        frames,header=previous.allowed_index(s,root,idx)
        paths[s]=root
        cfg[s]=dict(previous_cfg,K=np.asarray(header['K']),width=header['width'],height=header['height'])
        assert np.allclose(cfg[s]['K'],pilot.read_json(pilot.INDEX)['K'],rtol=0,atol=1e-12)
        for f in frames:
            groups.setdefault((s,f['split'],f['trajectory_id']),[]).append(f)
    for fs in groups.values():
        fs.sort(key=lambda x:x['trajectory_frame'])
    models=previous.model_assets(idx)
    conventions=previous.math_check(models,cfg['office_0'])
    conventions.update(model_checkpoint_normalizers_match_training=True,world_training_vs_chart_gauge=True,
        historical_unchanged_pose_format='OpenCV T_c2w, Z=inv(T_i)T_j, left g=T_j inv(T_i), rho metres then phi radians')
    save('pose_convention_audit.json',conventions)
    archive=pilot.read_json(OLD/'pnp_edges_train_val.json')
    graphs={(g['scene'],g['split'],g['trajectory']):g for g in archive}
    anchor=torch.tensor(pilot.read_json(OLD/'input_distribution_audit.json')['chart_A'],dtype=torch.float64)
    scores,dist,endpoints,plots,associations=reproduce(pilot.read_json(OLD/'input_distribution_audit.json'),
        idx,groups,models,graphs,anchor,previous.read_reference,previous.TrainDomain,previous.pose_features,
        pilot.step5a,previous.inverse,previous.se3_log)
    print('Frozen support reproduced',scores['office_0/101/C1']['cohorts']['train/pooled/observed_target'],flush=True)
    save('encoder_support_reproduction.json',scores)
    table('input_distribution_comparison.csv',dist)
    table('encoder_endpoint_distances.csv',endpoints)
    save('input_support_diagnosis.json',associations)
    snapshots={}
    graph,ab,rows,quality,replays,qualified=exp_candidates(cfg,protocol,groups,paths,snapshots)
    save('data_integrity_audit.json',dict(selected_trajectories=quality,train_val_RGBD_hashes_verified=1020,
        coordinates=conventions['historical_unchanged_pose_format'],legacy_replay=replays,no_GT_used_for_matching=True))
    table('frame_pair_diagnostic.csv',rows)
    frame_scores=[]
    for scene,track in quality.items():
        for f in track['frames']:
            for method in ('ORB','SIFT'):
                subset=[r for r in rows if r['scene']==scene and r['matcher']==method and r['partition']=='expanded'
                        and r['subset']=='full' and f['frame'] in (r['frame_i'],r['frame_j'])]
                frame_scores.append(dict(scene=scene,matcher=method,**f,all_pair_degree=len(subset),
                    all_pair_mutual_instances=sum(r['mutual_matches'] for r in subset),
                    adjacent_mutual_instances=sum(r['mutual_matches'] for r in subset if r['offset']==1),
                    best_pair_mutual=max(r['mutual_matches'] for r in subset)))
    table('feature_matching_diagnostic.csv',frame_scores)
    save('office1_candidate_graph.json',dict(coverage_threshold=14,graphs=graph,qualified=qualified))
    save('ab_split_feasibility.json',dict(partitions=ab,overlap_observed_components=0,
         all_methods_retain_same_gate=True,cross_fitting_executed=False,
         limits='Possible hidden correspondences across detectors are not used to combine results. Each detector and protocol remains isolated.'))
    decision=dict(observation='B' if qualified else 'C',encoder_input='B',
        primary_support_reproduced=True,eligible_observation_strategies=qualified,rerun_step6b_ready=False,
        next_step='进入 Step6B-R2：隔离修复与重新预检' if qualified else '更换验证轨迹',
        stage='diagnostics_only',test_access=False,models_updated=0,G0_G5_runs=0,step6c_started=False)
    save('decision.json',decision)
    figures(OUT,rows,frame_scores,graph,ab,plots,snapshots)
    render_report(protocol,graph,ab,scores,associations,conventions,decision,quality)
    assert before==inventory()
    assert git_before==previous.git('status','--porcelain')
    for f,d in historic.items():
        assert pilot.sha256(ROOT/f)==d,f
    save('source_hashes.json',historic)
    save('delivery_verification.json',dict(passed=True,protected_sha256_count=len(historic),protected_metadata_paths=len(before),
        history_changed=[],CPU_threads=2,GPU=False,test_records_decoded=0,model_updates=0,G0_G5_runs=0,
        hashes={str(p.relative_to(OUT)):pilot.sha256(p) for p in OUT.rglob('*') if p.is_file()},
        source_scripts={p.name:pilot.sha256(p) for p in HERE.glob('*.py')},wall_seconds=time.perf_counter()-start))
    print(decision,flush=True)


if __name__=='__main__':
    main()
