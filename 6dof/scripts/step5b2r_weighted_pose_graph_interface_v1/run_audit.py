"""Run the Step5B-2R infrastructure audit with no training or test access."""
import csv
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from weighted_solver import pilot
from chart_audit import RULE, audit
from solver_checks import unit_weight_check, synthetic_check, finite_differences

NAME=Path(__file__).parent.name
SIX=pilot.SIX
ROOT=SIX.parent
OUT=SIX/'outputs'/NAME
BASE='ee12bfd892bb55f383740610c20eb33f9eeef964'
PREVIOUS=SIX/'results/step5b2_observation_aware_uncertainty_pilot_v1'


def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()


def write(name, data):
    pilot.write_json(OUT/name,data)


def inventory():
    stats={}
    for top in (ROOT/'3dof',SIX):
        for directory,dirs,files in os.walk(top):
            dirs[:]=[d for d in dirs if d not in (NAME,'.git','__pycache__')]
            for f in files:
                if not f.endswith('.pyc'):
                    path=Path(directory)/f
                    s=path.lstat()
                    stats[str(path.relative_to(ROOT))]=[s.st_size,s.st_mode,s.st_mtime_ns,s.st_ino]
    return stats


def protect():
    inherited=pilot.read_json(PREVIOUS/'historical_asset_sha256.json')
    paths={ROOT/k for k in inherited if not k.startswith('6dof/scripts/'+PREVIOUS.name+'/')
           and 'final_test_geometric_probes' not in k}
    paths.update(SIX/'scripts'/PREVIOUS.name/f for f in ('preflight.py',))
    paths.update(SIX/'scripts/rgbd_se3_pose_graph_pilot_v1'/f for f in ('common.py','evaluate.py'))
    paths.update(pilot.PRE/f for f in ('frozen_data.pt','protocol_freeze.json','checkpoint_manifest.json'))
    for parent in (PREVIOUS,SIX/'outputs'/PREVIOUS.name,SIX/'figures'/PREVIOUS.name):
        paths.update(f for f in parent.rglob('*') if f.is_file())
    return {str(p.relative_to(ROOT)):pilot.sha256(p) for p in sorted(paths)}


def check_initial_gates(head):
    assert head==BASE and git('branch','--show-current')=='main'
    dirty=git('status','--porcelain=v1')
    assert dirty in ('',f'?? 6dof/scripts/{NAME}/'),dirty
    assert git('ls-remote','origin','refs/heads/main').split()[0]==head
    assert pilot.sha256(SIX/'results/rgbd_se3_pose_graph_pilot_v1/observations/rgbd_edge_manifest.json')==pilot.EDGE_SHA
    documented=pilot.read_json(PREVIOUS/'pose_graph_weight_interface_audit.json')
    labels=pilot.read_json(PREVIOUS/'train_supervision_audit.json')
    chart=pilot.read_json(PREVIOUS/'encoder_input_audit.json')
    assert (PREVIOUS/'preflight_report.md').is_file()
    assert documented['step5a_pose_max_abs_delta']==documented['step5b_pose_max_abs_delta']==0.
    assert labels['train_labels']==508 and chart['train_edges']==508
    assert np.array_equal(labels['D'],pilot.step5a.SCALE)


def plot_result(synthetic,plot,train,anchor,normalizer):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from src.cameras.se3 import rotation_geodesic

    figdir=OUT/'figures'
    figdir.mkdir()
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    cases=synthetic['inconsistent_loop']
    x=np.arange(3)
    for i,(r,col) in enumerate(zip(cases,('0.45','#ab528c','#267969'))):
        name=str(r['weights'])
        axes[0].bar(x+(i-1)*.24,r['norm_final'],width=.24,label=name,color=col)
        axes[1].plot([0,1],[r['initial_cost'],r['direct_final_cost']],'o-',label=name,color=col)
    axes[0].set(xticks=x,xticklabels=['0→1','1→2','0→2'],xlabel='Synthetic graph edge',
                ylabel='Final normalized SE(3) residual norm')
    axes[1].set(xticks=[0,1],xticklabels=['Chain initialization','Optimized'],ylabel='Weighted Huber objective',
                yscale='log')
    axes[0].legend(title='Edge weights',fontsize=8)
    axes[1].legend(fontsize=8)
    fig.savefig(figdir/'weighted_triangle.png',dpi=170)
    plt.close(fig)

    fig,ax=plt.subplots(2,3,figsize=(13,7),sharex=True,sharey=True,layout='constrained')
    def coords(T):
        return (normalizer.pose(T)[:,:3,3].norm(dim=1).numpy(),
                rotation_geodesic(anchor[:3,:3],T[:,:3,:3]).numpy()*180/np.pi)
    xyzr=coords(train['office_0']['real'])
    xyzs=coords(train['office_0']['synthetic'])
    for r,split in enumerate(('train','val')):
        for c,chart in enumerate(('A_target','B_source','B_target')):
            a=ax[r,c]
            a.scatter(*xyzs,s=4,alpha=.12,label='2B train synthetic',color='#365d9c',linewidths=0)
            a.scatter(*xyzr,s=8,alpha=.4,label='2B train observed',color='#333333',linewidths=0)
            a.scatter(*coords(plot[split,chart]),s=8,alpha=.65,label='RGB-D chart',color='#b64143',linewidths=0)
            a.set(title=f'{split.title()} {chart.replace("_"," ")}',xlabel='Normalized translation radius',
                  ylabel='Rotation angle from A (deg)')
    ax[0,0].legend(fontsize=7,loc='lower right')
    fig.savefig(figdir/'chart_joint_distribution.png',dpi=170)
    plt.close(fig)


def finish(head, start, meta0, sha0, outcome):
    meta1,sha1=inventory(),protect()
    meta_diff=sorted(k for k in meta0.keys()|meta1.keys() if meta0.get(k)!=meta1.get(k))
    sha_diff=sorted(k for k in sha0.keys()|sha1.keys() if sha0.get(k)!=sha1.get(k))
    write('protected_files_verification.json',dict(passed=not meta_diff and not sha_diff,
        metadata_paths=len(meta0),sha256_files=len(sha0),historical_metadata_changes=meta_diff,
        content_changes=sha_diff,start_commit=head,edge_sha256=pilot.sha256(pilot.OBS),
        scope='historical lab asset inventory and all required sources, checkpoints, references and outputs checked by SHA256; other historical paths checked by metadata. Unopened test assets are metadata-only.'))
    assert not meta_diff and not sha_diff
    assets=[p for p in OUT.rglob('*') if p.is_file()]
    write('delivery_verification.json',dict(weight_interface=outcome['Weight Interface'],
        encoder_input=outcome['Encoder Input'],test_files_opened=0,test_pose_records_decoded=0,
        train_steps=0,encoder_parameter_updates=0,gpu=False,cpu_threads=2,wall_seconds=time.perf_counter()-start,
        artifact_sha256={str(p.relative_to(OUT)):pilot.sha256(p) for p in assets}))
    print(outcome,'wall seconds',round(time.perf_counter()-start,2),flush=True)


def run():
    start=time.perf_counter()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    head=git('rev-parse','HEAD')
    check_initial_gates(head)
    OUT.mkdir(exist_ok=False)
    meta0,sha0=inventory(),protect()
    write('source_hashes.json',sha0)
    protocol=dict(start_commit=head,edge_sha256=pilot.EDGE_SHA,cpu_threads=2,
        unit_parity_thresholds={'pose_matrix_abs':1e-6,'relative_cost':1e-6,'absolute_ATE_RPE':1e-6},
        synthetic_weights=[[1,1,1],[.01,.01,100],[100,.01,.01]],D=pilot.SCALE.tolist(),
        scipy_solver={**pilot.SOLVER,'loss':'per-edge external weighted Huber'},
        chart_gates=RULE,solves='validation unit reproduction and synthetic only',
        commands='CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 /data1/users/zhangqun/conda-envs/py310/bin/python '+str(Path(__file__).relative_to(ROOT)),
        scripts_sha256={p.name:pilot.sha256(p) for p in Path(__file__).parent.glob('*.py')})
    write('protocol_lock.json',protocol)
    (OUT/'protocol_lock.sha256').write_text(pilot.sha256(OUT/'protocol_lock.json')+'\n')
    (OUT/'preflight_report.md').write_text(f"""# Step5B-2R 预检

本地与远端 main 从 {head} 开始。冻结 RGB-D 清单哈希为 {pilot.EDGE_SHA}。读回 Step5A/5B 代码、Step5B-2 输入、监督和权重审计，以及三种子 B/C 清单。本次新增独立求解入口。开始前对 {len(sha0)} 个历史资产和全部依赖测量 SHA-256，对 {len(meta0)} 个历史路径记录元数据。测试资产仅保护元数据。2B 训练参考从原 train/val 冻结包的 train 分区取得，验证 GT 的唯一用途是单位权重的历史指标复核。

分布门槛由历史 2B office_0 训练轨迹留一校准，候选映射锚点 A 沿用 Step5B。旋转和平移共同进入近邻和 MMD。门槛规则和求解配置在运行前写入 protocol_lock.json。
""",encoding='utf-8')
    (OUT/'weighted_solver_definition.md').write_text("""# 加权物理 SE(3) 求解器

每条边的残差是 r = Log(inv(Z) inv(X_i) X_j) / D，D = [0.05 m × 3, 5° × 3]。第一帧是锚点，初值使用原 offset-1 Chain，更新为 X_init Exp(delta)。SciPy 复用 TRF、2-point Jacobian、500 次函数预算、1e-10 的三项终止公差和 f_scale=1。分量顺序与 Step5A 一致。

对每个分量，令 z=r²。z≤1 时 rho(z)=z、rho′=1、rho″=0。z>1 时 rho(z)=2√z−1、rho′=1/√z、rho″=−0.5/z^(3/2)。回调把这三行分别乘以该边的同一正权重，SciPy 内置的 1/2 因子给出标准 Huber 代价之和。w=1 时严格还原原目标。鲁棒阈值在原每分量归一化残差上判断。权重在过滤断链外的边之前全部校验，零、负数、非有限或缺失值会被拒绝。

原 Step5A 的 edge_weight 只存于清单。Step5B 的固定 GRAPH_WEIGHT 只影响额外的 latent 项。历史求解器均未改动。
""",encoding='utf-8')

    groups,graphs=pilot.inputs()
    edges=pilot.read_json(pilot.OBS)['edges']
    unit=unit_weight_check(groups,graphs)
    write('unit_weight_reproduction.json',unit)
    if not unit['passed']:
        outcome={'Weight Interface':'FAIL','Encoder Input':'INCONCLUSIVE'}
        write('decision.json',outcome)
        (OUT/'diagnosis.md').write_text('单位权重未复现 Step5A。按预定规则停止。\n',encoding='utf-8')
        finish(head,start,meta0,sha0,outcome)
        return
    print('UNIT PARITY PASS', flush=True)
    synthetic=synthetic_check()
    fd=finite_differences()
    write('synthetic_heterogeneous_weight_test.json',synthetic)
    write('finite_difference_audit.json',fd)
    chart,coverage,plot,train,anchor,normalizer=audit(groups,graphs,edges)
    write('chart_distribution_audit.json',chart)
    with (OUT/'chart_coverage.csv').open('x',newline='') as stream:
        w=csv.DictWriter(stream,list(coverage[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(coverage)
    outcome={'Weight Interface':'PASS' if synthetic['passed'] and fd['passed'] else 'FAIL',
             'Encoder Input':chart['decision'],
             'chart_A':chart['candidates']['A']['decision'],'chart_B':chart['candidates']['B']['decision'],
             'uncertainty_heads_started':False, 'formal_localization_run':False,'3DGS_started':False}
    write('decision.json',outcome)
    plot_result(synthetic,plot,train,anchor,normalizer)
    report(head,outcome,unit,synthetic,fd,chart,coverage)
    finish(head,start,meta0,sha0,outcome)


def report(head,outcome,unit,syn,fd,chart,coverage):
    summary=chart['raw_pose_distributions']
    calib=chart['train_calibration']
    first=['# Step5B-2R 诊断','',
           f"**Weight Interface {outcome['Weight Interface']}；Encoder Input {outcome['Encoder Input']}。**",'',
           f"单位权重重现三条验证轨迹的节点、边、初值和固定锚点。位姿矩阵最大差 {max(r['max_pose_abs_difference'] for r in unit['rows']):.2e}，代价最大相对差 {max(r['relative_cost_difference'] for r in unit['rows']):.2e}。"]
    for k in ('translation_ATE_RMSE_m','rotation_ATE_RMSE_deg','RPE_translation_RMSE_m','RPE_rotation_RMSE_deg'):
        first.append(f"- {k} 最大绝对差 {max(r['metric_abs_differences'][k] for r in unit['rows']):.2e}。")
    first += ['',f"两个非等权冲突图与等权解的位姿差均约 {1000*min(syn['max_pose_differences_vs_uniform']):.2f} mm，和分段二次区域的解析解一致。有限差分的位姿目标梯度相对误差最小为 {min(x['objective_gradient_relative_error'] for x in fd['pose_gradient_checks']):.2e}。权重应力范围 1e-6 至 1e6，所有非法权重被拒绝。",'',
              '| 权重 | 初始 → 最终加权代价 | 末态三条边归一化范数 |','|---|---:|---|']
    for row in syn['inconsistent_loop']:
        norm=', '.join(f'{x:.5f}' for x in row['norm_final'])
        first.append(f"| {row['weights']} | {row['initial_cost']:.6g} → {row['direct_final_cost']:.6g} | {norm} |")
    first += ['',f"联合门槛由 14 条历史 office_0 训练真实轨迹留一校准。近邻上限 {calib['joint_nn_threshold']:.4f}，至少 90% 样本须受到支撑；RBF MMD 上限 {calib['mmd_threshold']:.4f}。近邻参考同时包含该场景的训练合成端点，MMD 参考为真实训练位姿。",'',
              '|输入|Train 归一化平移 RMS / 角度中位°|Val 同指标|Val 联合支持比例 / MMD|','|---|---:|---:|---:|']
    for name in ('A_target','B_source','B_target'):
        a,b=[summary[f'{s}/{name}']['pooled'] for s in ('train','val')]
        m=lambda r:f"{r['translation_radius_normalized']['rms']:.3f} / {r['rotation_angle_to_anchor_deg']['quantiles']['0.5']:.2f}"
        first.append(f"|{name}|{m(a)}|{m(b)}|{b['support_fraction']:.1%} / {b['mmd_to_train_real']:.3f}|")
    for s in ('train','val'):
        c=[r for r in coverage if r['split']==s]
        first.append(f"\n{s}：B 从可用 Chain 源节点覆盖 {sum(r['B_edges'] for r in c)}/{sum(r['A_edges'] for r in c)} 条边，两端均在 Chain 中的有 {sum(r['B_both_on_chain_edges'] for r in c)} 条。")
    first += ['',f"A 与 B 的分布判定分别为 {outcome['chart_A']} 和 {outcome['chart_B']}。B 的相对方向核验最大误差 {chart['chart_B_relative_reconstruction_max_abs']:.2e}。B 只读取冻结 RGB-D Chain。当所有初值先共乘一个刚体变换时，重新锚定首帧恢复原链；改变 A 本身仍会改变绝对编码。两种 chart 只作输入诊断，验证 GT 仅用于单位权重的 P0 指标对账。",'',
              ('现有候选没有达到直接复用旧编码器的门槛。保持 M2/M3 暂停。若继续研究，建议单独设计 train-only 相对运动编码，并保留物理 SE(3) 与普通编码对照。'
               if outcome['Encoder Input']!='PASS' else '无 GT chart 已达到本轮几何与分布门槛，仍需要单独验证不确定性预测与定位收益。'),
              '本轮没有训练任何模型，未运行正式定位对照与 3DGS。']
    (OUT/'diagnosis.md').write_text('\n'.join(first)+'\n',encoding='utf-8')


if __name__=='__main__':
    run()
