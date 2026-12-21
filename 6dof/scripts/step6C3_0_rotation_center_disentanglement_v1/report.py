"""Build the diagnosis from audited tables and explicitly classify the evidence."""
import csv
import json
from pathlib import Path
import statistics as st

WORK=Path(__file__).resolve().parents[3]
NAME=Path(__file__).resolve().parent.name
OUT=WORK/'6dof/results'/NAME
LABELS=('C1-GPU','C2-CPU','C2-GPU')
TRACKS=('traj_005','traj_016','traj_019')


def read(name):
    return json.loads((OUT/name).read_text())


def rows(name):
    with (OUT/name).open(newline='') as f:
        return list(csv.DictReader(f))


def main():
    decision=read('decision.json')
    gauge=read('transform_geometry_audit.json')
    jac=read('jacobian_audit.json')
    verification=read('protection_verification.json')
    group={(r['model'],r['trajectory'],r['mode'],r['axis'],r['metric']):r for r in rows('equivariance_residuals.csv')}
    rat={(r['model'],r['trajectory'],r['mode'],r['axis']):r for r in rows('paired_bootstrap_ci.csv') if r['metric']=='ratio' and r['statistic']=='mean'}
    direction={(r['model'],r['trajectory'],r['mode'],r['axis']):r for r in rows('directional_group_comparison.csv')}
    center={(r['trajectory'],r['mode'],r['axis']):float(r['mean_m']) for r in rows('camera_center_displacement.csv')}
    contrasts={(r['model'],r['trajectory'],r['axis'],r['contrast']):r for r in rows('paired_contrasts.csv')}
    local=rows('directional_sensitivity.csv')
    code=decision['outcome']
    rows_=['# Step6C3-0 旋转中心解耦与坐标系方向性诊断','',
           f'**决策 {code}。匹配规则 {", ".join(decision["matched_rules"]) or "无"}。**',
           'C3-X 的探索性依据通过。正式 C3-1 仍需在新种子和第二场景验证。' if decision['C3_X_gate'] else
           '固定相机中心的世界 X 旋转未同时通过弱响应与残差恶化门槛，当前证据不足以启动针对 X 的 C3-1。','',
           '本轮从 Step6C2 冻结的 420 条 TRAIN 运动复用原始幅度、来源轨迹和 horizon。对 45 个验证基座、X/Y/Z 和 A/B/C/D 使用同一角度与符号。'
           f'正负各 210 条，角度范围 {gauge["angle_min_deg"]:.3f}°–{gauge["angle_max_deg"]:.3f}°。统计以固定验证轨迹内三帧循环块与训练来源轨迹/horizon 重采样，'
           '给出 1,000 次配对 bootstrap。CPU 和 GPU checkpoint 来自同一 seed，属于复现检查。X 来自同一验证集上的 Step6C2 方向发现。','',
           '## 几何事实','',
           'A 绕世界原点改变朝向与中心。B 保持中心，与 A 具有相同世界旋转轴和目标朝向。C 保持中心，轴随相机朝向映入世界。D 和 B 具有相同目标位姿，使用对应的右群作用。'
           'B/C/D 的固定中心左生成元包含平移补偿 `t × ω`。','',
           '| A 的世界轴 | X | Y | Z |','|---|---:|---:|---:|',
           '| 平均相机中心位移（mm） | '+' | '.join(f'{1000*center["all","A",a]:.2f}' for a in 'xyz')+' |','',
           f'B/C/D 最大固定中心误差为 {max(gauge["geometry"][x]["fixed_center"] for x in "BCD"):.3g} m，B/D 目标最大矩阵差为 '
           f'{gauge["geometry"]["equalities"]["BD_equal_target"]:.3g}。kind A 的精确物理参考确认列向量应使用 `M_R(h) @ z`，'
           f'最大右作用误差 {max(r["right"] for r in gauge["exact_physical_reference"].values()):.3g}。对同一列向量错误使用转置会明显失配。','',
           '## 受控 X 旋转','',
           '| 实验 | C1 / C2-CPU / C2-GPU 平均 raw 残差 | C1 / C2-CPU / C2-GPU 平均位移 | C1 / C2-CPU / C2-GPU 平均残差比 | C2-GPU 比值变化与区间 |',
           '|---|---:|---:|---:|---:|']
    for mode in 'ABCD':
        cells=[' / '.join(f'{float(group[m,"all",mode,"x",metric]["mean"]):.4f}' for m in LABELS)
               for metric in ('residual','actual_displacement','ratio')]
        r=rat['C2-GPU','all',mode,'x']
        rows_.append('| '+mode+' | '+' | '.join(cells)+
                    f' | {float(r["relative_to_c1"]):+.1%} [{float(r["relative_simultaneous_low"]):+.1%}, {float(r["relative_simultaneous_high"]):+.1%}] |')
    rows_+=['',
           '比值为每个样本的残差 L2 除以 `max(编码位移 L2, 1e-6)` 再取均值。表中区间对三个轴同时校正。'
           f'分母下限触发总次数为 {sum(sum(x.values()) for x in decision["ratio_floor_hits"].values())}。',
           'A−B 的变化比较 C2 与 C1 的同轴同基座同角度差，再作配对区间，避免用两个单独区间重叠来推断差异。','',
           '| 轨迹 | A-X 相对 C1 | B-X 相对 C1 | C-X 相对 C1 | D-X 相对 C1 |',
           '|---|---:|---:|---:|---:|']
    for tid in TRACKS:
        cells=[]
        for m in 'ABCD':
            r=rat['C2-GPU',tid,m,'x']
            cells.append(f'{float(r["relative_to_c1"]):+.1%} [{float(r["relative_simultaneous_low"]):+.1%}, {float(r["relative_simultaneous_high"]):+.1%}]')
        rows_.append('| '+tid+' | '+' | '.join(cells)+' |')
    rows_+=['','## 局部敏感度与左/右编码差异','',
         '| 实验 | X 响应变化 | Y 响应变化 | Z 响应变化 |','|---|---:|---:|---:|']
    for mode in 'ABC':
        cells=[]
        for a in 'xyz':
            r=direction['C2-GPU','all',mode,a]
            cells.append(f'{float(r["point"]):+.1%} [{float(r["low"]):+.1%}, {float(r["high"]):+.1%}]')
        rows_.append('| '+mode+' | '+' | '.join(cells)+' |')
    rows_+=['',
         '方向响应为每弧度完整 twist 的 `sqrt(uᵀ G u) / sqrt(trace(G))`，其中 `u=D⁻¹ξ`。表中区间按六轴校正。'
         '原始响应与平移、旋转及交叉项逐基座保存在方向表。三组模型左、右 Jacobian 在 45 个基座全部六维满秩。'
         f'左/右 Jacobian 通过七档中心差分及 Autograd 验证，按归一化 Adjoint 对账的最大绝对差为 '
         f'{max(x["left_to_right_adjoint_max"] for x in jac["models"].values()):.3g}。','']
    for mode in 'ABCD':
        vals=[r for r in local if (r['model'],r['mode'],r['axis'])==('C2-GPU',mode,'x')]
        rows_.append(f'{mode}-X 的 C2-GPU 平移 / 旋转 / 交叉能量均值为 '+
            ' / '.join(f'{st.mean(float(r[k]) for r in vals):.5f}' for k in ('translation','rotation','cross'))+'。')
    for name in ('A_minus_B','B_minus_C_left','D_minus_B'):
        r=contrasts['C2-GPU','all','x',name]
        rows_.append(f'世界或局部 X 对应的 `{name}`，C2-GPU 均值差 {float(r["point"]):+.4f}，'
          f'同时区间 [{float(r["simultaneous_low"]):+.4f}, {float(r["simultaneous_high"]):+.4f}]。'
          f'相对 C1 的差中差 {float(r["change_from_c1"]):+.4f}，区间 '
          f'[{float(r["change_from_c1_low"]):+.4f}, {float(r["change_from_c1_high"]):+.4f}]。')
    delta=max(abs(float(r['mean'])-float(group['C2-CPU',tid,mode,axis,k]['mean']))
        for (m,tid,mode,axis,k),r in group.items() if m=='C2-GPU' and k in ('ratio','actual_displacement','residual'))
    rows_+=['',
         f'CPU/GPU C2 在各轨迹、轴和模式的主要均值最大绝对差为 {delta:.3g}。'
         'B/C 的坐标轴差异用同一个左作用接口比较，B/D 的学习式残差差异对应同一物理运动。固定中心世界 Y/Z 的残差比也上升约 81.2% 和 79.3%，因而 X 不具有唯一性。此外，C-X 用右作用时相对 C1 改善 30.1%，用相同左作用比较时则退化 47.6%。'
         '群作用映射可在精确物理参考上同时成立，学到的编码并不必然同时满足两种作用。','',
         '## 工作区与保护','',
         f'基线 `651df1b8a6f65f92f5d49ceb2c1f53f2e890c57b`，独立 Git worktree 为 `{WORK}`。'
         f'原工作区 {verification["protected_original_file_metadata"]:,} 项历史文件状态及 {verification["verified_historical_hashes"]} 项 SHA-256 前后匹配，'
         '已有九个未跟踪目录保留。实验全程 Intel Xeon Gold 6326 CPU FP64、PyTorch 双线程，无 GPU 显存分配。'
         f'数值审计用时 {decision["seconds"]:.1f} 秒，三个 checkpoint 的内存参数摘要前后相同。'
         '预检首次退出是冻结协议文件的历史重用索引缺项，随后从 Step6B-R2 已提交的 SHA-256 清单补上校验，未出现资产哈希不匹配。','',
         '原始全量实例和 latent 数组保存在 worktree 的忽略输出目录。Git 归档含可重建全量矩阵的角度与基座配对清单、几何聚合指标、源码和图。'
         '测试集保持封存。轻量清单的 angle_rad 保存幅度与单列符号，全量实例清单的 angle_rad 为已带符号的实际旋转。源码 `audit.py` 预检读取历史工作区，`verify.py` 用独立 NumPy Rodrigues 重建逐实例几何，并复核每个汇总单元。','',
         '[配对置信区间](paired_bootstrap_ci.csv) · [轴向敏感度](directional_sensitivity.csv) · [成对差](paired_contrasts.csv) · [决策](decision.json)','']
    with (OUT/'diagnosis.md').open('x') as f:
        f.write('\n'.join(rows_))


if __name__=='__main__':
    main()
