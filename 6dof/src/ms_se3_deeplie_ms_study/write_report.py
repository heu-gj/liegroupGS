"""Phase G: report only from persisted outputs; no data or model selection."""
import csv,json,math
from pathlib import Path
from .common import OUT,STUDY_ROOT,CODE,ROOT,write

def load(name):return json.loads((OUT/name).read_text())
def main():
    comparison=load('aggregation_comparison.json');grad=load('gradient_audit.json');mathd=load('math_validation.json')
    spd=load('spd_weight_stability.json');tests=load('unit_test_results.json')
    models={n:load(f'mechanisms/{n}.json') for n in comparison['summaries'] for n in [n['mechanism']]}
    names={'single_equivalent':'等效SingleMetric','three_quadratic':'三分支二次','fixed_huber':'原ScaleSeparated',
           'A_amplitude_gate':'A幅度解析门控','B_feature_softmax':'B特征Softmax','C_joint_9_experts':'C旋转/平移九专家',
           'A_normalized_experts':'A+专家归一化','B_normalized_experts':'B+专家归一化','D_integrated_bands':'D积分分区聚合'}
    table='\n'.join(f"| {names[r['mechanism']]} | {r['negative_radial_gradient_count']} | {r['negative_curvature_sample_count']} | {r['minimum_Hessian_eigenvalue']:.6g} |" for r in comparison['summaries'])
    d=models['D_integrated_bands'];bands={}
    for group in ['pure_tx','pure_rx']:
        bands[group]={}
        for k in 'SML':
            a=[r['amplitude'] for r in d['records'] if r['group']==group and r.get('scan') and r['gradient_dominant']==k]
            bands[group][k]=[min(a),max(a)] if a else None
    probe=[]
    for group in ['small_translation','medium_translation','large_translation','medium_rotation','large_rotation']:
        r=next(s for s in d['records'] if s['group']==group)
        probe.append(f"| {group} | {' / '.join(f'{x:.6g}' for x in r['loss_terms'])} | {' / '.join(f'{x:.6g}' for x in r['gradient_norm'])} | {r['loss_dominant']} | {r['gradient_dominant']} |")
    maxfd=max(r['error'] for r in grad['additive_log_axis_FD'])
    maxhfd=max(r['error'] for r in grad['additive_log_Hessian_FD'])
    maxpfd=max(r['error'] for row in grad['physical_endpoint_checks'] for r in row['axis_checks'])
    figure_path='figures/04_integrated_actual_contributions.png'
    text=f'''# Step 1B.1 — SE(3) 多尺度门控与非线性聚合研究

日期：2026-11-20（Asia/Singapore）。状态：CPU float64 数学机制研究完成；**没有进入Step 1C，没有训练、优化器步骤、GPU、真实轨迹、RGB-D、历史checkpoint反序列化或3DGS**。

## 1. 交付范围、实际源代码与历史保护

新代码仅位于 `6dof/src/ms_se3_deeplie_ms_study/`，新输出仅位于 `6dof/outputs/MS_SE3_DeepLie/step1B_scale_gate_study/`。

已先审阅原Step1B报告、完整核心源码和原配置。本轮直接只读复用其SE3运算、解析表示和确定性运动生成器；主三基线在当前原始参数下的损失/梯度已逐点复现，没有加载任何历史训练模型。

原始40,849条清单逐条不变；当前增加了70个Step1B代码/结果及后续ZIP等交付文件，因此本轮保护**40,919**个既有文件。`original_scope_comparison.json` 保存70个新增路径，并没有以新的数量替换或缩减旧范围。最终完整SHA256/size/mtime_ns及符号链接复核见顶层 `protection_verification.json`。

**权威数值运行目录：`runs/revision03/`。** 初轮与revision02遇到PyTorch常量构造的自动微分兼容错误后停止，其输出和failure.json原样保留；revision03没有改变公式、参数、seed或验收标准，仅使用兼容的常量构造及经典Autograd检查原始SE3函数。顶层首轮扫描不是最终状态，读取索引请以 `authoritative_run.json` 为准。

## 2. Phase A/B：S主导的根本原因

真实原模型使用 `xi=Log(T_ref^-1 T)=[omega,v]`，`u_k=D_k^-1 xi`，`q_k=u_k^T W_k u_k`，`rho(q)=2 delta²(sqrt(1+q/delta²)-1)`。原尺度S/M/L为5°/50mm、15°/200mm、45°/800mm，W=I、alpha=1/3、delta=1。

纯轴残差x、分支物理尺度s下：

```text
L_k = 2 alpha delta² (sqrt(1+x²/(s² delta²))-1)
dL_k/dx = 2 alpha x / [s² sqrt(1+x²/(s² delta²))]
d²L_k/dx² = 2 alpha / [s² (1+x²/(s² delta²))^(3/2)]
```

小残差梯度约 `2 alpha x/s²`，大残差约 `2 alpha delta sign(x)/s`。因此小尺度的放大从1/s²降为1/s，**没有反转**；等权和单位W下，任意非零纯轴S梯度仍大于M/L。改变转折点不等于改变梯度所有权。

Hessian必须另外看：纯轴径向曲率大残差近似 `2 alpha delta³ s/abs(x)³`，可能由较大尺度占优；完整6维Hessian范数又包含没有被激发的其他方向，小尺度在那些方向仍非常敏感。故不能用loss或gate一项替代梯度和曲率结论。

Phase A/B逐点数值与推导在 `phaseAB_baseline_audit.json`。本轮所有分支主导统计分开记录loss、完整梯度范数、Hessian Frobenius范数、gate、signed径向梯度，不设平均激活率目标。

## 3. Phase C/D：候选机制、物理单位与复杂度

始终共享 `z(T)=vec_c(T)` 和 `rho_left(g)=I4⊗g`，不改任何生成元。所有x都是omega(rad)+v(m)，v是twist平移部分而非总是实际位移；真实平移由Exp中的V(omega)v保留。所有归一化使用theta(rad)/d(m)，没有混合裸六维欧氏范数。

### A：归一化幅度的解析门控

令 `q=||D_M^-1 xi||²`，a<b取既有尺度在公共单位中的几何中点能量，

```text
gS(q)=a/(q+a)
gM(q)=q/(q+a)-q/(q+b)
gL(q)=q/(q+b)
L_A=sum gk(q) rho(qk)
```

非负、和为1，q=0也平滑；3个专家、常数开销。幅度相同但转/平比例不同可能映射到同一个q，不能捕捉全部跨模态尺度差异。门控变化会引入完整额外导数。

### B：分支特征Softmax

q_k来自各分支归一化残差的平方范数；等先验Gaussian尺度证据为

```text
logit_k = -q_k/(2 tau) + 0.5 logdet(W_k) - logdet(D_k)
g=softmax(logit)
L_B=sum gk rho(qk)
```

本轮W=I、tau=1，不训练gate，也不施加分支均衡正则。logdet项来自密度体积归一化，不能省略后称为同一模型。另保存tau=0.5/1/2的固定敏感性对照，未据结果选温度。它可以切换尺度，但在转折区，额外gate梯度可能抵消或反转专家梯度。

### C：旋转/平移分离证据的联合门控

分别以3维旋转和3维平移归一化特征建立gR、gT，9个专家 `g_ij=gR_i*gT_j`，专家具有 `(theta_i,d_j)`。

它能表示“小旋转/大平移”SL和“大旋转/小平移”LS，胜过强迫两模态同一尺度的3专家路由；计算、梯度/Hessian记录约增加为9专家。本轮这些不一致模态组的实际梯度主导分别为SL/LS，但它仍出现负径向梯度，不能仅凭漂亮的门控切换采纳。

### 专家归一化聚合对照

A/B再各做 `rho(qk)*c_k²` 的固定归一化，c_k为原尺度在公共M单位中的RMS半径。此增益事先固定，不按样本激活比例标定。转/平尺度比不完全相同，所以它只能校准整体量级，不能把全部轴向曲率同时配平。结果显示归一化可以减轻gate引起的问题，但不足以给Softmax一个普遍曲率保证。

### D：正的梯度响应分区后积分

这是**与直接加权Huber独立的替代聚合**，无需再堆叠可学习网络。

按两种模态分别取 `q_R=||omega/theta_M||²`、`q_T=||v/d_M||²`。旋转阈值(a,b)=(1/3,3)，平移阈值(a,b)=(1/4,4)。g(q)同A，但这里它划分**导数响应**，不直接乘原Huber损失：

```text
F_S(q)=a log(1+q/a)
F_M(q)=b log(1+q/b)-a log(1+q/a)
F_L(q)=q-b log(1+q/b)
F'_k(q)=g_k(q)
L_D=sum_(m=R,T) sum_k beta_k F_k(q_m), beta=(1,1/2,1/4)
```

F在q>=0非负、连续可微；近零使用有界级数避免相消。beta是预设递减响应灵敏度，所有运行固定不改，没有训练或平均激活频率目标。旋转/平移通过完整Log的v/V耦合进入，而标定和响应尺度分开。

这确实超出**固定单SPD**损失族，但可等价写成单个分离模态、多转折的非线性鲁棒损失。它不是新的位姿信息，不保证任意数据上的表示学习收益，也不把“分支命名”当作独立神经容量。beta全相等时 `sum F=q` 重新退化为二次型，该反例已专门测试。

D的W在主实验冻结；不能直接开放任意6维交叉SPD后继续声称下面的模态分离证明适用。

## 4. 门控导数和局部曲率依据

对直接混合 `L=sum g_k ell_k`：

```text
grad L=sum (g_k grad ell_k + ell_k grad g_k)
H L=sum [g_k H ell_k + ell_k H g_k
         + grad g_k grad ell_k^T + grad ell_k grad g_k^T]
```

实验逐点计算两项梯度，不detach gate；54个门控/原点探针也核对乘法法则Hessian。B门控的分支梯度范数和／总梯度范数最大约722，说明相互抵消很严重。单看gate winner不会揭示这一点。

D不是上述乘积损失；其梯度为 `beta_k g_k(q) grad q`，Hessian为 `beta_k[g_k Hq + g'_k grad q grad q^T]`。`integrated_derivative_decomposition.json` 验证这两项没有遗漏。主扫描表中D的“显式乘积gate梯度=0”表示该分解不适用，**不是冻结或忽略了g的导数**；g'已进入Hessian。显示用gate为两模态g的平滑平均，真实所有权以各F项完整导数为准。

D总径向导数：

```text
f'(q)=betaL+(betaS-betaM)a/(q+a)+(betaM-betaL)b/(q+b)
f'(q)+2q f''(q) >= betaL-(betaS-betaL)/8 = 5/32 > 0
```

利用 `a(a-q)/(a+q)² >= -1/8`，可得**固定模态正度量、加性Log坐标下**总Hessian正定，且径向梯度向外为正。单分支可以有负曲率；删除某分支后也可能破坏总保证。右局部SE3重参数化、exact pi切面和可变度量不在此全域保证中。

## 5. Phase E：同样本连续幅度扫描与对照数据

9种机制使用完全相同的467个探针：3条各81点对数幅度曲线（平移1e-5–4m、旋转0.001–179.9°、耦合0.0001–6倍）、128个原Step1B确定性运动、96个小中大/跨模态补充探针。曲线定义连续，数值取密集固定网格，不把有限网格说成对所有实数幅度穷尽证明。

所有条件数、梯度、Hessian都注明公共5°/50mm单位；不把量纲不同的裸梯度比大小。

| 机制 | 负径向梯度样本数 /467 | 总Hessian出现负特征值样本数 /467 | 最小特征值（公共单位） |
|---|---:|---:|---:|
{table}

负径向梯度意味着沿当前误差射线增大误差时，损失反而下降。该现象在B/C上不是NaN或Autograd错误，而是完整门控导数揭示的机制风险。A虽没有负径向样本，仍存在负曲率；A归一化版在本组无负曲率，但没有D那样的明确一般曲率证明。

**不把负曲率当作本次数学数值验收失败，也不隐去它。** 数学身份/差分/有限性检验与候选是否推荐训练是两种结论。

### D的实际loss/gradient所有权

| 探针组 | 三分支loss（S/M/L） | 三分支完整梯度范数（公共单位） | loss最大分支 | gradient最大分支 |
|---|---|---|---|---|
{chr(10).join(probe)}

15°旋转处S/M梯度解析上平局，浮点argmax先取S；`ownership_ties_and_directional_curvature.json`保存相对差，不把此处说成决定性的S主导。主argmax标准没有更换。

纯平移的梯度主导区间，在本固定网格观察到：S约 `{bands['pure_tx']['S'][0]:.6g}–{bands['pure_tx']['S'][1]:.6g}` m，M约 `{bands['pure_tx']['M'][0]:.6g}–{bands['pure_tx']['M'][1]:.6g}` m，L约 `{bands['pure_tx']['L'][0]:.6g}–{bands['pure_tx']['L'][1]:.6g}` m。

纯旋转对应：S约 `{bands['pure_rx']['S'][0]:.6g}–{bands['pure_rx']['S'][1]:.6g}`°，M约 `{bands['pure_rx']['M'][0]:.6g}–{bands['pure_rx']['M'][1]:.6g}`°，L约 `{bands['pure_rx']['L'][0]:.6g}–{bands['pure_rx']['L'][1]:.6g}`°。区间间空隙只是网格间隔，精确边界应解beta_i g_i=beta_j g_j，不从图上假造精确门槛。

这提供了**不可只靠gate权重伪造的完整梯度贡献证据**。不过：loss的M主导带更窄；纯运动下完整6轴Hessian Frobenius norm仍可由S始终主导，因为未激发模态在原点有S曲率。相应的径向曲率也另存。因此只声称loss/gradient已出现互补频带，不声称所有指标/所有运动方向完全专门化。

![D的实际分支贡献](figures/04_integrated_actual_contributions.png)

### 与单非线性鲁棒对照的区别

除原始三基线外，还补充了**与D原点Hessian相同**的单SPD与单pseudo-Huber控制（`origin_matched_controls.json`）。排除仅因总体曲率重标定而显得更优的解释；但本轮没有任务精度指标，不能用更低loss声称更好。

D大残差尾部仍有 `betaL*q`，即残差平方尾部；pseudo-Huber是线性残差尾部。D的稳定曲率和持续梯度以更弱的极端异常值抑制换取，不能宣称它在噪声/异常值上必然优于原模型。

## 6. 消融与SPD收缩研究

285条固定消融记录分别执行：删掉贡献但保持其余原gate，以及屏蔽专家后重新Softmax归一化。两者不是同一种实验。D只做删除F项，不将显示gate错误地重新归一化后包装成同一积分损失；15个D消融中3个在所选探针上出现负曲率，证明原总曲率保证不自动继承。

SPD全程没有训练；1134条确定性谱/尺度压力路径及一阶、二阶gradcheck比较如下：

| 约束 | 能解决什么 | 不能解决什么 |
|---|---|---|
| 原Cholesky+epsilon I | 始终正定 | 不固定尺度，不限制上界/condition |
| trace归一化=6 | 消除整体缩小自由度，lambda_max<=6 | 不能阻止lambda_min接近0及方向性收缩 |
| -logdet正则 | 对塌缩施加代价 | 单独使用鼓励无界扩张；不是硬谱界 |
| trace-logdet-6 | 在I附近有coercive惩罚 | 有限权重不提供硬condition界，也不保证任务可识别 |
| 谱箱[0.5,2] | 硬限制特征值，condition<=4 | 仍可能整体趋向下界，不等于训练变好 |
| 仅condition约束 | 限制各向异性比例 | W=cI可在condition=1时整体缩小 |
| 冻结W=I | 排除收缩混杂，保留原物理尺度 | 无适应性；本轮主比较采用此对照 |
| trace+谱界 | 同时固定trace与有限各向异性 | 仍需具体任务与公平对照，不自动证明学习收益 |

实现了光滑矩阵函数：`W=lI+(u-l)(I+exp(-H))^-1`；另设 `K=2(I+exp(-2 sym H))^-1-I`，`W=I+0.25(K-tr(K)/6 I)`，理论trace6、eig∈(0.5,1.5)、condition<3，梯度和二阶梯度检查通过。

`frozen_vs_variable_metric_diagnostics.json`还给出反例：选 `W_k=(D_k D_M^-1)²` 时，所有物理A_k一致，尺度完全被W吸收，Gaussian gate等权不是“学到分工”而是表示退化。仅把W缩小降低loss的例子也保留，未称性能提升。

## 7. Phase F：群、几何不变性与数值检查

- 128个原确定性运动的左右群作用、相对运动、Exp/Log、Adjoint通过；各模型共享的6DOF编码未改变。记录11个实际位姿J，均数值rank6，完整谱/条件数保存；不由rank6推断整个损失全局稳定。
- 648项加性Log坐标六轴中心差分，最大绝对误差 `{maxfd:.4g}`；54项Hessian差分，最大误差 `{maxhfd:.4g}`；324项双端点物理右扰动梯度差分，最大误差 `{maxpfd:.4g}`；27项12维物理Hessian差分通过。容差在配置中预先固定。
- 10项独立单元测试以及2种SPD函数的一/二阶gradcheck通过；零残差值为0、梯度为0、局部Hessian正定，近零连续；pi附近只在不跨cut的分支检查，未宣称exact pi全局可微。
- 共同世界左变换 `(T_ref,T)->(G T_ref,G T)` 不改变右相对运动，各模型loss/gate按浮点精度不变。但改变相机局部原点、共轭或任意SE3 Adjoint不保证不变；反例数值保存，不宣称完整Adjoint不变性。
- D在Log坐标有总Hessian保证，**双端点右局部扰动在非零误差处仍出现负曲率**（三个探针的最小特征值约 -4.0e-5、-0.00322、-0.0927）；保留在gradient_audit，不能跨坐标系统推广凸性。
- 共享latent协方差与原模型完全同类，不因gate自动提高有效秩。单tx群体仍covariance rank1；零方差标null。Jacobian秩与协方差有效秩分开，不设“有效秩必须>=6”的数学断言。

## 8. 已保留的失败与局限

1. B/C原始Softmax直接混合出现负径向梯度及明显抵消，不建议未经修改直接用于位姿损失。
2. A有实际所有权切换但出现负曲率；A归一化版表现较好但仅是有限探针证据，不宣称全域保证。
3. D的S/M/L梯度频带是确定性设计结果，不是训练产生的专门化；M带有限，15°处平局，全部Hessian指标未形成相同分工。
4. D可重写为单个多转折非线性惩罚，超出单SPD不等于不可简化为任何单一函数；没有新增外部观测或位姿信息。
5. D分离转/平模态，是固定参考相机坐标下的损失；若后续学习完整跨模态SPD或改变门控，必须重新验证证明边界。
6. 本轮冻结W是为了排除收缩混杂，非“学习式SPD已解决”。
7. 所有候选的source/config/seed固定，未删除失败探针、温度或机制；初始兼容错误与作图分组错误记录均保留。作图只使用scan标签筛出幅度曲线，没有从数值统计中删除任何运动组。

## 9. 是否建议进入Step 1C

**D值得作为下一轮受控合成机制实验的首选候选；不建议将B/C直接混合损失或任意可学习SPD直接带入训练。** 证据是D的明确正径向响应/Log坐标曲率下界、467同批探针的零负径向/负曲率记录，以及不同幅度下实际分支梯度贡献和差分复核。

但这不是对原计划全面Step1C的无条件放行。先确定一个真正训练/估计任务、冻结W或约束trace与谱界、明确鲁棒异常模型，以及和**单多转折非线性惩罚**（而非仅单二次型）的同监督/同容量控制。加入跨模态可学习度量、gate学习或噪声目标前，必须重验曲率和信息公平性。

本轮未启动任何Step1C或网络训练，完成后停止，等待用户后续指令。

## 10. 文件索引和复现

- `phaseAB_baseline_audit.json`：原始主导原因的数值/导数依据。
- `phaseC_design.md`、`experiment_config.json`：事先固定候选、参数和差分标准。
- `runs/revision03/mechanisms/`：9机制逐样本loss、gate、full gradient、Hessian及两项梯度分解。
- `runs/revision03/aggregation_comparison.json`、`sample_manifest.json`：汇总与全部相同样本。
- `runs/revision03/branch_ablation.json`、`temperature_sensitivity.json`：消融和未调参温度比较。
- `runs/revision03/integrated_derivative_decomposition.json`：D的gate和曲率解析拆分。
- `runs/revision03/spd_weight_stability.json`、`frozen_vs_variable_metric_diagnostics.json`：谱/收缩压力测试。
- `runs/revision03/math_validation.json`、`gradient_audit.json`、`unit_test_results.json`：正确性与差分。
- `figures/`：6组PNG+PDF，覆盖loss/gradient/Hessian/gate、负曲率、梯度拆分、所有权与SPD。
- `original_scope_comparison.json`、`protected_before.json`、`protection_verification.json`：历史SHA保护。
- `new_file_inventory.json`、`artifact_manifest.json`：全部新文件与哈希。

复现脚本均在新代码目录，不修改旧入口；使用新的运行子目录避免覆盖结果：

```bash
MS_STUDY_RUN=runs/new_recheck PYTHONPATH=6dof/src CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 /data1/users/zhangqun/conda-envs/py310/bin/python -B -m ms_se3_deeplie_ms_study.run_study
```

`supplement.py`、`matched_controls.py`产生额外的明确标注控制与解释性诊断；`plots.py`只读已保存数值，不拟合数据。本阶段没有训练checkpoint产物；旧checkpoint只按保护要求读字节哈希，不作反序列化。
'''
    with (STUDY_ROOT/'step1B_scale_gate_report.md').open('x') as f:f.write(text)
    # Compact machine-readable table and CSV are derived from exactly the same records.
    write('measured_ownership_bands.json',{'grid_observed_gradient_dominance_intervals':bands,'not_exact_boundaries':True})
    with (STUDY_ROOT/'mechanism_comparison.csv').open('x') as f:
        fields=list(comparison['summaries'][0]);w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(comparison['summaries'])
    with (STUDY_ROOT/'spd_stability_report.md').open('x') as f:
        f.write('# SPD稳定性结论\n\n主实验冻结W=I；1134条确定性谱/尺度压力路径，未训练。\n\n')
        for k,v in spd['conclusions'].items():f.write(f'- **{k}**：{v}\n')
        f.write('\ntrace与谱界合用可限制整体收缩和病态；不证明可学习几何任务可识别。完整公式和一阶/二阶gradcheck见权威运行的spd_weight_stability.json。\n')
    with (STUDY_ROOT/'authoritative_run.json').open('x') as f:
        json.dump({'authoritative_numerical_run':str(OUT.relative_to(STUDY_ROOT)),
                   'completed_phases':['A','B','C','D','E','F','G'],
                   'earlier_failures':['failure.json','runs/revision02/failure.json','rendering_issue.json'],
                   'earlier_results_retained_without_deletion':True,'formulas_config_seed_unchanged_during_compatibility_repairs':True},f,indent=2)
    print('REPORT_WRITTEN',len(text),'characters',flush=True)
if __name__=='__main__':main()
