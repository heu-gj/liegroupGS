"""Persist final report from records; no model or weight changes."""
from .common import *
import statistics

def cr(name):
    with (OUT/name).open() as f:return list(csv.DictReader(f))

def main():
    setup();validation=read(OUT/'final_validation.json');assert validation['passed'];protection=read(OUT/'protection_verification.json');assert protection['passed']
    training=read(OUT/'training_summary.json');evaluation=read(OUT/'selected_evaluation_summary.json');pair=read(OUT/'paired_statistics.json');outcome=read(OUT/'outcome_judgement.json');weights=read(OUT/'balancing_weight_design.json');initial=read(OUT/'initial_residual_exposure.json');preserve=read(OUT/'fixed_response_preservation.json');smoke=read(OUT/'smoke_test_report.json');runtimes=cr('runtime_comparison.csv');cost={g:{k:statistics.mean(float(r[k]) for r in runtimes if r['model']==g) for k in ['synchronized_optimizer_seconds','training_wall_seconds','diagnostics_callback_seconds','comparable_wall_excluding_diagnostic_seconds','peak_training_allocated_MiB','peak_training_reserved_MiB','inference_mean_us_per_pose']} for g in ['A','B','C']}
    mean=lambda group,split,scope,metric:statistics.mean(evaluation[str(s)][group][split]['geometry'][scope][metric] for s in CFG['seeds'])
    meanloss=lambda group,split,scope:statistics.mean(evaluation[str(s)][group][split]['unweighted_loss_by_group'][scope] for s in CFG['seeds'])
    metric_table=[]
    for g in ['A','B','C']:
        metric_table.append(f"| {g} | {mean(g,'train','ID_macro','joint'):.8f} | {mean(g,'val','ID_macro','joint'):.8f} | {mean(g,'test','ID_macro','joint'):.8f} | {mean(g,'test','OOD_macro','joint'):.8f} | {mean(g,'test','ID_macro','rotation_deg'):.6f} | {mean(g,'test','ID_macro','translation_m'):.6f} |")
    loss_table=[]
    for g in ['A','B','C']:loss_table.append(f"| {g} | {meanloss(g,'train','ID'):.8f} | {meanloss(g,'val','ID'):.8f} | {meanloss(g,'test','ID'):.8f} | {meanloss(g,'test','OOD'):.8f} |")
    pair_table=[];fullpairs=[]
    for r in pair['rows']:
        if r['metric']=='joint':
            pair_table.append(f"| {r['comparison']} | {r['split']} {r['scope']} | {100*r['gain_mean']:+.4f}% ± {100*r['gain_std']:.4f}% | {r['difference_mean']:+.8f} ± {r['difference_std']:.8f} |")
            fullpairs.append(f"| {r['comparison']} | {r['split']} {r['scope']} | {' / '.join(f'{100*x:+.4f}%' for x in r['paired_gains'])} |")
    mech_table=[]
    for r in outcome['mechanism']['rows']:
        if r['step'] in [0,600]:mech_table.append(f"| {r['seed']} | {r['step']} | {100*r['A_ML_mass_fraction']:.3f}% | {100*r['B_ML_mass_fraction']:.3f}% | {100*r['increase']:+.3f}pp | {100*r['A_residual_S_owner']:.3f}% / {100*r['B_residual_S_owner']:.3f}% | {100*r['A_ML_projection']:.3f}% / {100*r['B_ML_projection']:.3f}% |")
    weighttable=[]
    for r in weights['rows']:
        weighttable.append(f"| {r['seed']} | {' / '.join(str(int(x)) for x in r['counts'])} | {' / '.join(f'{x:.6f}' for x in r['G'])} | {' / '.join(f'{x:.6f}' for x in r['final_group_weights'])} | {r['G_max_min_ratio_before']:.4f} → {r['G_max_min_ratio_after']:.4f} | {r['global_effective_sample_size']:.2f} |")
    scaletable=[]
    for r in pair['per_scale_comparisons']:
        if r['comparison']=='B-A' and r['split'] in ['val','test'] and r['metric']=='joint':
            scaletable.append(f"| {r['split']} | {r['scope']} | {r['left_mean']:.7f} | {r['right_mean']:.7f} | {100*r['gain_mean']:+.3f}% | {' / '.join(f'{100*g:+.3f}%' for g in r['gains'])} |")
    tradetable=[]
    for r in outcome['component_regression_above5pct']:tradetable.append(f"| {r['comparison']} | {r['scope']} | {r['metric']} | {r['left_mean']:.6f} / {r['right_mean']:.6f} | {100*r['gain_mean']:+.3f}% |")
    costtable=[]
    for g in ['A','B','C']:
        c=cost[g];costtable.append(f"| {g} | {c['synchronized_optimizer_seconds']:.4f} | {c['comparable_wall_excluding_diagnostic_seconds']:.4f} | {c['training_wall_seconds']:.4f} | {c['diagnostics_callback_seconds']:.4f} | {c['peak_training_allocated_MiB']:.3f} / {c['peak_training_reserved_MiB']:.3f} | {c['inference_mean_us_per_pose']:.4f} |")
    baopt=cost['B']['synchronized_optimizer_seconds']/cost['A']['synchronized_optimizer_seconds']-1;bcopt=cost['B']['synchronized_optimizer_seconds']/cost['C']['synchronized_optimizer_seconds']-1
    totalwall=sum(c['training_wall_seconds']*3 for c in cost.values());selected=read(OUT/'selected_branch_diagnostics.json')['rows'];s_table=[]
    for seed in CFG['seeds']:
        for g in ['A','B']:
            r=next(r for r in selected if r['seed']==seed and r['model']==g and r['split']=='test' and r['scope']=='all')
            s_table.append(f"| {seed} | {g} | {r['residual_owners']['S']}/{r['n']} ({100*r['residual_owners']['S']/r['n']:.3f}%) | {100*r['shared_owners']['S']/r['n']:.3f}% | {100*r['projection_owners']['S']/r['n']:.3f}% | {100*r['loss_owners']['S']/r['n']:.3f}% |")
    repro=read(OUT/'historical_reproduction_comparison.json')['rows'];maxrepro=max(abs(r['ID_difference']) for r in repro)
    trans=cr('residual_group_transition.csv');transval=lambda init:[float(r['fraction']) for r in trans if r['model']=='B' and r['step']=='600' and r['frozen_initial_group']==init and r['current_residual_owner']=='S']
    Mmove=transval('M');Lmove=transval('L')
    text=f'''# MS-SE3-DeepLie Step 1C.2：残差尺度曝光干预

2026-11-27，Asia/Singapore。**已完成三个seed的A/B/C正式对照，并停止。结论：固定train-only梯度均衡显著改变初始曝光，但优势明显衰减，未改善自然分布整体任务误差。** 不宣告MS-SE3-DeepLie研究路线失败，也不把分支信号变化当作表示或泛化收益。

A=Original D，B=相同D+固定样本权重，C=原Single Nonlinear SPD。正式共9次×600=**5400步**，独立smoke27步，合计5427次更新。训练/权重/架构没有看test调参，所有种子、失败与不利结果保留。训练仅物理CUDA1，float64；GPU被其他用户后续占用后，最终评价和推理统一CPU，详情见第9节。没有RGB Encoder、3DGS、数据下载或自动下一阶段。

## 1. 实际历史审计与复用

读取Step1B/1B.1/1C/1C.1报告、损失/预测器/训练/评价源码、真实配置、三seed初始化/selected/final和中间checkpoint、train/val/test实际张量及batch索引。artifact_inventory.json保存实际路径、大小、SHA256、用途、可用性；不根据提示摘要编造seed或训练预算。

实际seed **6101/6102/6103**；600步，batch96；共同MLP24→32 SiLU→32 SiLU→6、2054参数。历史Adam：lr .002→.0002 cosine，betas(.9,.999)、eps1e-8、decay0、clip10。原选模在0及每50步自然val的三个真值运动组mean joint宏平均最小值、平局取早。A/B重新加载同一历史D initial_state，C加载对应历史control initial_state；三组初始张量完全相同，小批完全使用历史保存的batch_indices，未生成新数据。

旧D选模步为550/550/600；本次A/B/C各seed仍分别选550/550/600。A/C本次CUDA训练后CPU统一评价复现旧指标，ID最大差 **{maxrepro:.3g}**。所有组采用同CUDA设备/float64/Adam foreach=False，TF32关闭、确定性CUBLAS配置；不拿旧CPU结果代替本轮A/C对照。

本轮代码独立位于 `6dof/src/ms_se3_deeplie_step1c2/`，避免在冻结v1目录下新增改动。用户所列源码路径为建议，本轮实际路径在protocol_audit记录。输出全部在 `6dof/outputs/MS_SE3_DeepLie/step1C.2/`。历史全部只读。

## 2. 不变数学结构与样本尺度定义

xi=Log(H^-1 Hhat)=[omega(rad),v(m)]，D_M=diag(15deg×3,.2m×3)，qR=||omega/thetaM||²、qT=||v/dM||²。保持完整Exp/Log、V(omega)v与右乘校正；v不替换为世界坐标差或实际matrix平移t。

D采用冻结(a,b)_R=(1/3,3)、(a,b)_T=(1/4,4)，beta=(1,.5,.25)：

```text
g(q)=[a/(q+a), q(b-a)/((q+a)(q+b)), q/(q+b)]
F(q)=[a log1p(q/a), b log1p(q/b)-a log1p(q/a), q-b log1p(q/b)]
L_D=sum_modal sum_k beta_k F_k(q_modal)
grad L_k=sum_modal beta_k g_k grad q
```

原稳定近零级数不变。C同历史六维单径向pseudo-Huber `2Q/(sqrt(1+Q/delta²)+1)`，Q=qR+qT，delta²=.8960914078850615；不改原点/参考梯度标定，不弱化control。W=I及beta冻结，聚合无参数，S/M/L没有独立encoder或训练参数。

D是重叠平滑导数分区，没有已有互斥样本箱。因此先在任何smoke/formal前写入并SHA锁定residual_grouping_protocol.md：**用初始化D在训练集的归一化残差梯度范数argmax确定固定样本组**，平局顺序S/M/L，不改物理尺度或边界。此规则直接复用Step1C.1的所有权定义；不是用真值small/medium/large标签替代残差分组，也不依赖val/OOD标签。后续不会动态改组。

报告三种不同分组：固定初始化样本组、当前残差分支所有权、自然真值运动评价组。命名都用S/M/L时必须注明口径。正标量样本权重在固定参数下同时乘所有分支，**不能直接改变单个样本内部梯度比例或argmax**；它改变的是训练总体曝光。

## 3. 初始梯度与固定权重设计

仅train.pt和历史D初始化进入prepare.py。对每例真实共享2054参数计算g_i=∇sum L_ik，按固定组G_k=sum||g_i||、平均G_k/N_k、组梯度投影另报；三个loss分支的梯度也独立计算，不把样本组梯度质量当同名分支梯度质量。精确MLP反向公式对独立autograd核验，完整残差、逐例梯度norm/投影和训练组计数保存在initial_residual_exposure.*、initial_sample_exposure.csv和initial_diagnostics/。

raw_k=(sumG/(3*(G_k+epsilon)))^gamma，gamma固定.5，epsilon=1e-12*max(sumG,1)。下界1/3、上界3、max/min<=9。记录raw、直接clip，然后通过单一正标量c二分求解mean_i clip(c raw_group,1/3,3)=1，避免clip再除均值导致越界。若组N<16或G_k<=1e-10 sumG则固定1并标记；本轮三个组均无需该保护。ESS>=.5N；组内常数权重ESS=N_k。

| seed | 初始化样本数 S/M/L | G_k S/M/L | 最终固定权重 S/M/L | G最大/最小比：前→后 | ESS/3072 |
|---|---:|---:|---:|---:|---:|
{chr(10).join(weighttable)}

均值误差<1e-12，所有权重/比值/ESS通过。约93.46%样本固定为S；M=134、L=67。sqrt设计将梯度质量比从约6降至约2.44，**未制造精确均衡**。权重无超参搜索，未改gamma/阈值，全部预训练冻结。权重设计CPU耗时 **{initial['preprocessing_CPU_seconds']:.3f}s**（包括资产审计、三个初始化全量梯度），不可隐去；artifact审计与权重计算共用此阶段计时，未伪称纯权重算子耗时。

![初始化曝光变化](figures/03_before_after_fixed_weights.png)

## 4. 公平训练、smoke与中间记录

A/B/C同历史初始张量、数据和batch、优化器/计划、600步/96。A/C全1权重，B优化`mean(w_i L_i)`，不做minibatch权重归一化；只有B训练loss样本权重不同。验证/test/OOD均自然无权重，用原独立几何指标选模/比较，loss绝对值不跨损失族排名。

smoke每seed每组3步，独立保存，正式重新载入历史初始化。检查A/B前向/参数/顺序一致、均值与谱约束、权重训练专属、加权有限差分、2054参数、CPU/CUDA前向一致、真实共享梯度、checkpoint roundtrip、SE3小角/近pi/矩阵exp/inverse；smoke通过，GPU群运算最大误差 **{smoke['GPU_SE3_group_max_error']:.3g}**。不使用test/OOD数据进行smoke或权重计算。

固定运行顺序6101 A/B/C；6102 B/C/A；6103 C/A/B。0/60/150/300/450/600进行全train分支/样本组梯度回调，记录loss、真值组几何、weighted/unweighted质量、均值梯度norm/投影/cos/R、时间。保存这些阶段完整state+Adam（0为无更新初始化）及原100步间隔checkpoint。额外诊断不增加优化器步数，不在60/150/450新增选模候选。每步保存自然batch loss、实际目标loss、lr、梯度、clip、内存与时间。

pretraining_design_lock和source_lock均在正式训练前固定；selected锁在全部9次训练后。final_validation从保存预测独立重算全部几何和自然loss、初始化/末期梯度与选模，全部通过。

## 5. 机制：初始改变强，末期保留微弱

下表质量份额指sum_i||∇theta L_ik||占比，B包含固定w_i；均值梯度投影是先跨样本求和后与总梯度点积，口径不同。

| seed | step | A M+L质量份额 | B M+L质量份额 | B−A | 当前训练残差S主导 A/B | 均值梯度M+L投影 A/B |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(mech_table)}

初始化M/L质量提高约11.5个百分点，确实改变信号；末步只提高1.20–1.67个百分点，三个seed都低于预设“末步>=2个百分点”。即 **方向上仍有小幅提高，但没有达到预定持续机制标准**，不能写成“完全没变化”。均值梯度投影/份额也并非所有seed同向改善，例如6101末期M/L投影低于A。

固定初始M组到B末期转为S残差所有权的比例为 {', '.join(f'{100*x:.2f}%' for x in Mmove)}；初始L组约 {', '.join(f'{100*x:.2f}%' for x in Lmove)}。权重仍绑定原样本，但其误差已多进入S区，**固定样本组并不等于持续激发同名分支**。这是有记录支持的机制关联，不是唯一因果；初始大残差也可能含较难预测的噪声，本轮没有按噪声原因分离做干预。

所选模型在自然test上的S占比（完整1920例，无阈值argmax）：

| seed | 模型 | 残差梯度S主导 | 共享参数norm S主导 | 共享投影S最大 | loss S最大 |
|---|---|---:|---:|---:|---:|
{chr(10).join(s_table)}

S大范围主导仍存在。branch_contribution_curves.csv区分实际加权与未加权质量、均值norm/投影/cos/R；C只有一个真实loss项，其三分支指标标记unavailable，按固定样本组总梯度则仍可比较。正权重未增加损失参数或位姿信息。

![真实分支信号](figures/02_branch_exposure_evolution.png)

## 6. 表示/数学响应检查

原467个探针完全复用，独立核对D值和梯度，最大误差 **{max(r['maximum_historical_value_gradient_error'] for r in preserve['rows']):.3g}**。所有A/B所选模型的尺度buffer相同，W/权重不学习，固定D多尺度loss响应完整保留。权重不会修改SE3生成元、群动作或loss积分定义。

这验证“原固定响应没丢”，不表示训练后B增加了新的多尺度表示信息或获得群等变预测网络。D仍是一个共享预测器上的固定分离模态多转折惩罚；保持数学响应不等于提升任务误差。

## 7. 自然分布任务表现

所有指标无训练权重。joint=sqrt((SO3 angle_rad/radians15)²+(||t_hat−t_true||/.2)²)，旋转degree、平移meter分列；ID宏平均small/medium/large，OOD沿用包括boundary的七个组。

| 模型 | train ID joint | val ID joint | test ID joint | test OOD joint | test ID旋转deg | test ID平移m |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(metric_table)}

自然loss单列；A/B可比，C非线性不同不得按绝对数值判断性能：

| 模型 | train ID自然loss | val ID自然loss | test ID自然loss | test OOD自然loss |
|---|---:|---:|---:|---:|
{chr(10).join(loss_table)}

| 配对 | 范围 | 配对收益均值±sample std | 左减右误差均值±sample std |
|---|---|---:|---:|
{chr(10).join(pair_table)}

正收益=左模型更好。三个seed共用历史数据实现，这些是初始化/小批随机性的配对重复，不是三个独立数据总体。仅描述mean/std，不作显著性结论。历史测试集已在前两阶段看过，不能宣称这是全新盲测；本阶段仍未用其标签决定权重或选模型。

B相对A验证集平均−1.349%、ID测试−.829%、OOD−.432%；B相对C验证−1.495%、ID−.891%、OOD−.560%。B的val和ID三个seed都退化，OOD仅6101改善，另外两个退化。**B既未优于A，也未优于C，更未通过预设自然val/OOD每seed同向且平均>=1%的任务标准。**

![自然ID/OOD比较](figures/05_ID_OOD_comparison.png)

## 8. 逐尺度结果、代价与负例

| split | 真值运动组 | B mean joint | A mean joint | B-A配对收益 | seed6101/6102/6103收益 |
|---|---|---:|---:|---:|---:|
{chr(10).join(scaletable)}

验证small和medium有约3.12%、.98%的mean joint改善，large约−3.13%。因此**不是牺牲S换M/L**；当前更像small/medium改善但large及部分耦合退化，不能把样本初始M/L权重理解成真值large运动专门化。旋转和平移的mean/median/P90/P95及有效样本数见per_scale_metrics.csv，所有组均保留，无只挑有利子组。

以下分量跨seed平均退化超过预设5%阈值（收益负值）：

| 配对 | 运动组 | 分量 | 左/右均值 | 左配对收益 |
|---|---|---|---:|---:|
{chr(10).join(tradetable)}

failure_cases.json保留B-A、B-C joint差最大/最小各10例和各seed具体误差，全量预测/真值/误差CSV/PT同时保存。不删除失利seed或遮蔽OOD外推/混合模态代价；没有因初步负结果调整权重/边界/预算。

## 9. 设备、时间与计算成本

运行前物理CUDA1为RTX4090D、约40MiB、0%利用率、无计算进程。每个独立smoke/formal进程启动前复核同卡占用，唯一可见CUDA物理1，未终止其他进程。九次训练全部完成后，发现物理1已有另一用户计算进程；于是停止所有新的CUDA工作，**全部最终评价及推理计时统一CPU两线程float64**。没有占用其他GPU。evaluation_device_amendment明确保存这一测量环境变化，不涉及训练、权重、选模或指标修改。启动前检查和末次观察不是连续进程监控，不能声称已证明每个毫秒无其他用户任务。

| 模型 | GPU同步optimizer总秒/次 | wall去诊断回调秒/次 | 完整wall秒/次 | 诊断回调秒/次 | training peak allocated/reserved MiB | CPU推理us/pose |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(costtable)}

上述均三seed均值；每次600步。B相对A的同步optimizer成本 **{100*baopt:+.2f}%**，相对C **{100*bcopt:+.2f}%**；系统/内核调度噪声可能影响小差异，不解释为严格复杂度比。完整wall包括重型全train autograd诊断：D有三项、C一项，因此不能以其wall差直接声称训练算法多出同等成本；回调和验证/序列化开销已分列，权重预处理约{initial['preprocessing_CPU_seconds']:.3f}s另计。本轮总formal wall（含诊断）约{totalwall:.2f}s。

各组2054参数，MLP1984 MAC/pose。峰值显存来自每个训练step的torch实测allocated/reserved（reserved可能包含之前诊断缓存），不是整个GPU所有进程占用。推理batch256、5次热身后30次CPU前向计时；loss不参与预测，结构性推理路径相同。GPU推理耗时**unavailable**，不在他人GPU上补测，也不把CPU推理和GPU训练step直接比较。可靠全前向FLOPs未新增测量，不用不完整计数冒充总FLOPs。

![计算成本](figures/07_training_costs.png)

## 10. 三层判断与14问

- **机制有效性**：初始化有效；末期仍小幅增加但低于预设持续阈值，均值投影不一致。不能称持续均衡成功。
- **表示有效性**：原固定多尺度loss响应保留，无新增表示信息证据。
- **任务有效性**：自然整体val/ID/OOD未改善，存在运动组分量代价；不通过。

1. S主导改变了吗？只略降，未根本改变；固定权重不直接改同参数单例argmax。
2. M/L参与提高吗？初始化质量约+11.5pp，证据明确。
3. 持续到末期吗？方向上仍+1.2–1.7pp，但未通过预设>=2pp，均值梯度投影非一致。
4. M/L验证误差改善吗？真值medium约+.98%，large约−3.13%，不同时改善。
5. 整体ID改善吗？val和test均退化。
6. OOD改善吗？平均退化，1seed好2seed差。
7. B优于原D吗？没有自然整体收益证据。
8. B优于单非线性SPD吗？没有。
9. seed一致吗？val/ID失利一致；OOD方向不一致，全部保留。
10. 牺牲S换M/L吗？本轮相反，small有改善而large/部分耦合退化。
11. 成本增加多少？同步训练B-A约{100*baopt:+.2f}%，B-C约{100*bcopt:+.2f}%；额外权重预处理单列，回调开销单列。
12. 固定权重值得保留吗？作为可复现负结果/研究对照保留，不作为默认训练策略。
13. D继续作主模型吗？目前优先C作为简洁主基线，D保留研究候选；不否定整个路线。
14. 下一步改哪里？先检验“固定初始样本组与后续当前残差脱钩”的训练机制假设，不立刻增网络容量；动态曝光/聚合阈值任何变更都需另行预注册授权。

## 11. 后续可验证建议（未执行）

最小下一设计应先在训练集可观测信息上明确动态残差曝光的目标与成本上限，再决定是否引入动态权重。可预注册同数据/初始化/预算的固定权重和更新残差标签权重对照，必须保持权重clip/均值/ESS约束、不接触val/OOD权重、不因难样本提高而牺牲噪声鲁棒性。先验证末期M/L真实梯度及投影持续变化，再看自然几何，不以更均衡当成功。

这是候选而非已证明补救；动态权重会改变优化目标并引入反馈，其公平基线也需明确。若要判断权重是否只是强调异常噪声，应先独立预注册噪声条件分层与同尾部控制，而不是为D叠加复杂模块。当前不改聚合、不加encoder、不开放SPD。若未来依然无收益，保留C为主干，不为维护D持续增复杂度。

## 12. 实现问题、完整保护与交付

开发中一次prepare早于异步历史保护结束，入口在缺少precheck时立即失败，未读训练数据、未更新参数；原console和说明保存在development，保护通过后重新执行。一处派生CSV的ID test loss曾取all-test mean；精确分组JSON和全部几何本来正确，交付时改为已保存的ID自然loss，旧CSV及逐项更正保留；没有重训/调参/改选模/改预测。报告首轮将Markdown协议误作JSON读取，在输出报告前失败；修正读取后重新生成，原traceback保留，未影响数值结果。设备评价切CPU的原因和影响如第9节。以上均不隐去。

历史SHA256/size/mtime_ns及符号链接最终复核**通过**：共 **{protection['protected_file_count']:,}** 文件，原40,919及全部Step1C/1C.1均未改，历史新增/删除/修改为0。新checkpoint不覆盖历史。配置/权重/源码锁、batch及初始tensor、5400+27步、所有自然指标及末期梯度重算通过。所有图只用真实存储数据。

交付18项必需文件完整，另有原始逐样本梯度、残差迁移表、全部checkpoint/optimizer、选择锁、自然逐样本预测/误差、配对统计、双向失败、8组PNG/PDF图与设备/开发说明。核心索引：

- artifact_inventory.json、initialization_manifest.json、protocol_audit.json：实际历史及公平性。
- initial_residual_exposure.*、balancing_weight_design.json、balancing_weight_audit.json、weights/：train-only冻结设计。
- smoke_test_report.json、formal/、training_summary.json：27 smoke与5400正式训练分开。
- branch_contribution_curves.csv、sample_group_exposure_curves.csv、mechanism_paired_changes.csv：分支/样本组不同口径。
- per_scale_metrics.csv、paired_seed_comparison.csv、ID_OOD_comparison.csv、selected_evaluation_summary.json：统一自然几何/loss。
- evaluation/、failure_cases.json：全部预测、双向差案例。
- runtime_comparison.csv、checkpoint_manifest.json、final_validation.json、protection_verification.json：效率/存储/检查。

**本阶段完成后停止，不启动Step1D/1E、RGB Encoder或3DGS，不自动执行下一实验。**

## 附录：三个seed完整joint配对收益

顺序6101 / 6102 / 6103，正数为左模型更好。

| 配对 | 范围 | 逐seed相对收益 |
|---|---|---:|
{chr(10).join(fullpairs)}
'''
    with (OUT/'step1C2_report.md').open('x') as f:f.write(text)
    write('summary.json',dict(date='2026-11-27',status='complete_and_stopped',classification=outcome['classification'],
        formal_steps=5400,smoke_steps=27,seed_ids=CFG['seeds'],groups={'A':'original D','B':'same D fixed train-only weights','C':'historical nonlinear SPD'},
        mechanism=outcome['mechanism'],fixed_response_preserved=True,task=outcome['task'],
        overall_geometric_means={g:{split+'_'+scope:mean(g,split,scope,'joint') for split,scope in [('train','ID_macro'),('val','ID_macro'),('test','ID_macro'),('test','OOD_macro')]} for g in ['A','B','C']},
        paired_joint_statistics=[r for r in pair['rows'] if r['metric']=='joint'],component_regression_above5pct=outcome['component_regression_above5pct'],
        costs=cost,optimizer_cost_increase_B_A=baopt,optimizer_cost_increase_B_C=bcopt,
        train_device='physical CUDA1',final_evaluation_device='CPU; CUDA1 occupied after all runs',GPU_inference='unavailable',
        weights_train_only_frozen=True,no_test_weight_tuning=True,validation_selection_only=True,protection_passed=True,protected_files=protection['protected_file_count'],
        recommendation='Keep single nonlinear SPD as current baseline; preserve D and fixed-balancing negative results. Further dynamic residual exposure requires a separate preregistered authorization; no automatic extension.',
        no_new_architecture_or_next_stage=True,report_sha256=sha(OUT/'step1C2_report.md')))
    print('REPORT_COMPLETE',len(text),flush=True)
if __name__=='__main__':main()
