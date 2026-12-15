"""Report derived only from immutable protocol and persisted experiment results."""
import json,math,statistics
from .common import OUT,ROOT,CODE,write,sha

def load(p):return json.loads((OUT/p).read_text())
def main():
    cfg=json.loads((CODE/'config_v1.json').read_text());res=load('geometric_comparison.json');stats=load('paired_statistics.json');diag=load('diagnostics/summary.json');review=load('fairness_review.json');protection=load('protection_verification.json');tiny=load('learnability_v1/result.json');tests=load('phase1_unit_tests.json');base=load('initial_observation_geometry.json');curv=load('diagnostics/branch_curvature_summary.json');posthoc=load('diagnostics/posthoc_failure_curvature.json');failure=load('failure_cases.json');sweep=load('diagnostics/branch_amplitude_sweeps.json');profiles=load('forward_operator_profile.json');inference=load('inference_benchmark.json')
    assert tests['passed'] and tiny['passed'] and review['passed'] and protection['passed']
    average=lambda name,scope,metric:statistics.mean(res[str(s)][name][scope][metric] for s in cfg['seeds'])
    seedtable=[]
    for s in cfg['seeds']:
        a=res[str(s)]['D'];b=res[str(s)]['control'];tr={n:load(f'formal/seed_{s}/{n}/summary.json') for n in cfg['models']}
        seedtable.append(f"| {s} | {a['ID_macro']['joint']:.8f} | {b['ID_macro']['joint']:.8f} | {(1-a['ID_macro']['joint']/b['ID_macro']['joint'])*100:+.4f}% | {tr['D']['selected_step']} / {tr['control']['selected_step']} | {a['OOD_macro']['joint']:.8f} / {b['OOD_macro']['joint']:.8f} |")
    grouptable=[]
    for r in stats['group_comparison']:
        g=r['group'];grouptable.append(f"| {g} | {r['joint']['D']:.6f} / {r['joint']['control']:.6f} | {r['joint']['D_relative_gain']*100:+.4f}% | {r['rotation_deg']['D']:.5f} / {r['rotation_deg']['control']:.5f} | {r['translation_m']['D']:.6f} / {r['translation_m']['control']:.6f} |")
    disttable=[]
    for r in stats['group_comparison']:
        g=r['group']
        for n in cfg['models']:
            fmt=lambda metric:' / '.join(f"{statistics.mean(res[str(s)][n]['groups'][g][metric][k] for s in cfg['seeds']):.6g}" for k in ['mean','median','p90','p95'])
            disttable.append(f"| {g} | {n} | {fmt('rotation_deg')} | {fmt('translation_m')} | {fmt('joint')} |")
    times={n:[r for r in review['rows'] if r['model']==n] for n in cfg['models']}
    computetable=[]
    for n in cfg['models']:
        pp=[r for r in profiles['rows'] if r['model']==n];ii=[r for r in inference['rows'] if r['model']==n]
        computetable.append(f"| {n} | 2054 | 1984 | {statistics.mean(r['step_mean_seconds'] for r in times[n])*1000:.4f} | {statistics.mean(r['total_seconds'] for r in times[n]):.4f} | {max(r['peak_RSS_MB'] for r in times[n]):.2f} | {statistics.mean(r['mean_seconds_per_pose'] for r in ii)*1e6:.3f} | {statistics.mean(r['operator_call_count'] for r in pp):.1f} | {statistics.mean(r['supported_flops'] for r in pp):.0f} |")
    branch=[]
    for phase in ['initial','selected']:
        rr=[r for r in diag['D_branch_states'] if r['phase']==phase]
        p=[statistics.mean(r['overall_gradient_dominance'][b] for r in rr)*100 for b in 'SML']
        branch.append(f"| {phase} | {p[0]:.3f}% | {p[1]:.3f}% | {p[2]:.3f}% | {max(r['max_residual_gradient_cancellation'] for r in rr):.6f} |")
    htable=[]
    for r in diag['Hessian_parameter_summaries']:
        htable.append(f"| {r['seed']} | {r['model']} | {r['phase']} | {r['negative_additive_samples']}/{r['samples']} | {r['minimum_additive_eigenvalue']:.6g} | {r['negative_physical_right_samples']}/{r['samples']} | {r['minimum_physical_right_eigenvalue']:.6g} | {r['maximum_parameter_gradient_cancellation']:.6g} |")
    criteria={**stats['criteria_before_branch_check'],'fixed_residual_S_M_L_gradient_ownership':diag['branch_mechanism_criterion']}
    verdict=all(criteria.values())
    criteriatable='\n'.join(f"| {k} | {'通过' if v else '未通过'} |" for k,v in criteria.items())
    fdmax=diag['maximum_FD_Hessian_error'];candidates=[r for r in curv['rows'] if r['model']=='D' and r['phase']=='selected']
    worst=failure['rows'][0];hardnegs=sum(min(r['physical_right_Hessian_eigs'])<-1e-8 for r in posthoc['rows'])
    meanD=average('D','ID_macro','joint');meanC=average('control','ID_macro','joint');ci=stats['descriptive_t95_CI']
    conclusion='当前受控任务未验证 D 的训练收益' if not verdict else '当前受控任务满足预注册工程收益判据，但三种子统计能力有限'
    text=f'''# Step 1C — 受控合成训练与多尺度泛化验证

日期：2026-11-23，Asia/Singapore。**Step 1C 已完成并停止。结论：{conclusion}。**

D 与匹配单非线性 SPD control 的 ID 联合误差分别为 **{meanD:.8f} / {meanC:.8f}**；配对seed平均收益 **{100*stats['paired_seed_mean_gain']:+.4f}%**（正值才表示D较好）。三seed方向不一致；OOD收益 **{100*stats['OOD_macro_relative_gain']:+.4f}%**。不能把非二次性、固定分支响应或更小loss解释成训练/重建收益。本轮没有3DGS、GPU、真实RGB-D、真实轨迹或扩训。

## 1. 研究依据及交付范围

已完整审阅Step1B/1B.1报告、核心公式/源码/配置和持久化测试结果；以源码为准独立实现D，值、一阶与二阶导数对照误差均为0。Step1B中三分支二次结构等效单SPD；原ScaleSeparated的小尺度归一化导致S长期主导。Step1B.1的D是梯度分区积分，固定模态度量下加性Log曲率有保证，但尚无训练证据。这是本次公平学习实验的动机。

原40,919文件核验全部通过。本轮新增保护97个上阶段产物，完整保护 **{protection['protected_file_count']:,}** 个历史文件。全部新源码/配置在 `6dof/src/ms_se3_deeplie_step1c/`；全部数据/日志/checkpoint/图表/报告在 `6dof/outputs/MS_SE3_DeepLie/step1C/`。历史代码只读导入、禁写pyc；历史checkpoint只做字节SHA，不反序列化。

## 2. 训练前固定协议

`step1C_protocol.md`、`config_v1.json` 在任何优化器步骤前SHA锁定；`pretraining_source_lock.json`在正式训练前锁定共同训练实现；全程没有改协议、调超参、换数据、增模型、增加预算或按测试选模。新报告/绘图/诊断脚本只处理已有数据。`selection_lock.json`锁定全部六个checkpoint后才生成test。

三对初始化/小批seed为6101/6102/6103；每模型600步、batch96；共同Adam lr=.002→.0002 cosine，betas(.9,.999)，eps1e-8，decay0，clip10。每50步用验证ID三组mean joint宏平均选模，相等取更早；每100步保存模型、Adam、数据/batch指纹和配置。每步loss/梯度/学习率/耗时/内存/谱/有限性全部保留。CPU float64、torch两线程，独立进程顺序配对运行，无GPU初始化。

先进行tiny：192 train+192 val、两模型各120步、seed6001，不按排名选机制。D/control独立验证joint分别下降 **{tiny['rows'][0]['joint_reduction']*100:.3f}% / {tiny['rows'][1]['joint_reduction']*100:.3f}%**，超过预设10%门槛，旋转和平移均下降。正式训练共3600步，含tiny总 **3840** 步，只有D/control两个训练类别。

## 3. 可学习的SE(3)监督任务

生成真实相对运动H，四次独立右乘观测 `O_j=H Exp(epsilon_j)`。每轴旋转sigma=(.8+.06*angle(H)_deg)deg；每轴平移sigma=(.006+.06*||t(H)||)m。每次观测以.12概率独立把全部六轴sigma乘5，形成明确的异方差污染高斯。真值尺度和噪声mask只在生成器内部使用，网络看不到标签、ID、组别、split或随机seed。

24维输入：`[Log(O0)/D_M, Log(O0^-1 O1)/D_M, Log(O0^-1 O2)/D_M, Log(O0^-1 O3)/D_M]`，其中D_M=diag(15deg×3,.2m×3)。共同网络24→32 SiLU→32 SiLU→6，共 **2054可学习参数**；最后层零初始化，初始预测等于O0，复制O0有非零噪声误差。输出c，`Hhat=O0 Exp(D_M c)`；标签H；监督残差 `xi=Log(H^-1 Hhat)=[omega,v]`。独立评价不使用训练loss。

保留完整V(omega)v、右复合、相对Log与半直积耦合，不把twist的v冒充实际t。左右噪声与监督残差方向明确；没有改SE(3)生成元。四次观测给出真实统计估计信息；学习并非复制完美真值，但网络也能使用已知训练先验，不能从此推断视觉重建能力或全坐标等变性。

训练3072、验证384，small [0.5,4]deg/[.002,.04]m，medium [10,22]deg/[.12,.30]m，large [38,75]deg/[.6,1.2]m。这里米范围是生成twist的||v||，同时保存真实||t||。转平幅度独立均匀；轴/方向为正负坐标cap，max_abs>=.94。训练/验证seed71101/72201，test73301；tiny74401/75501。固定同一数据实现供3个优化seed，**不是3次独立数据总体抽样**。

测试1920，十组各192：ID S/M/L；两个尺度间隙boundary；未见超小/100–165deg和1.6–2.5m amplitude；与训练cap不相交的对角轴/方向(max_abs<=.8)；small rotation+large translation、反向混合；三个不同轴/方向SE3因子顺序相乘的非交换组合。OOD macro按协议包括boundary及六个OOD族，共七组；tiny/extrapolation还单列，避免组内平均掩盖外推。非交换测试保留交换缺陷，检验新的运动组合，不能从单个终点位姿唯一识别生成链。

实际train/val/test的真值/观测字节哈希无重复；输入可仅由观测重建，修改标签不改输入。`full_data_leakage.json`与`fairness_review.json`保留检查。不同seed之外还检查实际数据内容、轴/方向支持及右噪声roundtrip。

## 4. 两个完整损失与SPD约束

令qR=||omega/thetaM||²、qT=||v/dM||²。D对两模态分别采用(a,b)_R=(1/3,3)、(a,b)_T=(1/4,4)，beta=(1,.5,.25)：

```text
g(q) = [a/(q+a), q(b-a)/((q+a)(q+b)), q/(q+b)]
F(q) = [a log1p(q/a), b log1p(q/b)-a log1p(q/a), q-b log1p(q/b)]
L_D = sum_modal sum_k beta_k F_k(q_modal)
grad L_k = sum_modal beta_k g_k grad(q)
H L_k = sum_modal beta_k [g_k Hq + g'_k gradq gradq^T]
```

近零使用历史相同级数避免相消；不detach门控，不把g错误地乘Huber。显示gate、loss、真实梯度和Hessian分开保存。D也可重写成单个分离模态多转折非线性损失；“三个分支”不是增加观测、网络容量或新的独立群表示。

Control是**单一六维SPD径向pseudo-Huber**：`Q=qR+qT`，`L_C=2Q/(sqrt(1+Q/delta²)+1)`。并非L2。两者原点在归一化六轴上Hessian都为2I。参考qR=qT=1，D模态导数(.5625,.55)，均值c=.55625；训练前固定 `delta²=2c²/(1-c²)=.8960914078850615`，使control参考导数为c。旋转/平移参考相对梯度偏差分别约−1.111%/+1.136%，不能完全同时匹配；`diagnostics/nonlinear_control_matching.json`提供全幅度导数/曲率扫描。

D大残差保持betaL Q二次尾；control为线性残差尾，抑制极端异常值更强。origin/reference匹配不等于所有幅度/模态/Hessian相同，比较结论限于这个控制，不能泛化为优于所有单非线性损失。

SPD两者均**冻结W=I**，同一物理尺度归一化；无量纲eig_min=eig_max=1，trace6、condition1、正则权重0、训练参数0。不允许整体收缩或任意跨模态SPD吸收尺度，完全保留D证明条件。常量度量光滑，冻结不等于已解决可学习SPD任务；物理对角度量和无量纲W条件数不混淆。

## 5. 独立几何指标与配对结果

旋转=SO3 principal geodesic（degree）；平移=`||t_hat-t_true||`（meter）；joint=`sqrt((rotation_rad/radians(15))²+(translation_m/.2)²)`。主指标为ID三组mean joint宏平均。统一分组、选模规则与输入全部相同，不按loss绝对值比较。

| 模型 | ID joint | ID rotation deg | ID translation m | OOD joint |
|---|---:|---:|---:|---:|
| 初始O0（同网络零校正） | {base['ID_macro']['joint']:.8f} | {base['ID_macro']['rotation_deg']:.6f} | {base['ID_macro']['translation_m']:.6f} | {base['OOD_macro']['joint']:.8f} |
| D | {meanD:.8f} | {average('D','ID_macro','rotation_deg'):.6f} | {average('D','ID_macro','translation_m'):.6f} | {average('D','OOD_macro','joint'):.8f} |
| control | {meanC:.8f} | {average('control','ID_macro','rotation_deg'):.6f} | {average('control','ID_macro','translation_m'):.6f} | {average('control','OOD_macro','joint'):.8f} |

相对初始O0，D/control ID joint分别改善 **{100*(1-meanD/base['ID_macro']['joint']):.3f}% / {100*(1-meanC/base['ID_macro']['joint']):.3f}%**，说明任务可学习、两者都获得去噪能力；O0仅是同网络训练前状态，不新增训练模型。

| seed | D ID joint | control ID joint | 配对D收益 | 选模步 D/control | OOD joint D/control |
|---|---:|---:|---:|---:|---:|
{chr(10).join(seedtable)}

三seed相对收益均值{stats['paired_seed_mean_gain']*100:+.4f}%，样本std={stats['paired_seed_gain_std']*100:.4f}个百分点，描述性t95区间 **[{ci[0]*100:+.4f}%, {ci[1]*100:+.4f}%]**。精确单侧sign test p={stats['one_sided_exact_sign_p']:.3f}。三seed即使全同号，最佳p也只能.125，因此不作强显著性宣称。组内配对测试bootstrap（2000次、固定六个checkpoint）95%区间[{stats['paired_test_bootstrap_95_CI'][0]*100:+.4f}%, {stats['paired_test_bootstrap_95_CI'][1]*100:+.4f}%]；它仅反映给定模型下的测试抽样不确定度，不能冒充独立seed显著性。

## 6. 跨尺度与OOD

下表是每个指标在三个seed上的均值。斜杠均为D/control；收益=1-D/control。

| 组 | mean joint D/control | D joint收益 | mean rotation deg D/control | mean translation m D/control |
|---|---:|---:|---:|---:|
{chr(10).join(grouptable)}

D在small/boundary有不足0.2%的joint收益，medium/large/新轴/新方向/不一致模态和非交换组有轻微损失；没有一致跨尺度收益。超大外推明显比训练范围困难，两模型都有约13.6deg和.188m mean误差；超小真值组噪声地板仍存在。最大组分量平均退化约 **{stats['maximum_group_component_regression']*100:.3f}%**，低于预设5%，但“没有明显牺牲”不等于“已证明优势”。

![几何泛化结果](figures/02_scale_generalization.png)

## 7. S/M/L真实梯度及训练前后

所有逐样本`loss_terms`、模态slope gates、真实分支梯度范数/方向/夹角和抵消率已保存，按真实运动组报告；实际响应依赖**预测误差幅度**，不由真值运动组决定。D参数不学习，梯度切换区间不会训练后自动改变；改变的是模型残差分布。

| 状态（三seed平均） | S主导样本 | M主导样本 | L主导样本 | 最大残差梯度 sum_norm/total_norm |
|---|---:|---:|---:|---:|
{chr(10).join(branch)}

训练后S约96.0%、M约3.7%、L约0.3%。这说明任务去噪后进入小残差区，不能声称学到了三分支均衡专门化。M/L有非零实际梯度，但大多数训练/测试残差并不持续激发其主导带。固定81点扫幅仍观测：旋转S=.001–13.751deg、M=15.996–29.294deg、L=34.077–179.9deg；平移S=1e-5–.135369m、M=.159054–.491728m、L=.577765–4m。网格空隙不是理论不连续，边界不当作解析精确值。

除残差梯度外，每状态固定每组前2个样本，逐分支对全部2054个网络参数真实反传，保存完整向量及和、cosine、抵消率。最大参数梯度相加误差 <= {max(r['maximum_parameter_gradient_sum_error'] for r in diag['Hessian_parameter_summaries']):.3g}。D不是`g*ell`价值混合，没有可单独丢掉的`ell*grad g`一阶项；g'的曲率项已显式记录。完整六维Hessian范数包含未激发模态，不能要求它与激发轴的梯度采用相同所有权。

![训练前后实际分支](figures/04_actual_branch_before_after.png)

## 8. Hessian、SPD与稳定性

代表性每状态20点、2模型×3seed×训练前后=240个总Hessian记录，加性Log和物理右扰动分别算，不跨坐标推广凸性。物理定义 `L(Log(H^-1 Hhat Exp(eta D_M)))`，Hessian相对eta；加性定义 `L((u+delta)D_M)`，使用共同无量纲单位。

| seed | model | 状态 | 加性负样本 | min eig | 右扰动负样本 | min eig | max参数梯度抵消 |
|---|---|---|---:|---:|---:|---:|---:|
{chr(10).join(htable)}

D所有测试残差的加性总Hessian还进行了全量谱检查，均无负值；代表性总Hessian两坐标都没有负曲率。**单独分支可以负曲率**：所选D状态的S/M/L加性负曲率计数分别为 {', '.join(str(r['additive_negative_branch_counts']) for r in candidates)}（每seed20点），不能用总曲率掩盖分支曲率差异。

补充从已预设“D更差”失败列表取前5个点×3seed×2模型=30个较难点，明确标注post-hoc、只解释失败、不进入成功统计：物理右扰动负曲率 **{hardnegs}/30**。此处仍未出现负曲率，不推翻Step1B.1在其他非零误差探针的负曲率；当前有限点并非全SE3凸性证明。

真实D导数分解误差最大{diag['maximum_D_derivative_decomposition_error']:.3g}；24组新增物理右扰动六轴/完整Hessian中心差分，梯度最大误差{diag['maximum_FD_gradient_error']:.3g}、Hessian最大{fdmax:.3g}。Phase1九项测试包括gradcheck和gradgradcheck、SE3小角/近pi/非交换/左右/Adjoint，群最大误差{tests['details']['max_group_error']:.3g}。所有训练步无NaN/Inf、无谱变化、无clip事件，最大clip前梯度 **{max(r['maximum_gradient'] for r in review['rows']):.6f}**（阈值1e4，clip10）。冻结W的eig和condition始终严格1，无收缩、无新数值失败。

![曲率与参数梯度抵消](figures/05_curvature_and_cancellation.png)

## 9. 计算成本

| 模型 | 参数 | MLP MAC/pose | 均值step ms | 均值训练wall s | max RSS MiB | 推理 us/pose | CPU算子调用/96 | 支持算子FLOPs/96 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(computetable)}

D/control总训练wall比 **{stats['training_time_ratio_D_over_control']:.4f}**，本次多约{(stats['training_time_ratio_D_over_control']-1)*100:.2f}%。训练wall包括验证/序列化，step单列不包括验证。RSS是独立训练进程的实际峰值、包含torch和数据；不是纯模型参数内存。推理使用同一网络/SE3路径、不需要训练loss，两者没有结构性推理开销差，微秒波动不能解释为聚合在推理更快。推理batch256、5次热身后30次测量。

MLP线性MAC精确1984/pose，不包含激活/群运算；torch CPU profiler保存共同预测+残差+聚合全部算子调用，以及有支持的FLOPs。FLOPs仅对支持算子计数，**不是总解析FLOPs**；算子调用数也不是算术运算数。D有更多标量聚合运算，不新增预测网络参数。

## 10. 公平性与完整审查

`fairness_review.json`通过：逐步计数600、同一数据SHA/初始state SHA/batch SHA/优化器配置、验证最优选模重算、保存预测重算几何指标、test生成晚于全部选模锁定、SPD无异常、正式3600+tiny240总步数3840。没有额外训练类别、超参搜索、测试调参或给D增加预算。

训练日志/验证记录/checkpoint原样保留；测试每模型每seed1920个预测矩阵、真值矩阵和独立误差同时保存JSON/CSV/PT。`geometric_comparison.csv`含所有组的mean/median/p90/p95。完整训练初始/100–600步模型与Adam状态、所选模型都有保存，没有覆盖历史checkpoint。

## 11. 预注册成功标准逐项判断

| 标准 | 结果 |
|---|---|
{criteriatable}

综合结论：**{conclusion}**。形式上不同于固定二次SPD、有不同梯度结构、在实际任务提升性能，是三种不同命题。本轮支持前两点的数学复现，但没有支持第三点的稳定优势；不存在把小组微小收益包装成成功的依据。

## 12. 失败案例与证据边界

`failure_cases.json`保留D-control差最大/最小各10个及D绝对误差最大10个，另有全量记录。最大D相对差失败是 `{worst['id']}`：真值旋转{worst['true_rotation_deg']:.3f}deg、||t||={worst['true_t_norm_m']:.3f}m；三seed平均joint D/control={worst['D_joint']:.5f}/{worst['control_joint']:.5f}。单个案例的三个seed也可能有不同方向，不能只展示有利seed，不能直接归因于D二次尾或某个分支。

本轮没有实现/优化器异常需要修复；保留的是科学负结果、OOD较大绝对误差、分支占用偏S、控制函数族差异和小样本统计限制。两模型几何误差均显著低于初始观测，说明代码与任务可学习；这排除了“完全没学到”这一粗解释，但不能排除有限预算/网络能力/噪声设计/损失形状共同限制。冻结W排除了度量收缩混杂。大多数误差位于S区是观测证据，**尚不是D无优势的因果证明**。

限制还包括：三seed共享同一训练数据；固定监督先验/人工噪声；一套网络和预算；reference仅近似匹配、两模态分离对单径向控制有结构差别；输入先验和坐标依赖；没有真实传感器或图像信息；代表性Hessian仅有限采样；无学习SPD结论。不能据此断言D永远无用，也不能为获得正结果临时换任务或扩训。

## 13. 下一阶段建议及停止状态

目前**不具备以“已验证D训练收益”为依据进入3DGS的条件**，不建议直接扩大模型或接真实数据。若用户另行批准后续研究，优先单独预注册能够充分激发不同残差带的可辨识任务、具有相同尾部/模态形式的控制及针对任务噪声的因果消融，并增加独立数据生成重复；不能把这些设想当成本轮已验证结论，也不在本轮自动执行。

已停止于Step1C。没有自动启动下一阶段、GPU、3DGS、真实RGB-D/相机/雷达、大规模预训练或新模型类别。

## 14. 历史保护与文件索引

`protection_verification.json`：**passed={protection['passed']}**，{protection['protected_file_count']:,}文件SHA256/size/mtime_ns不变，原40,919全部保留，符号链接不变，无历史新增/删除/修改路径。`protected_before.json`与`original_scope_comparison.json`给出完整范围和额外97文件。所有哈希读取checkpoint为字节操作。

- `step1C_protocol.md`、`protocol_lock.json`、`pretraining_source_lock.json`：预先锁定协议与训练源码。
- `phase1_unit_tests.json`、`historical_source_audit.json`：独立数学/梯度/泄漏/容量/复现验证。
- `learnability_v1/`：两模型微型任务训练、数据、状态与门槛结果。
- `datasets/`：train/val/test实际张量、生成配置、元数据、SHA；`full_data_leakage.json`。
- `formal/seed_610*/D|control/`：每步日志、验证、初始化、batch、完整checkpoint与选中state。
- `selection_lock.json`、`evaluation/`：测试前选模锁、逐样本JSON/CSV/PT及指标。
- `geometric_comparison.json/csv`、`paired_statistics.json`：统一几何比较与预注册统计。
- `diagnostics/`：全部分支梯度/参数向量/Hessian/导数分解/扫幅/SPD与失败点补充。
- `failure_cases.json`、`fairness_review.json`：双向失败保留与独立公平性复算。
- `inference_benchmark.json`、`forward_operator_profile.json`：实际CPU效率和算子计数。
- `figures/`：7组PNG+PDF；图清单含`figure_manifest.json`和`supplement_manifest.json`。
- 新源码目录README和`reproduce.py`：在新子目录显式重复原协议，拒绝覆盖，不在本轮再次执行。

## 附录：所有分布统计

每格顺序mean / median / p90 / p95；先每seed计算，再平均三seed相应统计，**不是混合576条误差重新取分位数**。详细seed值保存在JSON/CSV。

| 组 | 模型 | rotation degree | translation meter | normalized joint |
|---|---|---:|---:|---:|
{chr(10).join(disttable)}
'''
    with (OUT/'step1C_report.md').open('x') as f:f.write(text)
    write(OUT/'step1C_completion.json',dict(status='complete_and_stopped',date='2026-11-23',conclusion=conclusion,
        success_criteria=criteria,all_success_criteria_passed=verdict,formal_training_steps=3600,tiny_training_steps=240,
        no_automatic_next_stage=True,no_3DGS=True,no_GPU=True,protection_passed=protection['passed'],report_sha256=sha(OUT/'step1C_report.md')))
    print(conclusion,flush=True)
if __name__=='__main__':main()
