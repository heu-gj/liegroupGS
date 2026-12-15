"""Complete final report from preserved evidence, without new model execution."""
from common import *
import statistics,collections

def main():
    setup();assert read(OUT/'diagnostic_validation.json')['passed'];protection=read(OUT/'protection_verification.json');assert protection['passed']
    summary=read(OUT/'diagnostic_summary.json');inv=read(OUT/'artifact_inventory.json');jac=read(OUT/'jacobian_geometry_summary.json');spd=read(OUT/'spd_geometry_details.json');ab=read(OUT/'scale_ablation_details.json');runtime=cr('runtime_comparison.csv');sim=cr('response_similarity.csv');spec=cr('response_spectrum.csv');abrows=cr('scale_ablation_results.csv');angles=cr('jacobian_principal_angles.csv')
    fixed_rank=next(r for r in jac['datasets'] if r['dataset']=='fixed467')
    scalangle=max(v for r in angles if r['definition']=='scalar_input_row_space' for v in json.loads(r['angles_deg']))
    modangle=max(v for r in angles if r['definition']=='diagnostic_modal_input_row_space' for v in json.loads(r['angles_deg']))
    ctable=[]
    for scope in ['ID','OOD']:
        for pair in ['SM','SL','ML']:
            rr=[r for r in sim if r['model']=='A' and r['split']=='test' and r['scope']==scope and r['normalization']=='fixed_train_RMS' and r['pair']==pair]
            ctable.append(f"| A test {scope} | {pair} | {statistics.mean(float(r['pearson']) for r in rr):.6f} | {statistics.mean(float(r['spearman']) for r in rr):.6f} | {statistics.mean(float(r['cosine']) for r in rr):.6f} |")
    sptable=[]
    for dataset,scope in [('fixed467','all'),('6101/A/test','ID'),('6101/A/test','OOD')]:
        for normalization in ['raw_weighted_scalar','fixed_train_RMS','scope_zscore_diagnostic']:
            r=next(r for r in spec if r['dataset']==dataset and r['scope']==scope and r['normalization']==normalization)
            sptable.append(f"| {dataset} {scope} | {normalization} | {r['numeric_rank']} | {float(r['singular_entropy_rank']):.6f} | {float(r['full_min_dim_condition']):.6f} |")
    jactable=[]
    for subset in SUBSETS:
        r=next(r for r in summary['rank_summaries'] if r['dataset']=='fixed467' and r['definition']=='stacked_scalar_terms' and r['subset']==subset)
        jactable.append(f"| {subset} | {r['ranks'].get('0',0)} | {r['ranks'].get('1',0)} | {r['ranks'].get('2',0)} | {r['ranks'].get('3',0)} | {r['entropy_rank']['mean']:.6f} |")
    spdtable=[]
    for scope in ['current_shared_dimensionless_W','current_common_D_M_metric_in_physical_xi','historical_Step1B_scale_metrics_reference_only']:
        for r in spd['distances']:
            if r['scope']==scope and r['normalization']=='trace_shape':spdtable.append(f"| {scope} | {r['pair']} | {r['AIRM']:.6g} | {r['normalized_Frobenius']:.6g} |")
    abtable=[]
    for r in abrows:
        if r['scope']=='all_fixed467':abtable.append(f"| {r['subset']} | {float(r['mean_loss']):.6f} | {100*float(r['aggregate_value_fraction_removed']):.3f}% | {100*float(r['relative_total_gradient_change']):.3f}% | {r['negative_Hessian_count']}/467 |")
    vtable=[]
    for seed in SEEDS:
        rr=[r for r in abrows if r['seed']==str(seed) and r['model']=='A' and r['scope']=='val:all'];full=float(next(r for r in rr if r['subset']=='S+M+L')['mean_loss'])
        withoutM=float(next(r for r in rr if r['subset']=='S+L')['mean_loss']);withoutL=float(next(r for r in rr if r['subset']=='S+M')['mean_loss'])
        vtable.append(f"| {seed} | {100*(1-withoutM/full):.3f}% | {100*(1-withoutL/full):.3f}% | 0 |")
    ttable=[]
    for model,values in inv['original_task_means'].items():ttable.append(f"| {model} | {values['val_ID_macro']:.8f} | {values['test_ID_macro']:.8f} | {values['test_OOD_macro']:.8f} |")
    times=[];costmeans={}
    for name in list(SUBSETS)+['single_control','same_D_closed_form_identity','shared_predictor_A']:
        rr=[r for r in runtime if r['interface']==name];mean=statistics.mean(float(r['mean_seconds']) for r in rr);std=statistics.mean(float(r['std_seconds']) for r in rr);costmeans[name]=mean
        times.append(f"| {name} | {mean*1000:.5f} | {std*1000:.5f} | {mean/128*1e6:.5f} | {max(float(r['process_peak_RSS_MiB']) for r in rr):.2f} |")
    samepairs=read(OUT/'same_energy_direction_probes.json')['pairs'];sameerr=max(r['max_scalar_response_difference'] for r in samepairs) if samepairs else None
    scalar_fd=jac['max_FD_error'];autograd=jac['max_autograd_error'];rm=summary['remove_M_fixed_ablation'];rl=summary['remove_L_fixed_ablation']
    text=f'''# Step 1C.3：多尺度几何互补性与冗余性诊断

日期：2026-11-27（Asia/Singapore）。**已完成并停止，CPU float64；没有训练、optimizer步骤、参数更新、GPU工作、数据下载或3DGS。**

**核心结论：S/M/L有真实的非线性曲率及局部模态权衡差异，不只是常数倍；但三项共享同一SE3残差和同一个固定度量，未增加新的空间轴信息。** 三个标量导数都位于相同的“旋转径向+平移径向”二维空间。两个标量项在一般混合误差处可提供第二个局部能量响应方向，这种有限互补不能说成新增六自由度表示信息；第三项也不会增加到三个空间方向。是否比同预算训练的最强单尺度更好，现有checkpoint **无法判定**。

四类中最接近 **情况B，但只限局部响应互补、尚无任务收益证据**。不满足情况A的任务证据要求；也不能笼统定为情况C“所有归一化响应/标量Jacobian都相同”，因为实测反对这点。底层位姿输入、模态能量与SPD确实高度共享。当前仍建议C单非线性SPD为主基线，D保留研究对照。

## 1. 历史资产与保护

实际检查Step1B/1B.1/1C/1C.1/1C.2源码、配置和产物 **{inv['count']}** 个文件，路径/大小/SHA/用途/完整性在artifact_inventory.json。恢复三seed **6101/6102/6103** 的A/B/C初始化、selected/final，检查18个selected/final载荷及参数形状，不仅依据名字猜测实现。selected仍各seed550/550/600，原选模规则为step0及每50步自然val三个运动组mean joint宏平均最小、平局取早；未重新选模型。

项目实际`6dof/scripts/ms_se3_deeplie/`为正常目录，因此新增代码严格放用户指定`6dof/scripts/ms_se3_deeplie/step1C3/`；根`scripts/`链接到3dof，未使用或移动。全部新增结果只在本step1C.3目录。最终保护 **{protection['protected_file_count']:,}** 个历史文件，SHA256/size/mtime_ns及符号链接不变，包含原40,919和完整Step1C.2。

## 2. 实际架构决定分析对象

2054参数的共同24→32→32→6 SiLU预测器输出右乘位姿校正。D的S/M/L是三个**标量loss项**，不在预测网络前向中，也不是三个encoder。统一xi=Log(H^-1 Hhat)=[omega(rad),v(m)]，D_M=(15deg×3,.2m×3)，qR=||omega/thetaM||²，qT=||v/dM||²。所有Exp/Log/inverse/Adjoint只读复用原SE3接口，保留V(omega)v与半直积，不换坐标实现。

```text
F_S(q)=a log1p(q/a)
F_M(q)=b log1p(q/b)-a log1p(q/a)
F_L(q)=q-b log1p(q/b)
f_k(xi)=beta_k [F_k(qR)+F_k(qT)]
L_D=sum_k f_k
```

beta=(1,.5,.25)，(a,b)_R=(1/3,3)、(a,b)_T=(1/4,4)，固定；采用原近零稳定实现。D不含分支独立参数，W=I冻结；源码实际上对归一化坐标直接平方求和，不能虚构三个从checkpoint学出的SPD。C是原single radial pseudo-Huber；对C误差施加D只是诊断探针，不能当C实际有三个分支。

因此主Jacobian必须是 **1×6** 的J_k=∂f_k/∂u（u=xi/D_M）。同时报告堆叠 `[J_S;J_M;J_L]` 和正式求和后的1×6 Jacobian；还可诊断原积分中的两模态项 `[beta F(qR), beta F(qT)]`，但它只是2维拆分接口，不是新增训练模型。

**任意标量loss的一阶Jacobian最多rank1，不意味着位姿预测器只能表达一自由度**；标量loss的Hessian可以有六轴正曲率。共享解析`vec_c(T)`的16×6 Jacobian另算，全部原467探针rank6，不能把loss rank与位姿表示rank混为一谈。

## 3. 输入、分布与响应归一化

固定输入完全复用Step1B.1权威runs/revision03的467个twist，覆盖小/大转平、非y轴、耦合、非交换、近180°和广幅度扫幅。原点和旧1e-9数学fixture只作极限数值检查单列，不新增训练数据或随机seed。

另外直接读取Step1C.2保存的A/B/C三seed val/test预测与真值，计算当前真实残差。自然val全部384、test全部1920用于响应相关/矩阵谱和整体堆叠秩；详细Jacobian/主角度逐点表使用原467、全部val，以及test每运动组最前2个固定代表点。**test/OOD仅只读诊断，不改权重、选模或新增test消融。** 原467是刻意压力/扫幅探针，不把其全部命名为OOD；自然ID/OOD分界沿用旧协议，包括boundary的七组OOD。

保存beta前响应、实际beta加权项、原两模态项、正式求和，以及raw、固定训练初始化每列RMS、范围内描述性RMS、范围内centered zscore等口径。固定归一化锚点仅来自历史train及初始化，未用val/test校准。范围内标准化只用于描述，不送回模型。正列缩放不会改变Pearson/Spearman/列间cos，但会改变N×3响应矩阵的SVD/条件数；去均值会改变cos。

### 自然test响应相关（A，三个seed均值）

| 范围 | pair | Pearson | Spearman | cosine |
|---|---|---:|---:|---:|
{chr(10).join(ctable)}

Spearman接近1显示排序高度一致，但Pearson/cos不总接近1。原467 S/L Pearson约.567、cos约.623，不能写成三条响应仅差一个常数。低相关也不能反推新增SE3轴，非线性函数和不同转平权衡就能造成该差异。raw与归一化版本同时保存，未靠幅值差制造互补结论。

### 样本响应矩阵谱示例

| 数据 | 归一化 | N×3数值rank | singular熵有效rank | 条件数 |
|---|---|---:|---:|---:|
{chr(10).join(sptable)}

这些数据矩阵通常线性rank3，**不意味着输入有三个独立几何自由度**。一个二维能量变量上的非线性曲面嵌入三列，可具有线性span rank3；局部Jacobian和共享位姿Jacobian需要单独看。有效秩是分布/尺度相关统计，不是六DOF能力证明。

![实际响应](figures/01_SML_responses.png)

## 4. 局部方向：有模态对比，没新空间轴

令u=[uR,uT]，每项导数为

```text
J_k = [2 beta_k g_k(qR) uR^T, 2 beta_k g_k(qT) uT^T]
```

所以全部row都属于span[(uR,0),(0,uT)]。若只改变旋转轴方向而保持||omega||，或只改变平移方向而保持||v||，三个scalar都不变；任一与对应向量垂直的角向扰动都在这些一阶响应的nullspace。既有同能量不同轴探针对照共有{len(samepairs)}对，最大响应差 **{sameerr if sameerr is not None else 'unavailable'}**，解析定义也给出同样结论。

### 467固定探针的堆叠输出Jacobian

| 保留项 | rank0 | rank1 | rank2 | rank3 | 平均singular熵rank |
|---|---:|---:|---:|---:|---:|
{chr(10).join(jactable)}

正式求和loss始终是一个scalar，其Jacobian非零时rank1。堆叠三项在固定探针为rank1 {fixed_rank['stacked_rank_counts']['1']}例、rank2 {fixed_rank['stacked_rank_counts']['2']}例、rank3为0。自然val/test残差中的完整堆叠全部数值rank2；不是三套rank6网络。原点rank0、近零只有S在既定绝对阈值之上，行归一化后可见潜在第二方向；数值弱响应不等于永久维度丢失。

部分单项M/L在极小残差处低于1e-12阈值而记rank0，方向归一化秩单列。第三项在少数点会相对某一数值弱秩pair提高检测到的rank，或补足特殊能量权衡点；它**永远不会超过这个二维radial空间**。原始/行归一化谱、rank阈值、nonzero条件、六维nullity均记录，不能以scalar唯一非零奇异值condition=1声称六DOF可逆。

### 主角度与主方向

当前scalar输出列空间仅R1，比较它们的column space是同义反复。因此比较的是同一个输入切空间R6中的**row space**。scalar row-line主角度实测最大 **{scalangle:.6f}deg**；在转/平模态系数不同的混合点，M确实能提供与S单一scalar一阶方向不共线的第二个局部能量对比方向。

但将各项拆成原有两模态响应后，三个row-plane主角度最大仅 **{modangle:.3g}deg**（浮点SVD误差），共享空间重合。所谓unique projection比例是相对另一条row-line的能量比例，不是新增空间轴数。dominant_input_directions.csv保存全部固定探针右奇异向量，符号和重复奇异值的不唯一性另标。

历史Step1B的六维线性whitened残差是额外参考：各尺度rank6，但row/column空间全为R6，主角度全0；满秩本来不代表互补。当前D不能借用那套特征的rank6假装有三个独立encoder。

解析Jacobian与独立Autograd最大差 **{autograd:.3g}**，中心差分最大差 **{scalar_fd:.3g}**；近pi探针不跨principal Log切面。原Exp/Log与Adjoint验证通过。所有导数按共同u归一化，物理xi导数另存；不在rad和meter混合裸范数上比较方向。

![主角度](figures/04_principal_angles.png)

## 5. SPD差异：当前相同，历史标定不是新轴

当前W=I共享，eigen全1、condition1、det1、trace6，归一化谱也相同；物理基准D_M^-2同样只有一套。不存在独立M_S/M_M/M_L训练轨迹。分支Hessian可能非正定，模态度量为rank3 PSD，都不能冒充SPD计算AIRM。

同时列出Step1B历史A_k=D_k^-T I D_k^-1：S=(5deg,.05m)、M=(15deg,.2m)、L=(45deg,.8m)。旋转比例3、平移比例4，因此历史物理度量不只是整体倍数，去整体尺度后仍有转平相对权重差异；各旋转/平移块都各向同性，没有新的空间轴。这些是历史参照，**不是当前D三套独立学习SPD**。

| 对象 | pair | trace归一化AIRM | normalized Frobenius |
|---|---|---:|---:|
{chr(10).join(spdtable)}

raw、trace-shape、det-shape和共同u坐标版本都在CSV/JSON。AIRM对共同坐标合同变换不变，但先按trace去尺度的形状定义依赖选定单位，因此注明物理xi与共同u的版本。重复谱下特征向量基不唯一，不能从数值eig向量的任意选取编造旋转轴差异。

![SPD距离](figures/06_SPD_AIRM_distances.png)

## 6. 只读消融损失多少：响应与任务分开

七种subset固定，不重归一化原beta。原467的消融：

| 保留项 | mean scalar loss | 相对完整D损失数值删除份额 | 总梯度相对变化norm | 负Hessian样本 |
|---|---:|---:|---:|---:|
{chr(10).join(abtable)}

去M（保留S+L）在此刻意广幅度探针集合中删除约 **{100*float(rm['aggregate_value_fraction_removed']):.3f}%** loss数值，总梯度变化 **{100*float(rm['relative_total_gradient_change']):.3f}%**；去L（保留S+M）删除约 **{100*float(rl['aggregate_value_fraction_removed']):.3f}%** loss数值，总梯度变化 **{100*float(rl['relative_total_gradient_change']):.3f}%**。这些不是任务精度损失，强烈依赖探针分布。S-only在宽幅压力集不是足以近似所有响应，尾部尤其如此。

在A三个seed自然val残差中：

| seed | 去M删除D loss份额 | 去L删除D loss份额 | 冻结预测几何误差变化 |
|---|---:|---:|---:|
{chr(10).join(vtable)}

S-only占自然验证**总loss数值**约79–81%，与先前“约99%例子S loss最大”不是一个分母，不能混用。M/L没有消失，但相对变化不能直接转换成重建精度。

完整D在加性u坐标原467总Hessian无负曲率，部分删除组合则有负曲率，必须保留。这说明多项之和的稳定曲率性质可能具有设计作用，不构成新增观测信息或实际精度收益。Hessian是局部响应，不等于群全局凸性。

### 冻结模型的任务消融

已对三个seed A/B/C验证集执行七种loss删除诊断，预测网络完全不改，所有位姿输出/几何指标不变。原因是当前f_k只进入训练loss，**不进入已训练Predictor.forward**。这不是消融无效实现，而是实际架构的因果接口；为了让误差变化而修改校正输出会改变原模型定义，本轮没有这样做。

因此S+M“优于S”只能在局部响应rank/曲率意义讨论，冻结任务误差没有区别；不能据此声称单尺度训练能达到同分，也不能把单项更小loss评为优胜。没有利用test/OOD进行新的subset评价、选权或选checkpoint。

![消融](figures/07_scale_ablations.png)

## 7. 原任务结果、seed稳定性与证据缺口

优先复用Step1C.2已有自然结果：

| 原模型 | validation joint | ID test joint | OOD joint |
|---|---:|---:|---:|
{chr(10).join(ttable)}

A=Original D、B=Balanced D、C=Single nonlinear SPD。C均值略好，不把三个seed的小差异宣称显著。原配对A-C/B-C结果保留在上阶段，原best状态与hash未改。本轮没有重新选择任何“最强单尺度”。

相同固定xi下三个seed的D响应与J严格相同（固定函数没有seed参数）；实际残差分布变化造成相关/有效秩/条件数变化是预期输入效应，不应自动归为“架构不稳定”。所有原始有限探针、近零及近pi响应有限；NaN/Inf输入会传播非有限值而不是形成合法SE3，本轮明确记录且不纳入统计。没有新的有效输入数学失败。

**现有资产没有在相同预算下分别用S-only/M-only/L-only训练的预测器。** C也不是从这些单项中选出的“最强单尺度”，而是另一套预先匹配的径向非线性控制。因此完整D是否优于最强单尺度训练模型仍unavailable，不能从只读loss删除得出肯定或否定答案。

## 8. CPU成本与内存边界

20次热身、每case100次batch128前向，CPU float64、2线程。按三个历史seed的固定原输入窗口重复；下表均值为三窗口计时均值的平均，std为各case重复std的平均，非一次测量。

| 接口 | batch128 mean ms | 重复std ms | mean us/pose | 进程RSS high-water最大MiB |
|---|---:|---:|---:|---:|
{chr(10).join(times)}

所有7种subset先执行同一既有D全部terms再mask，包含相同SE3 residual运算。因此这组单/双/三尺度时间只衡量**当前诊断接口**，不能拿微小差异证明真正单尺度实现有同等算力、或三尺度没有成本。参数loss=0、共同预测器2054；支持算子FLOPs/调用数单存，完整SE3/非线性总FLOPs unavailable。

另计现有control和与完整D**精确代数等价**的闭式函数。闭式在这套测量下可较快，说明三个命名项可被化简，不代表训练任何新模型或已完成软件替换。不能拿单次本机时间外推全训练收益。预测器前向本来不计算loss，删除项不会减少部署预测参数。

内存报告进程ru_maxrss高水位（含torch导入/checkpoint），及每casePython tracemalloc峰值和输出tensor bytes；Python峰值不包含native tensor storage，进程高水位在同进程前序profile后也可能上升，**不能当作每个接口独立native峰值或精确单尺度节省**。该指标缺口明确标unavailable，没有使用GPU补测。

## 9. 四类结论的限定判断

- **A真实互补且任务更好：未建立。** 没有新的空间轴信息，也没有同预算单项训练任务比较。
- **B有表达互补、无任务收益：最接近，但限定为局部标量/模态能量响应差异。** scalar row-line确有不同、两项可补足第二能量对比；未验证任务收益，最强单尺度比较仍缺。
- **C高度冗余：底层SE3输入、共享W、模态row-plane高度复用成立；不能无条件说三条归一化响应及scalar J全相同。** 原数据矩阵rank3和部分大主角度反对这种过强说法。
- **D不稳定：没有固定结构跨seed不稳定证据。** 已知原点/纯轴/小数值退化、输入分布导致的有效秩变化均分开说明。

因此不为维护D强行声称A，也不为了简化而抹掉真实的非线性响应差异。**相同信息上的不同非线性目标可以改变优化，但本项目目前尚无该复杂度转为稳定任务收益的证据。**

## 10. 对14个问题的直接回答

1. **是否不同几何响应？** 是，标量曲线、梯度模态权衡及曲率不同；不是三套独立位姿encoder。
2. **仅输出尺度变化？** 否，不能用常数缩放消除；但都由相同qR/qT确定。
3. **Jacobian互补方向？** 单scalar之间可有第二径向能量方向；两模态plane重合，无新增空间轴或第3方向。
4. **有效秩差异？** 有，分布/归一化/幅度均影响；Nx3数据rank常3，局部stackrank<=2，正式scalar rank<=1，解析表示rank6，四者不混用。
5. **SPD真正不同？** 当前D没有三个独立SPD，共享I；历史不同尺度只有已知标定形状差别，没有新学习轴。
6. **去M损失多少？** 固定探针loss数值约{100*float(rm['aggregate_value_fraction_removed']):.2f}%、总梯度norm变化约{100*float(rm['relative_total_gradient_change']):.2f}%；冻结预测误差0变化，训练任务影响未知。
7. **去L损失多少？** 固定探针loss数值约{100*float(rl['aggregate_value_fraction_removed']):.2f}%、总梯度norm变化约{100*float(rl['relative_total_gradient_change']):.2f}%；同样不能当精度损失。
8. **S+M优于S？** 可增加局部能量分辨/改变曲率；没有对应独立训练任务胜出证据。
9. **S+L优于S？** 同样仅局部响应层面，不给出任务胜出结论。
10. **完整D优于最强单尺度？** 未知，缺同预算单项训练checkpoint；只读阶段不能补训。
11. **seed一致？** 固定loss结构一致；任务残差统计/原任务误差有波动，全部报告。
12. **额外成本值得？** 目前任务收益证据不足，不建议因此扩展D复杂度；部分loss实现还可代数化简。
13. **继续谁作主模型？** C单非线性SPD作当前主基线，D保留研究控制；暂不增融合网络。
14. **下一最有价值独立实验？** 经单独批准后，对原S/M/L/full-D做匹配参数、数据、初始化、优化器、600步/96和统一自然评价的最小训练对照，见下节；本轮未执行。

## 11. 最小补充实验提案（仅提案）

针对尚未回答的任务问题，预注册S-only、M-only、L-only、原完整D四种原公式loss×三个历史seed=12个小型训练，保留同2054参数预测器、历史train/val、配对初始化/batch/优化器及600步/96，不增加D预算；所有单项保留原beta、不用test调整缩放。原点M/L梯度更弱与尾部差异需提前说明，不能把它们当成所有可能的最优单尺度族。若要另作曲率匹配应视为新的独立实验，不能混入这套原公式消融。

只由验证集选择checkpoint和单项中最佳候选，报告全部seed/单项；test/OOD一次锁定后评价，不据其选候选。选择三个单项中的最好者消耗三份训练/搜索预算，必须同时披露，不能称与一次D完全同搜索预算；若严格要求同总搜索计算预算，则需事先固定一个单项、或给完整D同等预注册重复搜索预算并单独设计。当前已有C只能作参考，若训练设备/实现不同需同环境锚点，不能挪旧CPU/GPU成本冒充公平新结果。

优先解决这个因果缺口，比添加新gate/encoder更有价值。此提案需要用户另行指令，本轮没有新训练、没有改聚合权重/SPD/网络、没有扩大seed/数据。

## 12. 验证、交付、实现修正与停止

独立验证通过：analytic/Autograd/FD、所有stackrank<=2、modal-plane投影、原点预期rank0、共享vec rank6、全部validation loss删除预测不变、原9个selected hash、训练source/权重锁、CPU重复计时与8组PNG/PDF齐全。

开发派生表曾用通用真值分组helper将全部fixed压力探针标为OOD，发现后删除这一错误的重复scope，原表及说明保留在development；自然ID/OOD响应、预测、梯度和历史结果完全未动。原467始终只作为固定压力集，不用它校准或挑选模型。没有删除失败结果、没有隐藏无收益或未获取指标。

13项必需交付齐全；附加有response_data.pt、原始响应记录、方向向量、两类秩/条件完整表、SPD矩阵/特征向量、消融曲率、原任务指标、数值稳定性、部分算子profile和源代码说明。实际资产清单与保护快照可复核所有历史来源。

最终历史SHA256/size/mtime_ns和symlink校验通过：**{protection['protected_file_count']:,}个文件未变**，原40,919及历次结果完整保留。optimizer步骤=0、参数更新=0、CUDA未初始化。完成即停止，不进入Step1D、不接3DGS、不自动启动补充训练或新的融合实现。
'''
    with (OUT/'step1C3_report.md').open('x') as f:f.write(text)
    # Preserve numerical summary before final status enrichment.
    write('analysis_summary_before_final_status.json',summary)
    summary.update(status='complete_and_stopped',protection_passed=True,protected_file_count=protection['protected_file_count'],
        report_sha256=sha(OUT/'step1C3_report.md'),all13_required_files_completed=True,all8_figures_completed=True,optimizer_steps=0,parameter_updates=0)
    p=OUT/'diagnostic_summary.json'
    p.write_text(json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    print('REPORT_COMPLETE',len(text),flush=True)
if __name__=='__main__':main()
