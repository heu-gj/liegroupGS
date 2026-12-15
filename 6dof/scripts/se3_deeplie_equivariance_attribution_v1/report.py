from common import *

def main():
 cfg=read(CFG/'protocol.json');s=read(OUT/'summary.json');cv=list(csv.DictReader((OUT/'training_motion_coverage.csv').open()));tp=list(csv.DictReader((OUT/'raw/training_pair_bucket_diagnosis.csv').open()));repro=read(OUT/'audit/4c1_gradient_reproduction.json');comp=list(csv.DictReader((OUT/'group_composition_metrics.csv').open()));rows=[]
 for g in cfg['main_groups']+['near_pi179_179999','two_step_small']:
  a=s['category_seed_statistics'][g]['C'];rows.append('| '+g+' | '+f"{a['feature_RMS_mean']['mean']:.6f} ± {a['feature_RMS_mean']['sample_std']:.6f}"+' | '+f"{100*a['normalized_over_latent_displacement_mean']['mean']:.2f}%"+' | '+f"{a['endpoint_j_gradient_rho_norm_mean']['mean']:.3g}"+' | '+f"{a['endpoint_j_gradient_phi_norm_mean']['mean']:.3g}"+' |')
 table='\n'.join(rows)
 covrows=[]
 for group in ['rot_over60deg','rot_over90deg','trans_over1m','trans_over2m','large_t_large_r']:
  a=[r for r in cv if r['group']==group and r['population'] in [f'2B_seed{x}_C_best5000' for x in cfg['seeds']]];gr=next(r for r in cv if r['population']=='4C_frozen_observations' and r['group']==group);covrows.append('| '+group+' | '+f"{np.mean([float(x['exposure_fraction']) for x in a])*100:.2f}%"+' | '+f"{float(gr['exposure_fraction'])*100:.2f}%"+' |')
 pairtable=[]
 for group in ['real_same','real_cross','synthetic_rotation','synthetic_coupled']:
  rr=[r for r in tp if r['kind']=='C' and r['group']==group and r['scale']=='all' and r['exposure_group']=='exposure_positive'];pairtable.append('| '+group+' | '+' / '.join(f"{float(r['feature_RMS_mean_unweighted']):.6f}" for r in rr)+' |')
 gr=s['graph_category_seed_statistics'];gtable=[]
 for group in ['all','quality:high','quality:middle','quality:low','pair_type:adjacent_4B','pair_type:intra_nonadjacent','pair_type:cross_trajectory','recorded_high_cycle_incident:True']:
  x=gr[group]['C'];gtable.append('| '+group+f" | {x['edges']} | "+' | '.join(f"{x[f]['mean']:.6f}" for f in ['network_equivariance_L2_mean','observation_reencode_L2_mean','total_action_residual_L2_mean'])+' |')
 rawenergy={}
 for group in ['all','quality:high','quality:middle','quality:low','recorded_high_cycle_incident:True']:
  x=gr[group]['C'];tot=x['total_squared_mean']['mean'];rawenergy[group]={'network_mean_squared':x['network_squared_mean']['mean'],'observation_mean_squared':x['observation_squared_mean']['mean'],'signed_interaction_mean':x['signed_interaction_2dot_mean']['mean'],'total_mean_squared':tot,'observation_term_over_total':x['observation_squared_mean']['mean']/tot,'interpretation':'unweighted raw latent squared energy, not robust objective contribution and not causal optimization attribution'}
 write(OUT/'audit/energy_attribution_interpretation.json',rawenergy)
 sources=[ROOT/'configs/se3_deeplie_pretrain_v1/protocol.json',D1/'config/protocol.json',D1/'scripts/structural_diagnosis.py',D1/'audit/representation_structure.json',D1/'audit/delivery_verification.json',C4/'summary.json',B4/'summary.json']+[PRE/f'seed{seed}/config.json' for seed in cfg['seeds']]
 write(OUT/'audit/additional_source_manifest.json',{'files':{str(p):{'sha256':sha(p),'bytes':p.stat().st_size} for p in sources},'no_history_writes':True})
 text=r'''# 6DOF-4C-2：SE(3) 等变性误差归因诊断

2026-11-17，CPU-only，2线程/进程。9个现有best checkpoint，严格配对seed101/202/303。只计算冻结网络的输入位姿梯度，无任何网络或相机优化，不训练新结构，不添加训练损失，不更新Gaussian，没有使用val/test数值确定诊断参数。没有下载、重新构图、筛边或调权。

**最有证据支持的结论：既有C编码器与精确群作用之间存在非零等变偏差（H1的“现有模型准确度不足”部分）；训练真实曝光的幅度、旋转轴与跨轨迹运动不均（H2）；真实图异常观测另行显著污染残差（H3）。这三个结论针对不同层面，不能强行选唯一原因。**

尤其需要修正一个可能的过度解读：H3不能解释精确运动下的编码误差，但对真实图的原始平方残差并不次要。图整体未加权平方latent残差中，观测项很大；高质量边上则编码项占主导。这不是对最终鲁棒优化误差的因果百分比。

## 1. 真实数学定义与接口

`implementation_convention_audit.md` 和 `audit/convention_runtime_trace.json` 给出代码行号、SHA-256、9个checkpoint的真实2B损失调用。读取了表示、decoder、Exp/Log、左右动作、4B原右候选和左适配、4C实际优化入口以及4C-1诊断计算图、对应配置与manifest。

- T为OpenCV相机到世界列向量矩阵；x右/y下/z前。局部右更新T@Exp([rho,phi])。
- O=inverse(Ti)@Tj，将j相机坐标映射到i；左运动g=Tj@inverse(Ti)。输入优化中O固定，4C用gobs=Ti@O@inverse(Ti)，两个端点均可求导。没有用当前Tj反向构造观测。
- 2B只有C将左等变项加入总训练目标；B虽有现成动作接口但该项权重0。报告B的动作误差只是共同接口诊断，不能称B接受过等变训练。A本来就有解析动作接口，本次没有人为添加。
- P(T)=A T B；M(g)=S[I4⊗(A g A^-1)]S^T，S正交。正规化平移(u+Rc-c)/s保留耦合。右算子R(h)=S[(B^-1 h B)^T⊗I4]S^T为反同态；物理h1h2序列对应左M(g2)M(g1)，顺序不混用。
- 4B原右候选与左训练MLP不兼容，历史已披露；4C实际使用左适配。未按此次误差最小版本重选定义。
- Ad_T=[[R,hat(t)R],[0,R]]；Exp通过V(phi)耦合rho和实际平移，Log/Exp本身的左右含义由输入矩阵决定。没有新数学接口。

9组latent输出均16维，decoder为同形16→64→64→9，t3和旋转前两列重建SO(3)。A encoder解析、B/C encoder同6032参数，两者群基120参数，decoder5833参数。接口匹配但权重和latent基各自独立，不可交换decoder。

同seed初始化、完整5000步采样顺序相同。已有best按共同物理位姿恢复验证目标选择，不按本次等变误差选择。B303选在4750，C303在5000；曝光分别按best和完整预算报告。A/B/C不是相同训练目标：C额外1.0等变MSE，其他共享重建1.0、度量0.1、防塌缩0.1。C对B等变指标占优不能直接证明独立Lie创新。

## 2. 精确受控运动与统计口径

配置在数值结果前冻结，见 `CONFIGPATH` 及 `protocol_audit.json`。随机seed44201。anchor为office_0原始train范围内均匀索引，96个；仅在探针副本将原float舍入旋转通过已有so3_exp(so3_log(R))映回SO(3)，使人工运动严格精确，原始文件未改。阈值只来自office_0/1训练同轨迹pair分布：

| 因素 | 小 | 大 |
|---|---:|---:|
| 实际平移 | 0.12135–0.23476m（P10–P25） | 0.82724–1.30781m（P75–P90） |
| 旋转 | 3.178–6.298°（P10–P25） | 20.878–29.115°（P75–P90） |

六类主测试共享anchor、随机方向和对应大小幅度，实现单因素与耦合对照；纯平移用大平移/零旋转，纯旋转用大旋转/零平移。另有不同轴/非交换组合、两步小运动、179–179.999°和交替组合；四种链各24 anchor，长度0/1/2/3/4/8/16/32。不是所有“大”均为极端运动，也不表示这些合成位姿有对应RGB或场景物理可行性。

10368条逐样本A/B/C运动结果，7020条组合/链结果、1296条六轴分组记录、3456条epsilon有限差分记录全部保存。绝对feature RMS=||r||/sqrt(16)；归一化误差为逐样本||r||/||E(Tj)-E(Ti)||的平均，分母下限1e-12。表中均值±样本标准差跨三个既有教师seed，不是新3DGS种子实验。没有根据结果设“看起来通过”的误差阈值。

## 3. C的误差更偏向旋转敏感，不能简单说耦合必然更差

下表C绝对误差为逐样本feature RMS均值，梯度是端点j的逐样本范数均值，来自既有等变MSE，对50mm/5°无量纲输入求导。

| 组别 | C feature RMS 均值±SD | C误差/实际latent位移 | 平移梯度范数 | 旋转梯度范数 |
|---|---:|---:|---:|---:|
SYNTH_TABLE

小平移小旋转已有约4.89%相对误差。仅增大平移，绝对残差由0.002412到0.006053，但相对误差降到2.52%，因为真实latent位移也变大；不能据比值宣称大平移更准确。仅增大旋转，绝对残差约增5倍，相对误差到7.81%。大平移大旋转绝对残差0.013747，相对4.89%，不支持“耦合必然比两种单因素更坏”的强说法。近pi达到33.05%相对误差，同时Exp/Log和群矩阵仍保持精度，属于模型表示/泛化而非群代数失效。

三个seed在全部12类共同左动作指标上均C优于B；B的相对动作误差约1.33–1.72，C约0.023–0.330。主要组C绝对均值的seed差异未改变方向，近pi标准差约0.01539/均值0.19267（约8%）；不能只选最好seed。C确实学到了近似等变性，距离A的解析精确性仍明显。B没有Lie监督，C-B等变差异不能等价于同监督条件的结构增益，更不能等价于位姿优化优于P。

逐样本CSV还保留运动预测latent经过各自decoder后的平移/旋转差，与真实latent经过同一decoder相比。C小/小组差约4.70mm/0.360°，大/大约29.83mm/1.925°；这些是两种latent输入造成的decoded pose差，不是未知位姿估计指标。teacher decoder本身在合成离域位姿也有误差，尤其近pi；主归因使用解码前latent残差，避免将decoder误差归因到动作。

## 4. 三种误差清楚分开：代数、作用组合、编码闭合

精确SE(3) Exp(Log(O))最大误差6.67e-16；单位元矩阵最大2.00e-15；群矩阵逆最大7.95e-15；最长32步与直接群矩阵比较最大3.72e-13，latent逐步运输与直接运输最大2.05e-13。非交换对照具有非零物理交换子，按正确顺序均通过，未把错误交换顺序当成立。

编码误差可以随开链长度增长：C小随机链feature RMS均值约0.00231（1步）→0.01515（32步），大随机链0.01520→0.14759，固定轴同向小链0.00300→0.28745。但**精确逆运动成对回环在偶数步返回浮点精度**，并不持续漂移。

原因是M的精确组合使无重编码运输等于净运动的一次作用，长链残差主要取决于终点和净运动域，而非“每一步矩阵群误差必然累积”。随机开链端点会远离原训练位姿范围；本阶段没有完全分离端点域与运动次数的作用，因此不能将误差增长全归因于次数。`group_composition_metrics.csv` 保留全部链、每anchor、每seed、每模型，包含identity、inverse、两/三步和长链。

## 5. H2：实际曝光有明确偏置，但不是“完全没有大运动”

2B共90084个训练池pair：两场景各43890真实有向pair+1152几何合成pair。全部是train来源。三个保存的5000×96采样序列逐项重新生成，完全一致，每seed480000真实曝光，可确认而非推测。每seed唯一曝光池样本约39662/39705/39675（约44%）。24个场景×尺度×类型桶等额，75%曝光在纯平移/纯旋转/耦合合成，25%真实。

| 范围（仅描述，不筛样本） | C真实曝光占比（三种子均值） | 4C观测边占比 |
|---|---:|---:|
COVERAGE_TABLE

真实池大角度并不少：可用池约63.71%旋转>60°，但真实训练曝光仅约5.84%；并非训练没有见过大角度。整体旋转轴二阶矩约(0.330,0.366,0.304)，看起来均衡，然而>60°子集约(0.0334,0.9317,0.0350)，大角度显著偏y轴；大角度的x/z方向覆盖弱。三轴均有曝光，不能称某一自由度完全未训练，也不能由方向二阶矩推断输入Jacobian退化。

各尺度曝光桶等额也不能保证联合幅度×方向×anchor覆盖。纯合成角度继承训练同轨迹幅度，整体较小；大角度真实pair的方向又偏置。高耦合曝光7.84%左右，而4C相同绝对门槛占约28.43%。图的>90°占比反而低于训练曝光，因此不能说整个4C在每个边缘运动范围都比训练更大。分组、方向八分体、rho/phi分量RMS、V(phi)耦合和精确每pair曝光计数均保留。

进一步直接计算全部训练池的B/C等变误差，不仅测试新合成运动。C在**已经实际曝光**的训练pair上仍有如下绝对feature RMS均值（各seed值）：

| 已曝光训练pair类型 | seed101 / seed202 / seed303 |
|---|---:|
TRAINPAIR_TABLE

真实跨轨迹pair已见约0.0111–0.0120，未见约0.0114–0.0124，差异不大且不能作因果。真实同轨迹未见约0.0100–0.0113，比已见约0.0051–0.0055高，但也可能有尺度/方向混杂；提供同scale条件下的原始分组，不以此宣布增加曝光必然有效。

因此H2的覆盖偏置已确认，但不能独立解释C全部误差：已见且重复曝光的合成pair仍有非零偏差。是否结构容量不足、损失权衡不合适、固定训练优化不足或checkpoint选择与未来约束不一致，尚未通过反事实训练区分。

## 6. 残余梯度：主要由非零等变偏差驱动，数值反传正常

所有参数requires_grad=False；只对两个端点物理位姿的右局部扰动求导。O在图外精确生成后固定，使用gobs=Ti@O@inverse(Ti)。这与只测试 `E(Tj)-M(Tj inverse(Ti))E(Ti)` 的全微分不同，符合实际观测约束接口。

主梯度使用2B本来存在的mean16等变MSE（只是对A/B作诊断，未添加训练目标）。A的残余损失约6e-32、梯度近零；C六轴残余梯度有限，端点旋转梯度常比平移梯度大，表3列出主组。单位必须是50mm/5°尺度，不能将m和rad原梯度直接比较。每样本方向、正负号和两端梯度均保存在 `raw/exact_motion_gradients.pt`，分组RMS/有符号均值/正负比例见六轴CSV。

中心差分epsilon=1e-3/1e-4/1e-5/1e-6，固定每类别前8个样本、每模型每seed、全部12端点坐标；3456条检查全部通过。预先固定通过规则为绝对误差≤1e-10+2e-5×最大Autograd分量；全局最大绝对误差1.37e-9（对应非零较大梯度），B/C最坏相对误差6.75e-7以内。A真实梯度接近0，依绝对容差判断，未用无意义的相对误差判失败。

另使用原4C鲁棒损失、原权重和原归一化，独立复现4C-1全部1347边。C几何满足处残余梯度/带噪初始化梯度均值为23.804%/19.645%/21.757%；精确训练相对运动为23.795%/19.746%/21.775%，数值与历史一致（差小于1e-11）。见 `audit/4c1_gradient_reproduction.json`。这不是光度梯度比例，也不是全图梯度和的比例。

纯合成精确几何没有RGB-D误差仍有残余项，且梯度通过FD，因此有充分证据将这类驱动力归于已有编码/动作等变误差，而非观测异常或Autograd故障。但不能由此直接给出最终相机优化误差的因果比例。

## 7. H3：图误差独立存在，尾部对真实残差很重要

1347条4C边全部保留；192条4B的O和权重逐条一致。按原观测质量权重Q1/Q3标高/中/低，按已有三角环统计标记105条高平移闭环关联边，未用GT误差新建异常标签。全部原始权重保持不变。4B/4C图连通和闭环统计只读复用：4C最大分量207节点，另3孤立点；有1141基本环和2075三角环，仍有42个基本环超过既定150mm。

事后训练GT仅用于独立计算观测误差，以及下述严格的向量分解；未生成新观测、筛边、选checkpoint、调阈值或优化模型：

`r_network = E(Ti O)-M(Ti O inverse(Ti))E(Ti)`
`r_observation = E(Tj)-E(Ti O)`
`r_total = r_network+r_observation`

因此平方范数还有带符号交叉项 `2 dot(r_network,r_observation)`，不能把两个范数直接相加或称两项相互独立的因果贡献。

下表C的逐边L2均值再跨三种子平均，未按观测质量重加权：

| 固定边组 | 边数 | 网络项 | 观测重新编码项 | 总动作残差 |
|---|---:|---:|---:|---:|
GRAPH_TABLE

整体原始平方能量均值：网络0.001279、观测0.038534、交互−0.000192、总0.039621。观测项/总项约97.3%；在高质量组，网络平方项约占总项91.5%，观测约5.4%，另有交互。**这些比例只是未加权原始latent平方能量的代数描述，不是冻结质量权重+鲁棒损失下的贡献，不是最终优化损失归因百分比。** 保留了交互和每seed值，见 `audit/energy_attribution_interpretation.json`。

更换为精确训练相对运动，C网络项均值仍约0.02978L2，接近观测满足处的0.02969，证明图误差不是网络闭合偏差的必要来源。但观测异常是现实图的重要并存问题，不能据纯合成残差反过来声称异常边不重要。

对B同时保存其未训练左动作的诊断分解和真正4C残差 `E_B(Tj)-E_B(Ti O)`，明确区分；A仅物理表示参考，不冒充P的SE(3) Log鲁棒残差。原始逐边CSV12123行（1347×3seed×3kind），包含所有类别、signed interaction、连续GT误差、原权重，无遗漏失败边。

## 8. 三个假设的证据等级与12个问题的回答

| 问题 | 结论 |
|---|---|
| SE(3)数学是否正确 | 当前检查支持正确，保留已有坐标、Exp/Log、Adjoint和左右转换。历史4B右候选与当前4C左适配分开记录。 |
| C是否学到近似等变 | 是，三seed均显著优于无等变监督B；但远非解析精确。 |
| C群作用是否满足组合 | 是，identity、inverse、两/三步和32步矩阵组合均保持浮点精度。 |
| 编码器还是群矩阵 | 现有编码器/训练得到的intertwining不足，不是已知群矩阵组合失效。不能进一步独断容量不足。 |
| 小/大/耦合表现 | 旋转增大最明显；大平移也增大绝对误差；相对指标分母会掩盖增长，耦合不总更差。 |
| 训练分布有缺口吗 | 有幅度×旋转轴×anchor曝光偏置，实际序列已确认；不是所有大运动缺失。 |
| 残余梯度来源 | 精确几何下仍有等变偏差，FD通过；支持编码偏差驱动。 |
| RGB-D异常是主因吗 | 不是纯模型偏差的充分解释；真实图原始平方残差尾部则主要受观测项影响。最终鲁棒优化因果份额未确定。 |
| C对B有稳定几何优势吗 | 共同左等变指标上有，且监督不同；没有新增证据证明相同观测下优化胜P/B。 |
| 是否值得重新设计结构 | 值得先重新定义准确度保证及独立研究假设，尚未证明某种具体新网络有效，不直接扩训练。 |
| 下一阶段改什么 | 优先表示/约束一致性和训练曝光协议；观测图尾部另行独立研究，不只修3DGS接口。 |
| 是否启动后续 | 不启动4C-3、预训练或3DGS。本阶段停止。 |

H1：现有模型确实未达到约束需要的等变准确度，证据强；“网络结构容量本质不足”尚未确认。当前任意MLP仅软惩罚等变，而不是架构保证。固定齐次表示上，精确左等变意味着 `unvec(S^T E(T))=P(T)K0`，K0为常数；正交基S不能增加新的独立运动信息。该数学结论已在4C-1验证，本次未新建结构。

H2：实际曝光与部署观测分布不匹配，尤其大角度的非y轴和较高耦合比例；这是可信的泛化风险。但已曝光pair仍有偏差，不能宣称仅增加训练数据便会解决。所有统计均恢复真实序列，未以可用池规模冒充曝光。

H3：观测异常和图结构风险已确认，尤其低质量/异常闭环边对真实总残差的影响。未做任何删除异常边的反事实优化，不能证明修图就能令C优于P，或指定其因果贡献率。

没有把相关性当作因果，也没有为C调整阈值、重选种子、重选teacher或损失定义。当前C的近似等变优势仍不等价于3DGS优化优势。

## 9. 保留、修改建议与最小后续实验（仅设计，未执行）

保留：已验证T_c2w/OpenCV、[rho,phi]、右乘更新、Exp/Log/Adjoint、2B左动作与4C观测共轭转换、固定P物理对照和观测生成独立性。

需要重新审视的具体环节：任意MLP的软等变惩罚没有闭合保证；重建/距离目标与等变目标权衡；物理恢复best选择能否满足将来约束精度；实际采样中幅度×方向×耦合×anchor曝光。先定义用途所需的残余梯度上限及共同诊断标准，再讨论训练。不能只增加C训练步数或用test选择新目标。

若继续当前已知齐次群动作，应先明确是否需要精确/误差可控intertwiner，以及学习量如何超出物理表示和正交换基的冗余表达。若目的只是学习度量/鲁棒性，应如实命名并用相同观测、监督与容量对照证明，不把“矩阵形式看起来Lie”本身当创新。

最小可辨识后续实验可先是**完全合成的固定相机图机制2×2因子实验**：编码闭合层面用解析A与现有冻结C；观测层面用精确合成边与预先固定、已知噪声/异常率的合成边。保留物理P和同C重新编码控制、同初值/锚/步数、预先固定评价，辨识编码偏差与观测噪声交互。真实训练GT不作为新优化边来源。需要新的明确授权，当前未进行相机优化。

只有明确结构假设后才考虑小预算、严格配对的预训练消融：采样原协议/方向幅度均衡作为因子，检查closure与残余梯度，不只物理重建损失；若比较网络结构，再另设容量/预算匹配因子，不能同时改结构、采样和损失后将收益全归因Lie。所有新规则不得据旧test决定。

独立图实验应以观测图自身的闭环与RGB-D几何质量支持鲁棒机制，不以GT误差筛边。先验证纯几何小实验再谈3DGS，目前没有进入正式训练的充分理由。

## 10. 交付与保护

结果根目录：`OUTPATH`。新增源码：`SCRIPTPATH`，配置：`CONFIGPATH`。没有改写4C-1及更早任何脚本、checkpoint、数据、配置或结果。

开始前对40657个历史文件建立SHA-256、大小、mtime_ns；结束后同一集合再核验，最终状态见 `audit/protection_verification.json` 和 `audit/delivery_verification.json`，另验证9个checkpoint、协议与所有来源指纹。仓库根没有.git，不能提供虚构git版本，使用完整来源SHA-256追踪。

要求的13项文件全部对应独立结果；另保存精确probe、每pair曝光与误差、有限差分原始数据、两端六轴梯度、图向量分解、历史梯度复现和6张诊断图。图表以三个已有教师seed统计，不是新实验训练重复。没有读取旧测试图像或用测试pose作数值诊断。完整性哈希只读检查文件字节不属于测试评价。

仅一次本次新合成probe的安全反序列化因含NumPy索引被weights_only拒绝；保留失败日志。核对本次自生成probe SHA后以受信任本地数据加载完成重试。所有历史checkpoint始终weights_only安全加载，strict state_dict通过；未改历史文件或改诊断标准。
'''
 text=text.replace('SYNTH_TABLE',table).replace('COVERAGE_TABLE','\n'.join(covrows)).replace('TRAINPAIR_TABLE','\n'.join(pairtable)).replace('GRAPH_TABLE','\n'.join(gtable)).replace('CONFIGPATH',str(CFG/'protocol.json')).replace('OUTPATH',str(OUT)).replace('SCRIPTPATH',str(SCRIPT))
 with (OUT/'diagnosis.md').open('x') as f:f.write(text)
 write(OUT/'audit/final_attribution_decisions.json',{'date':'2026-11-17','H1':'Intrinsic encoder/action mismatch confirmed; architectural capacity as unique cause not identified','H2':'Actual train exposure distribution and axis gaps confirmed; causal share not established','H3':'Observed-tail problem confirmed; can dominate raw unweighted graph energy, does not explain exact-motion bias','network_training':0,'camera_optimization':0,'Gaussian_updates':0,'GPU_used':False,'do_not_start_next_stage':True,'required_report':str(OUT/'diagnosis.md')});print('DIAGNOSIS_WRITTEN',len(text),flush=True)
if __name__=='__main__':main()
