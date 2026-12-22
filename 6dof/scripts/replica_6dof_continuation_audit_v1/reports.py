from common import *

def md(name,text):
 p=ROOT/'results'/name
 with p.open('x') as f:f.write(text)
 return p

def main():
 data=read(OUT/'audit/dataset_audit.json');rank=read(OUT/'rank_diagnosis.json');attr=read(OUT/'rank_attribution.json');mot=read(OUT/'motion_validation.json');hist=read(OUT/'audit/experiment_inventory.json');cps=read(OUT/'audit/checkpoint_inventory.json')['entries'];prior=read(IM/'summary.json');cp=rank['checkpoint'];snapshot=read(OUT/'audit/protected_before.json');nprotected=len(snapshot)
 cfg={'date':'2026-12-14','timezone':'Asia/Singapore','stage':'Replica6DOFContinuationReadOnlyAudit','authorized_root':str(ROOT),'requested_root_unavailable':'/data1/users/zhangqun/projects/LiePoseGS','CPU_only':True,'original_environment':'/data1/users/zhangqun/conda-envs/py310','no_dataset_regeneration':True,'no_MP3D_data_used':True,'replica_scenes':['office_0','office_1'],'new_outputs':str(OUT),'new_code':str(SIX/'scripts'/NS),'rank_gate':2,'rank_analysis_scope':'historicalsavedC0step100; per-scene train/val only','no_training':True,'no_existing_experiment_rerun':'Reuse existingcompleted2B/4C1/4C2/4C3audits; only missing covariance/axis/neighbor diagnostics andsix-axis/actualtrajectory checks onC0saved100new','diagnostic_configuration_recorded_duringaudit_not_claimed_preregistered':True,'no_test_pose_model_selection_or_numericdiagnostics':True,'test_metadata_integrity_only':True}
 write(CFG/'protocol.json',cfg)
 dsrows=[]
 for d in data['datasets']:
  dsrows.append('| '+('office_0 v1（拒绝）' if d['root'].endswith('_v1') else 'office_0 v2（正式）' if 'office0' in d['root'] else 'office_1（正式）')+' | '+d['root']+' | '+ '/'.join(str(d['splits'][s]['count']) for s in ['train','val','test'])+' | '+d['manifest_sha256'][:16]+'… |')
 shared='''\n本报告生成于2026年12月14日（Asia/Singapore）。用户已确认继续使用 `/data1/users/zhangqun/projects/LiePoseGS`；原指定 `/data1/users/zhangqun/projects/LiePoseGS` 在当前主机不存在。历史文件的11月日期按文件原值保留，本轮不沿用执行主机日期。只使用 Replica 数值数据，全程CPU、冻结模型，无新训练、数据生成、Gaussian或相机优化。\n\n证据根目录：`OUTPATH`。本次只读审计的结果与历史实验的结果明确分开。\n'''.replace('OUTPATH',str(OUT))
 history='# Replica-6DOF 历史与数据审计\n'+shared+r'''
## 1. 实际数据来源与坐标

Replica上游只读根目录为 `/shares/zhangqun/Camera_pose_representation/replica_dataset`，当前可访问。证据：`6dof/data/raw/replica_source.json`、原baseline配置和完整metadata。此次确认参与原6DOF相机/表示实验的场景为 **office_0、office_1**，没有在已有配置/summary里发现另一个参与场景。目录存在不代表运行过实验。

| 数据版本 | 实际处理后目录 | train/val/test | transforms SHA前缀 |
|---|---|---:|---|
DATA_TABLE

每个版本为20条完整轨迹、14/3/3条分割，共300图。v1和v2有不同的RGB/pose与manifest哈希，不能因张数一致混用。首个office_0 v1未通过坐标/clearance检查，保留作拒绝证据，正式baseline和2B/4C3使用v2。office_1沿1B独立生成的正式版本，不能误指向office_0路径。

160×120 RGB及米制深度；K=[[95.3402874,0,80],[0,95.3402874,60],[0,0,1]]。Habitat-Sim版本0.3.3；canonical world +Y up，渲染world通过记录的Rx(+90°)注册。OpenCV相机+x右/+y下/+z前，T_c2w_cv=T_c2w_GL diag(1,-1,-1,1)，像素中心(u+.5,v+.5)。`src/data/replica_dataset.py`以同一frame对象读取RGB/depth/T_c2w，不从pose.txt或[x,z,yaw]推造标签。

三个metadata逐帧900个RGB、900个depth的存在性和SHA全部匹配记录，frame ID唯一、轨迹分割互斥；schema中T_c2w/T_w2c及GL/CV转换一致。测试只作文件hash/schema/ID完整性审计，未做新分布/模型评价。正式两场景train/val的帧ID和矩阵与 `se3_deeplie_pretrain_v1/frozen_data.pt`逐元素完全一致。原划分保持不变。

不同子集必须区分：3E补样840图使RGB训练库1050图，但不属于2B/4C3 C0的原始210相机训练协议；4B/4C用office_0原始210训练RGB-D，192/1347边不是新图像集。GridCell有提案44/44与恢复正式45/45的记录；Step02最终按210/45/45恢复，不能将提案44/44指标直接合并。

## 2. 原Deep Lie阶段恢复

| 阶段 | 实际目录名（6dof/outputs下） | 运行情况及可比范围 |
|---|---|---|
| 1 | replica_6dof_baseline_v1 | office_0 v2，seed0 E0/E1/E2；旧v1拒绝capture单列 |
| 1B | replica_6dof_baseline_v1b | office_0共3seed、office_1单seed，原噪声/Oracle评价边界保留 |
| 2A | se3_deeplie_v1 | 原完整SE3表征原型、冻结GT场景机制诊断 |
| 2B | se3_deeplie_pretrain_v1 | 两场景train位姿，A/B/C seeds101/202/303、5000步；不是未知RGB位姿任务 |
| 3/3D/3E | rgb_pose_* | office_0 RGB-only及train-only补样；3E A0/A1完成，B/C按门槛未运行 |
| 4A | se3_deeplie_gs_local_v1 | E2/P/B/C单seed3000步pilot，围绕初始位姿的先验几乎无额外收益 |
| 4B | se3_deeplie_constraint_audit_v1 | 原始train RGB-D相邻192观测边，206相机、18分量；左适配与原右候选分开 |
| 4C | se3_deeplie_crossview_loop_v1 | 1347边（192+387+768），最大分量207、另3孤立；60步相机图，不是正式3DGS |
| 4C-1 | se3_deeplie_diagnosis_v1 | 9个旧checkpoint数学/梯度/闭合审计，未训练 |
| 4C-2 | se3_deeplie_equivariance_attribution_v1 | CPU归因审计，未训练 |
| 4C-3 | se3_deeplie_equivariance_improve_v1 | 首个C0 seed401 smoke执行200主步，保存100步；正式四组均未启动 |

以上真实路径、摘要、日志、配置、checkpoint schema/SHA可逐条查询本轮 `audit/experiment_inventory.json`、`history_text_inventory.json`、`checkpoint_inventory.json`。递归完整读取2188个配置/日志/JSON/MD/CSV等文本，723个张量/checkpoint归档中722个通过weights_only安全读取；唯一未安全加载的是4C-2的NumPy索引合成probe数据，不是模型权重。拒绝不安全fallback，明确记录，未虚报全部checkpoint都能安全加载。核心C0与所引用A/B/C权重strict加载通过。

## 3. 4C-3真实状态与关键证据

C0：原C模型与采样、原重建+度量+方差+等变目标；C1只改采样；C2只增额外规范化等变项；C3二者兼用。C0/C1所谓“无”是无额外项，不能删除原C已有等变项1.0。新seed计划401/402/403，同seed四组fresh初始权重匹配，历史101/202/303的初始化digest可复原。

主配置 `6dof/configs/se3_deeplie_equivariance_improve_v1/protocol.json`：5000步、batch96、Adam1e-3、无scheduler、clip10，每250步验证选共同物理恢复损失最小checkpoint。额外lambda候选已train-only校准，但没有选定；balanced计划75%ID/25%OOD，没有变成已运行结果。4C-3的2B数据版本由frozen_data SHA、配置scene_datasets和旧manifest串联核实。

实际只有C0 seed401主smoke200步，恢复分支额外2步。100步完整状态文件：

`CP_PATH`

SHA-256：`CP_SHA`。

该文件是恢复中间checkpoint，**不是best，也不是final**。200步验收失败时model/指标仍在内存，未持久化，不能把100步数值改写成200步。原traceback在 `logs/preflight.log`，断言行检查群矩阵、局部rank和covariance；本轮只读100步独立证实code有效秩告警。

原val100有效秩office_0约1.67050、office_1约1.31374，门槛2；总方差非零，局部rank6/FD通过。C1/C2/C3未运行，不是训练失败；全部12个正式5000步run均not_run_preflight_failed。耗时/峰值显存及完整loss曲线未在失败前持久化，不可编造。后续diagnosis标注“stopped-stage交付通过”，不等于正式实验通过。

## 4. 后来出现的独立分支不能当4C-3续训

MS_SE3_DeepLie（Step1A–1D.1）是解析齐次表示、局部度量、径向损失/多尺度等另行研究。Step1C明确是人工生成H与多次条件噪声观测的小任务，不是Replica图像/相机轨迹训练集，且采用[omega,v]次序；原C0是[rho,phi]，不能直接混用。其完成的训练/后续停止结论不补齐C0–C3，也不能冒充Replica真实数据6DOF收益。本轮仅把这些文件作为历史范围审计，不加载其样本进行当前数值评价。

GridCell_SE3 Step02是9种固定编码×3seed的world XYZ解码器benchmark（27run），虽然读取Replica位姿元数据，但不是完整旋转恢复或原DeepLie表征重训，另有3DOF历史源代码依赖。本轮不导入/运行该分支和其3DOF依赖；只记录正式/提案划分区别与任务边界。不能把其translation指标混入C0六自由度等变性比较。

最新历史MS Step1D.1已明确关闭当前多尺度结构路线，提出观测驱动pilot但not_run。当前续接决策必须承认这个历史停止状态，不从旧4C-3自动重启另一条已停止路线。

## 5. 本轮执行边界

保留历史3DOF和所有6DOF文件；没有读取或运行MP3D数据、pose.txt、MP3D-dev500或其[x,z,yaw]接口，没有复制相机/划分/结果。本轮新数值仅Replica现有train/val pose与C0 checkpoint；历史test指标只在审计文本中遇到，未作新评价或选择。

重复旧实验没有必要：4C-1/4C-2完整数学表复用，本次仅补C0保存100步的全协方差、510个位姿Jacobian、方向响应、邻居/collision及六轴/真实轨迹缺失检查。无optimizer.step、训练或GPU占用。完整保护结果见独立输出的 `audit/protection_verification.json`。
'''
 history=history.replace('DATA_TABLE','\n'.join(dsrows)).replace('CP_PATH',cp).replace('CP_SHA',rank['checkpoint_sha256'])
 paths=[md('6DOF_HISTORY_AUDIT.md',history)]
 mathtext='# Replica-6DOF 数学与表示审计\n'+shared+r'''
## 1. 数据确实包含完整SE(3)GT

正式office_0 v2、office_1各300个完整4×4 T_c2w、逆T_w2c，以及capture_roll_pitch_yaw_deg；相邻记录具有x/y/z与roll/pitch/yaw真实变化，并非将[x,z,yaw]扩成6维常数。

本轮train+val捕获角范围（从原metadata读取，不从T随意套Euler约定）：office_0 roll −14.00°至14.00°、pitch −19.00°至19.00°、yaw −159.28°至169.01°；office_1同样roll/pitch有完整变化、yaw −159.28°至167.28°。canonical world +Y up，局部动作应以原矩阵为准。生成源码q=RotY(yaw) RotX(pitch) RotZ(roll)，再做Habitat/GL到CV注册，因此不能把这些捕获角同通用Z-up XYZ Euler或twist的phi_x/phi_y/phi_z逐项强行等同。

GT给出完整刚体变换，不表示各轴均匀独立覆盖：高度变化较小、轨迹分组相关、旋转轴和运动幅度有曝光偏置。完整姿态信息与数据支持覆盖是两件事。

## 2. 约定追踪

| 对象 | 原Replica/2B/4C定义 |
|---|---|
| 点坐标 | 列向量，T_c2w把CV相机坐标映射到canonical world |
| 相机轴 | +x右/+y下/+z前；世界+Y up |
| se(3)次序 | [rho_x,rho_y,rho_z,phi_x,phi_y,phi_z]，米/弧度 |
| Exp | R=Exp(hat(phi)), t=V(phi)rho |
| Log | principal SO3 branch，inverse-V恢复rho，不把rho冒充最终t |
| 更新 | T_new=T_current Exp(xi)，右局部相机扰动 |
| 右相对 | Oij=Ti^-1 Tj，将j相机点映射到i |
| 左相对 | gij=Tj Ti^-1，Tj=gij Ti=Ti Oij |
| 共轭 | gij=Ti Oij Ti^-1 |
| Adjoint | [[R,hat(t)R],[0,R]]，xi_left=Ad_T xi_right |

实际相机接口 `6dof/src/cameras/se3.py` 与表示/损失/训练源码已读取并指纹化。2B损失真实调用 `model.action(relative_left(Ti,Tj),zi)`，只有C把该等变项加入总损失。4B原右候选与左适配分别记录；4C正式C用gobs=Ti Oobs Ti^-1，Oobs由RGB-D独立估计并固定，不能改用当前Tj构造观测而把约束消掉。

MS后期分支使用[omega,v]的事实已单列；它需要显式坐标换序才可比较，当前没有迁移其定义到原C0。

## 3. 原Deep Lie真实结构

P(T)=A T B，A=[I/s,−c/s;0,1]、B=diag(s,s,s,1)。物理A编码vec_c(P(T))为16维；神经B/C输入t3+R9（12维），64→64→16 SiLU MLP后乘正交S。MLP没有欧拉角编码，没有全局Log输入；decoder同形16→64→64→9，输出t3和R前两列，经Gram-Schmidt重建R。

潜空间不是六个语义独立子向量的拼接；不存在可直接切片的“平移三通道/旋转三通道”。因此本轮为各输入自由度给出控制扰动响应的16×16协方差，而不编造latent分区。各自decoder、latent基不同，不可跨模型互换。

S=exp(K−K^T)，K上三角120参数，故该**基变换生成元**反对称、S正交。左动作M(g)=S[I4⊗(A g A^-1)]S^T；正规化平移(u+Rc−c)/s保留平移旋转耦合。右动作R(h)=S[(B^-1 h B)^T⊗I4]S^T，满足反同态R(h1h2)=R(h2)R(h1)。左动作M(g1g2)=M(g1)M(g2)。不同更新次序的非交换性保持，不能交换矩阵顺序。

特别注意：整个SE(3)齐次/潜空间运动生成元**不要求全部反对称**；平移生成元本来不是反对称，center共轭也可使潜空间旋转生成元带仿射项。把所有六生成元都强制反对称，会改变当前表示定义，而非修正本项目bug。

本轮C0检查：gauge生成元反对称误差0、S正交误差约6.66e-16；六生成元的矩阵指数与实际动作最大差约8.89e-16。旧4C-1还逐项验证了36对Lie bracket及左右组合。完整群矩阵不是截断二阶近似。

## 4. 哪些正确，哪些仍不通过

群矩阵准确复合与编码器满足M(g)E(T)=E(gT)是不同条件。前者成立，后者只有近似。欧氏等变项对正交换基S不敏感，不意味着整个带平移M(g)都正交；不能混为一谈。

局部Jacobian J=dE(T Exp(Du))/du使用D=(50mm×3,5°×3)。本轮C0保存100步在两个场景全部510个train/val pose均rank6，最小奇异值全局约0.00201；条件数最差约52.85。旧4C-1的4.34对应训练完成的2B旧教师，不能当成本次早期C0的上限或回归门槛。有限差分多个epsilon通过。

global latent covariance entropy有效秩不等于J的代数秩：rank6表示局部六方向有非零响应；energy集中时，协方差和J的有效秩可低，且不同定义数值不能互代。相应阈值2保持原值。

结论：现有SE3数学接口、全6轴输入和完整R矩阵表示正确；当前C0早期编码的条件数/全局能量集中和等变偏差确实需要诊断。没有证据支持改回3DOF、改欧拉差损失、强制SE3全部反对称或混入别的数据坐标系。
'''
 paths.append(md('6DOF_MATHEMATICAL_AUDIT.md',mathtext))
 rankrows=[]
 for scene in ['office_0','office_1']:
  for split in ['train','val']:
   v=rank['scenes'][scene][split]['C0_seed401_step100'];c=v['covariance'];phys=attr['scene_split'][scene][split]['physical_embedding_covariance_reference'];rankrows.append(f"| {scene} {split} | {c['effective_rank']:.6f} | {c['largest_eigen_fraction']*100:.2f}% | {c['top2_fraction']*100:.2f}% | {phys['effective_rank']:.6f} | {v['J_summary']['condition']['max']:.3f} |")
 ranktext='# C0 latent 有效秩不足诊断\n'+shared+r'''
## 1. checkpoint与范围

分析原C0 seed401保存100步checkpoint，SHA `CP_SHA`；不是200步、best或final。没有重做smoke、续训或重建2B训练池。两个场景原始210train/45val分别分析，测试不参与。原阈值effective rank≥2，原code variance阈值1e-4，均未降低。

以原float32 eval口径复现office_0 val1.67050、office_1 val1.31374，与历史误差<1e-5。完整矩阵/谱统计使用同权重cast float64，差异仅舍入，不替换原验收值。

## 2. 完整协方差与六维局部导数

协方差Cz=(Z−meanZ)^T(Z−meanZ)/(N−1)，特征值lambda≥0，p=lambda/sum(lambda)，effective rank=exp(−sum p log p)。这是能量谱的连续有效维度，不是“非零方向个数”。保存完整16×16协方差、16个特征值、participation ratio、数值rank与对照物理编码谱。

| 样本 | C0有效秩 | PC1能量 | PC1+PC2能量 | 相同位姿物理编码有效秩 | 最大规范化J条件数 |
|---|---:|---:|---:|---:|---:|
RANK_TABLE

val的第一主成分已经占83.64%/93.32%，前两维占98.07%/99.21%；因此熵有效秩约1–2完全符合计算定义。C0的数值协方差rank并非1（val相对阈值1e-7为9/10，train为16）；没有完全变成常量，也没有在有限样本上丢尽其他维度。

全部510个局部16×6 Jacobian满秩，最小规范化奇异值约0.00201、最大条件数52.85。多个FD epsilon下误差通过1e-6既有判据，逐图六轴范数和全部奇异值在原始结果。四个位姿的历史检查被扩展到两个场景所有train/val pose，而不是选择最好视图。

## 3. 为什么局部满秩而全局有效秩不足

局部rank6只说明六个无穷小方向在该点被区分，不要求六个奇异值同量级。近似关系 Cov(E(T))≈J Cov(xi) J^T 同时依赖输入轨迹分布、轴尺度与J增益，不能由rank(J)=6推出均衡的协方差谱。对于非线性全域分布，不能把这个局部式当精确全局等式。

实测有三条解释证据：

1. **采样轨迹本身相关且验证仅三条轨迹。** 相同位姿的解析物理编码val有效秩约2.39/2.14，比train约3.66/3.72低；它没有MLP等变误差，说明数据分布本身影响谱。
2. **早期模型进一步集中能量。** 相同位姿C0的有效秩更低；从随机初始化到保存100步，val约2.19→1.67、2.46→1.31。这是同seed的两个已有状态对照，证实能量集中随这段训练发生，但不证明哪一损失项单独造成。
3. **防塌缩目标不控制熵有效秩。** 原损失是relu(.01−mean component variance)，不是lambda_min、有效秩或whitening约束。保存100步对历史第100个batch只读复算，mean variance=0.142747、方差惩罚=0；高总方差但低有效秩不会触发这一项。该值是after-step100复算，不伪称原pre-update训练日志。

精确的全局协方差within/between轨迹分解进一步显示，两个val的between-trajectory均值项分别贡献约84.83%/93.67%的trace。主导方向与轨迹分组有关，不能据此把“某latent通道”叫某个自由度，也不意味着轨迹间差异无用。

仅做描述性的逐通道方差标准化后，office_0/1 val有效秩约2.2165/1.8990；它不是修复或新验收值，原阈值仍作用于原latent covariance。正交S不改变谱，所以换基不能修复能量集中。

已有2B seed101训练完成模型在同位姿的val有效秩约2.30/2.02，只可作不同seed的历史参照，不能当seed401从100到5000的时间曲线。没有seed401后续checkpoint，无法判断当前告警是否永久；不允许用其他seed替换以宣布smoke通过。

## 4. 各自由度的“子向量”如何合法定义

当前16维MLPlatent没有六个语义独立block，且S混合所有维；不能假定前3维是位置、后3维是角度。因此不提供虚构的语义分块covariance。

替代的可检查诊断：固定全部实际anchor，对每个rho/phi轴施加±50mm/±5°右局部扰动，保存每轴响应Δz=(E(TExp(+D ej))−E(TExp(−D ej)))/2的完整16×16协方差和未中心化二阶矩；同时保存真实J的六列范数及SVD。还用各平均J方向投影原latent得到轴相关方差，明确这些方向不正交、比例不可相加作为因果分解。各自由度响应都非零，可在低能量尾部保持可辨识，解释了J满秩与全局能量集中并存。

证据：`raw/axis_response_covariances.csv`、`raw/axis_projection_diagnostics.csv`、`raw/rank_matrices.pt`、`rank_attribution.json`。

## 5. latent collision 与ID/OOD

两个场景train/val各自检查全部distinct pair，没有相同/≤1e-10或≤1e-8距离碰撞；最小值分别office_0 train0.02344、val0.02206，office_1 train0.03124、val0.00899。阈值只是数值近重合诊断，不取代rank门槛。没有精确collision不保证全SE(3)全局单射，也不意味着位置/旋转恢复准确。

以latent距离查询train邻居再事后读几何差，val邻居旋转差中位office_0约37.29°、office_1约35.56°，只能说明该早期表示在未见轨迹仍有区分/覆盖问题；并非RGB检索或未知位姿定位结果。逐帧原始相机ID和距离全部保存，不以GT选候选。

ID/OOD沿用4C-3冻结定义：目标位置在场景train包围盒，旋转到train参考集合最近角≤train留一轨迹最近角P95（30.7853°/33.4331°）为旋转ID，否则单列OOD。真实val未参与阈值设计。原3E的RGB补样、GridCell位置支持定义和MS纯合成ID/OOD不能与此混用。

C0用原始采样，C1/C3的75%ID/25%OOD只是计划，故不能将低有效秩归因于本轮尚未训练的均衡OOD方案。旧4C-3的逐类型计划/实际曝光表保留，本轮不重新生成或覆盖。

## 6. 归因及修正决策

已确认：早期latent能量集中、原方差惩罚不约束熵rank、真实轨迹协方差偏置、编码进一步压缩能量分布；六轴仍有效，数值计算和checkpoint没有明显错误。

未确认：某一个损失/采样因素导致的因果份额、早期集中是否持续、换网络/改损失/延长训练是否解决等变性。不能据相关性确定唯一原因。

**保留门槛和历史停止。没有确认可唯一修复的代码错误，也没有证实永久坍缩，因此不创建一个臆测修正分支并重跑smoke。** 若后续明确授权继续，应另建独立版本、预先冻结单因素方案，保留C0seed401作对照，验收前逐步持久化模型/日志，不能在看结果后改有效秩门槛。
'''
 ranktext=ranktext.replace('RANK_TABLE','\n'.join(rankrows)).replace('CP_SHA',rank['checkpoint_sha256']);paths.append(md('6DOF_RANK_DIAGNOSIS.md',ranktext))
 motiontext='# 六自由度运动验证：合成与Replica实际轨迹\n'+shared+r'''
## 1. 复用与新增边界

原4C-1/4C-2已完成的A/B/C群组合、六轴梯度、近pi与长链检查不重复运行，直接只读引用其报告/原始CSV。此次新增的是原C0 seed401保存100步模型缺失的单轴/连续性/实际捕获轨迹诊断。所有参数冻结，采用原SE(3)接口，无RANSAC、新观测估计、训练或优化。

## 2. 精确合成测试（不是Replica真实采样成绩）

从两场景train均匀选择8个anchor，仅副本将原舍入旋转通过原Log/Exp投影到SO(3)。测试X/Y/Z实际平移5/50/500mm；相机x/y/z轴旋转0.5/5/30/90/179.9°；精确混合、逆闭环、非交换XY/YX、大运动和三步转平组合，共480条。所有目标ID/OOD按冻结train定义标记，不用测试集。

| 数学项 | 本轮最大误差 |
|---|---:|
| Exp(Log(O))与O | 3.34e-16 |
| 多次左群矩阵与直接复合 | 4.89e-15 |
| 精确逆闭环返回原物理位姿 | 2.23e-16 |
| 六生成元指数与动作 | 8.89e-16以内 |
| 正交基生成元反对称误差 | 0 |
| S^T S−I | 6.67e-16 |

原4C-2更长32步矩阵复合误差约3.72e-13，与浮点累计范围一致，不重复当成新训练收益。非交换XY和YX对应不同真实终点，正确顺序保持；不能以错误交换顺序评价网络失败。

单轴编码等变误差均非零，幅度和方向影响明显，近pi和大耦合较差；完整值在 `raw/new_six_axis_synthetic_motion.csv`。没有调整阈值要求C0“通过”。矩阵层通过不代表网络学得可靠闭合。

运动连续性用固定train anchor、多个epsilon的输入响应与已审计J线性化比较，数值有限且误差随epsilon缩小；输入是完整R矩阵，不使用Euler角差。原principalLog在精确pi有cut，nearpi矩阵编码连续不能证明Log跨cut全域可微。

## 3. 真实Replica捕获轨迹验证（不混用合成结果）

仅使用已有office_0/1 train/val的原始相邻捕获pose。train每场景14×14=196条，val每场景3×14=42条，共476条；帧ID/轨迹ID、真实相邻右相对O=Ti^-1Tj均保留。这里GT只作冻结模型的数值评价，不作为新RGB-D观测或训练目标。

对真实单步比较E(Tj)和M(Tj Ti^-1)E(Ti)，再从各轨迹首帧连续运输至后续真实捕获帧。单步feature RMS全体均值约0.02244、中位0.02180、p90 0.03126，证明该早期C0并非精确等变；这些是latent数值误差，不是米/角度或图像渲染指标。

连续多步误差按各真实轨迹与步数完整记录，不强行声称每条单调累计。群作用精确复合，只运输latent不重编码时依赖净终点；编码闭合误差与轨迹范围相关，不能将变化归因于群矩阵逐步失效。见 `raw/real_Replica_trajectory_motion.csv` 和图。

4B/4C已有RGB-D观测另外是192/1347边，其误差包含测量异常；本轮不重估、不筛边或调权，复用既有质量/闭环统计。真实GT相对运动诊断不能被当作独立GT-free观测优化实验证据。

## 4. 验证结论

- SE3 Exp/Log、左右关系、非交换组合和群矩阵指数层通过。
- 六轴输入均可微且非零，已有原始数据包含完整6DOF。
- **C0编码器等变性只有近似，未满足可宣布问题解决的证据；其历史smoke仍失败。**
- 现有完整2B教师C相对无等变监督B的数值优势不能推到当前早期C0，也不能推到P/B/C的3DGS位姿优化优势。
- 本轮没有生成新数据集、训练网络、优化相机、更新Gaussian或跑测试。所有人工运动明确标合成，实际trajectory结果明确标真实捕获。
'''
 paths.append(md('6DOF_MOTION_VALIDATION.md',motiontext))
 continuation='# Replica-6DOF 继续实验决策报告\n'+shared+r'''
## 结论

**本轮完成继承审计与补充诊断，不开始新的正式训练，也不重跑smoke。** 原4C-3没有通过预设smoke门槛；现有证据确认早期能量集中而非恒定编码，但没有匹配seed401后续状态证明告警会消失，也没有明确的单因素代码修复可以据此放行。

保留原effective rank门槛2、原5000步/seed401–403计划、原210/45/45数据划分和全部旧checkpoint。没有把未完成C1/C2/C3标成训练失败，没有引用MS或GridCell成绩补齐正式四组指标。

## 最终九项回答

1. **实际场景**：Replica office_0正式v2与office_1的1B处理版本。office_0 v1是拒绝证据，不用于正式比较；上游根与所有图像/完整pose映射已恢复。没有使用MP3D或其他数据。
2. **4C-3执行**：C0 seed401 smoke主步200，恢复测试额外2步；只保存100步checkpoint。200步现场未持久化，100步val有效秩1.67050/1.31374，低于2；C1/C2/C3与所有正式5000步run未执行。
3. **有效秩不足**：val covariance前两PC占98.07%/99.21%，能量集中；轨迹分布本就相关，早期模型进一步强化集中，原平均方差下限不约束有效秩。已确认这些现象，尚未定位损失/采样的唯一因果因素或证实永久坍缩。
4. **完整6DOF是否正确**：是，数据有三平移与完整SO3、捕获roll/pitch/yaw变化。T_c2w/OpenCV/Y-up、[rho,phi]、右局部更新、左右共轭和Adjoint正确。不要混入后期MS的[omega,v]排序或任何3DOF定义。
5. **六轴是否有效**：本轮C0在两个场景全部510个train/val位姿J rank6，最小奇异值约0.00201（50mm/5°单位），FD通过。局部条件数最差52.85，不能拿完整2B模型旧4.34上限套给早期C0。
6. **等变性是否通过**：群矩阵组合/指数/逆与解析接口通过；学习编码器闭合仍非零，真实捕获trajectory也有偏差。不能宣布Deep Lie等变性问题已解决。
7. **是否开始正式训练**：没有，GPU未占用、optimizer steps=0、相机/Gaussian更新=0，未训练RGB/DeepLie或新分支。
8. **新增文件**：根results下五份要求报告；独立代码在 `CODEPATH`，原始诊断与图在 `OUTPATH`，配置在 `CONFIGPATH`；旧目录只读。
9. **最应做什么**：先把早期低有效秩、局部可辨识性、最终约束用途分开，以独立新版本明确单因素恢复/修正假设、预先冻结验收时点与完整日志，再决定是否授权smoke。不得直接继续5000步或因为告警不永久就降低门槛。长期几何优化也要承认RGB-D异常尾部与旧C闭合偏差，优先独立观测/公共物理基线，不能绕过历史MS路线停止结论。

## 已确认、未确认及可执行边界

已确认：路径迁移请求与实际环境不同，用户明确选择shares2；正式Replica处理数据可完整加载、hash一致；历史记录未显示新的正式C0–C3训练；C0低有效秩可复现，局部六轴非零；无有限样本数值collision；方差损失不能保障熵rank。

未确认：100步低有效秩是否随训练恢复、原门槛在早期的预测能力、改权重/采样/网络能否独立解决问题、任何新方案是否改善实际3DGS。不能用新阈值、未授权训练或旧test试错回答。

用户“若代码错误或表示坍缩则独立修正分支”的前提当前没有获得足够明确的单因素修复证据：全局低有效秩不等于常量或六轴断裂。已知原smoke日志落盘不及时是历史工程缺陷，足以要求未来先修logging，但它不会解释/修复低秩，也不构成重跑已有smoke的理由。

当前根目录没有可用Git工作仓库信息，不伪造commit/修正分支。若以后明确数学/代码缺陷，先以新独立版本实现一个改动、保留原C0对照、预先保存每验收前checkpoint及每步loss/时间/显存，再按用户授权smoke；本轮只是报告此方案，没有实施更改或新训练。

## 完整性与可追溯性

原保护集合NUMFILES个历史普通文件（3dof、6dof、results、configs、ms_se3_deeplie），开始前保存SHA-256/大小/mtime，结束核验见 `OUTPATH/audit/protection_verification.json`。新结果只允许三个独立命名空间及要求的五份根报告。核心C0 SHA `CP_SHA`、旧A/B/C权重和metadata来源在inventory/manifest中保存。3dof仅字节保护，没有作为数值/训练数据源。

图表完整来源CSV/PT：全协方差谱、各轴控制响应、每帧Jacobian及FD、全部latent近邻、精确合成与真实trajectory分开。既有数值与本次补充数字来源分别标明，未用测试GT选参或新评价。

最终交付校验见 `OUTPATH/audit/delivery_verification.json`。交付通过表示审计文件可读且历史受保护，不表示smoke或正式训练通过。
'''
 continuation=continuation.replace('CODEPATH',str(SIX/'scripts'/NS)).replace('OUTPATH',str(OUT)).replace('CONFIGPATH',str(CFG)).replace('NUMFILES',str(nprotected)).replace('CP_SHA',rank['checkpoint_sha256']);paths.append(md('6DOF_CONTINUATION_REPORT.md',continuation))
 write(OUT/'summary.json',{'stage':'Replica6DOFContinuationAudit','date':'2026-12-14','status':'complete_readonly_diagnosis_stop_beforetraining','confirmed_project_root':str(ROOT),'requested_project_root_missing':'/data1/users/zhangqun/projects/LiePoseGS','user_approved_shares2':True,'Replica_scenes':['office_0','office_1'],'official_datasets':[d for d in data['datasets'] if d['same_source_official_2B']],'historical_C0_checkpoint':cp,'historical_C0_sha256':rank['checkpoint_sha256'],'smoke_passed':False,'formal_training_started':False,'new_smoke_started':False,'new_optimizer_steps':0,'GPU_used':False,'history_texts_read':2188,'archive_safe_loads':{'total':len(cps),'passed':sum(x['safe_load']=='passed' for x in cps),'blocked_safe_format':sum(x['safe_load']!='passed' for x in cps)},'C0_validation_effective_rank':{s:rank['scenes'][s]['val']['C0_seed401_step100']['covariance']['effective_rank'] for s in ['office_0','office_1']},'C0_Jacobians':{'count':510,'all_rank6':True,'FD_passed':True,'max_condition':max(rank['scenes'][s][sp]['C0_seed401_step100']['J_summary']['condition']['max'] for s in ['office_0','office_1'] for sp in ['train','val'])},'rank_gate_unchanged':2,'main_cause_supported':'Energy concentration plus trajectory covariance anisotropy, reinforced in earlyC0; averagevariance floor doesnotguaranteeentropyrank. Not confirmedpermanentcollapse or unique causal trainingfactor.','mathematical_interfaces_correct':True,'neural_equivariance_exact':False,'new_synthetic_diagnostic_rows':mot['synthetic_rows'],'new_actual_Replica_trajectory_diagnostic_rows':mot['real_trajectory_rows'],'reports':[str(p) for p in paths],'historical_protected_count':nprotected,'decision':'Do not rerun/continueformaltraining; keepfailedsmokegate and planindependent singlefactor version onlyonnewauthorizationandevidence','limitations':['No original200stepstate/log numerics, saved100only','No globalinjectivity guarantee fromfinitecollisioncheck','MSsynthetic andGridCelltranslationonly benchmarks distinct, notC0C1C2C3results','Test onlycounts/schema/hash integrity, no newmodel evaluation']})
 print('FIVE_REPORTS_WRITTEN',len(paths),'historyprotected',nprotected,flush=True)
if __name__=='__main__':main()
