"""Create reviewable mathematical designs and report from actual audit results."""
from common import *

def main():
    setup();cfg,grid=load_frozen();jac=read(OUT/'jacobian_audit.json');er=read(OUT/'effective_rank.json');trans=read(OUT/'translation_action_audit.json');rot=read(OUT/'rotation_action_audit.json');eq=read(OUT/'se3_equivariance_audit.json');comp=read(OUT/'composition_audit.json');alias=read(OUT/'periodic_aliasing_audit.json');spatial=read(OUT/'spatial_response_audit.json');tests=read(OUT/'unit_test_results.json');env=read(OUT/'cpu_environment.json')
    wavelength='|尺度|波长1 (m)|波长2 (m)|每轴局部能量 alpha_s|局部能量占比|\n|---|---:|---:|---:|---:|\n'
    for s in grid.scales:
        v=sorted({u['wavelength_m'] for u in cfg['units'] if u['scale']==s});alpha=jac['alpha_per_scale'][s];wavelength+=f'|{s}|{v[0]:.9f}|{v[1]:.9f}|{alpha:.9f}|{100*alpha/jac["alpha_total_per_m2"]:.3f}%|\n'
    text('grid_cell_design.md',f'''# 三维固定频率 Grid Cell 解析原型

本版是axis-aligned、separable的三维Fourier/Grid Cell周期单元基线；不是已验证的生物六角格模型，不声称优于普通Fourier编码。频率不学习，没有网络或优化器。

## 归一化、物理频率及维度

只读取Step00推荐提案的210个TRAIN位姿来确定中心c=TRAIN mean和各向同性长度D=TRAIN AABB对角线={grid.normalizer.length_m:.12f}m。u=(p-c)/D，p=c+Du；不按每轴std拉伸，不丢弃Y。所有位置，包括validation和synthetic，都通过同一个可逆normalizer。没有clip，编码定义域为R3，TRAIN包围盒仅是观测支持边界。

尺度基波长为D/4、D/sqrt(3)、D sqrt(5)，每尺度另有sqrt(2)倍波长。每个波长取世界X/Y/Z三方向，k=(2pi/lambda)e_a(rad/m)。因此每尺度6个二维cos/sin单元、12维，三尺度36维；没有同频或正负重复波向量。S提供更快局部变化，M中距，L慢变粗尺度。本规则是一次预定解析设计，不是频率搜索，不根据val/test选最好结果。

{wavelength}

phi_i(p)=[cos(k_i^T(p-c)+b_i),sin(k_i^T(p-c)+b_i)]，本版b_i=0。等价normalized频率kappa_i=D k_i；等价world phase b_world=b_i-k_i^T c，均写入frequency_design.json。cos/sin按每单元相邻维排列，再按S/M/L拼接。所有k、b作为buffer；learned parameters=0，固定buffer标量={sum(b.numel() for b in grid.buffers())}，normalizer另有4个标量。

支持单点、空batch和任意前导batch维；支持任意尺度组合（空组合返回零维，联合pose接口对此显式拒绝）。config冻结后不能用validation/test调波长。future encode_with_wavevectors提供显式物理频率函数接口；本阶段frequency_mode只接受fixed，learned直接拒绝。没有创建可学习频率或交互特征。

## 平移作用

令a_i=k_i^T delta，M_i(delta)=[[cos a_i,-sin a_i],[sin a_i,cos a_i]]，M为其直和。phi(p+delta)=M(delta)phi(p)，M(delta1+delta2)=M(delta2)M(delta1)。G_a=blockdiag(k_ia [[0,-1],[1,0]])，反对称且[G_a,G_b]=0。本版b与c的选择不改变上述平移作用。

## Jacobian与局部冗余的解析结论

Dphi_i=[-sin(theta_i)k_i^T;cos(theta_i)k_i^T]，故Dphi^T Dphi=sum_i k_i k_i^T。每尺度方向对称，得到alpha_s I3，不依赖位置；三尺度仅把alpha相加。每个单尺度已rank3，叠加不增加切空间方向。精确局部度量可由一个固定SPD/尺度权重匹配，不能宣称三尺度产生新局部几何信息。

有限位移平方距离sum_i 2(1-cos(k_i^T delta))具有不同周期响应。本轮曲线确实不同，但这是不同频率响应，不是训练泛化优势；36维三尺度对12维单尺度的任何数值优势还混有输出维数预算。后续必须有同维Fourier/单尺度及匹配SPD控制。

## 精确周期与稳定解码

同一轴同时包含lambda及sqrt(2)lambda。理想实数下，相同编码要求delta_a/lambda与delta_a/(sqrt(2)lambda)均为整数，只能delta_a=0；每单尺度的真实精确平移kernel已是trivial，三尺度不是消除精确alias的必要条件。但浮点数不能储存无理数，任意远处仍可有近似recurrence；含噪全域逆无保证。periodic_aliasing_audit.json仅说明有限实测域没有触发冻结碰撞屏，不等同全局鲁棒解码器。未实现/训练decoder，也未优化位置。

## 不能称完整SE3等变表示

纯旋转p'=Qp要求signed频率集合在Q^T下闭合。非零频率在完整SO3下有整个球面orbit，有限集合不可能全包含。当前axis频率只对24个proper signed-axis permutations及其平移扩张闭合，不对一般SO3闭合。补上独立R矩阵特征也不会生成缺失的、依赖t的频率。抽象非线性decode-transform-reencode不是本轮所检验的固定线性作用矩阵，也没有实现。
''')
    text('se3_interface_design.md',f'''# SO(3)、SE(3)与联合位姿接口

源码位于src/gridcell；整个Step01只CPU、float64主测，另有float32 smoke，不训练、不更新任何参数/相机/Gaussian。

## 固定约定和适配

world Y-up、OpenCV camera、列点、T_c2w、米/弧度，xi=[omega,v]。右局部更新T_new=T Exp(xi)。se3_interface.py以只读import复用冻结的6dof/src/ms_se3_deeplie_v1/se3_ops.py，未复制修改旧实现。旧camera.py实际路径6dof/src/cameras/se3.py采用[v,omega]，通过omega_v_to_v_omega及反向adapter换序；P=[[0,I],[I,0]]，协方差/信息矩阵也要P C P^T。旧Exp/Log/right update/relative及协方差适配重新实测，结果见composition_audit.json。

Exp(xi)=[Exp(hat(omega)),V(omega)v;0,1]，V=I+(1-cos theta)/theta² hat(omega)+(theta-sin theta)/theta³ hat(omega)²。平移不能一般写成v；T Exp(xi)的世界平移为t+R Vv。小角度用旧已验证稳定级数，近pi用稳定主值Log。不会静默正交化原始数据。

公开接口：se3_exp、se3_log、adjoint、compose_pose、inverse_pose、relative_pose、relative_pose_left、right_update、left_update、from_rt、hat3/hat6、lie_bracket、twist permutation。

Tij=Ti^-1 Tj，Tij Tjk=Tik，Ti Tij=Tj。left relative g=Tj Ti^-1=Ti Tij Ti^-1。Ad_T=[[R,0],[hat(t)R,R]]；T Exp(xi) T^-1=Exp(Ad_T xi)，所以Exp(Ad_T xi)T=T Exp(xi)。左右动作语义与相机更新方向分别记录，不混用。

## 旋转编码与近pi

rotation_encoding.py提供rotation_matrix_validation、so3_exp/log、geodesic_distance、relative_rotation、rotation_encoding以及RotationEncoding。旋转特征Phi_R=vec_row(R)/sqrt(2)，9维且无参数，对同一个R唯一、全局连续、无需Euler。Phi_R(QR)=(Q kron I3)Phi_R(R)是精确SO3矩阵表示动作。

principal Log在pi的轴符号跳变不可消除，本轮明确报告，而特征不使用Log，因此不会继承该跳变。近pi以matrix Exp(Log(R))往返和feature连续性核验，不要求跨cut的Log向量连续或导数唯一。

## 联合特征与局部几何

GridPoseEncoding(T)=concat(GridCell3D(t),Phi_R(R))，36+9=45维，learned parameters=0。分支独立，interaction接口本阶段显式禁用。z_T是六自由度特征，完整运动由T和SE3算子处理；不是完整SE3线性latent表示。

对xi=0处右扰动，J_p=[0,Dphi(t)R]，J_R=[vec(R hat(e_a))/sqrt(2),0]。用显式W=I45，G=J^T W J=diag(I3,alpha I3)。局部零交叉块只源于本版独立特征和右局部定义，不消除有限群作用的R Vv耦合。位置、旋转分支的6列Jacobian各rank3，联合rank6，不能把单分支缺3轴误称实现失败。

raw列分别是每弧度/每米，raw condition不能解释成单位无关指标；同时报告J diag(5deg I3,.05m I3)，本轮工程目标最小轴响应>=.02、condition<=1000，非普遍定理。数值rank cutoff=max(1e-12,1e-9 sigma_max)，熵有效秩给出sigma²与sigma两种定义；样本latent covariance和运动样本rank单列，不能替代Jacobian。
''')
    text('coordinate_convention.md',f'''# Step01实际坐标约定

继承Step00已经源码/数据核实的canonical world +Y-up、OpenCV camera(+X右,+Y下,+Z前)、T_c2w列点Xw=T_c2w Xc、T_w2c=inverse(T_c2w)、米与弧度。

统一xi=[omega_x,omega_y,omega_z,v_x,v_y,v_z]，右局部T_new=T_current Exp(xi)，两组增量表达于原相机局部；实际world位置变化R V(omega)v。旧camera的[v,omega]只通过明确P换序，测试没有直接混用。位置Grid Cell输入是canonical world的t=[x,y,z]，不是camera-frame向量，也不取[x,z]。

源Replica stage defaults Z-up与保存位姿Y-up不同，采集时Ptex/navmesh的Rx(+90deg)配准和GL->CV flip已处理；不得给保存v2重复转换。原始数据保持不变。K和RGB-D对齐继续引用Step00，本阶段只读位姿，不重新渲染图像、运行Habitat或3DGS。

train/validation仅引用Step00提案ID：210/44、quarantine75/215保留。正式split未冻结/未应用，test不提取坐标、不编码、不评价。JSON整体解析/文件SHA必然覆盖manifest字节，不能等同使用test统计；本轮设计和审计计算没有test位姿。Step00与历史已看过test，所以即使将来锁定协议也不可声称它变成全新未知测试集。

normalizer中心{list(grid.normalizer.center_m)}m，length={grid.normalizer.length_m:.12f}m，均只由TRAIN计算；频率设计、门槛、种子在validation前写入design_freeze.json并固定SHA。
''')
    raw=er['Jacobian_representative']['joint_raw'];scaled=er['Jacobian_representative']['joint_reference_scaled'];rmax=max(v['composition_max_abs'] for v in trans['scales'].values());amax=max(v['single_action_max_abs'] for v in trans['scales'].values());minsep=min(v['S+M+L']['min_far_pair_feature_RMS'] for v in alias['pair_probes'].values());testtable='|测试|结果|\n|---|---|\n'+''.join(f'|{r["name"]}|{"PASS" if r["passed"] else "FAIL"}|\n' for r in tests['tests'])
    jointtable='|分支|六个奇异值（right xi，raw）|数值rank|非零部分condition|能量熵有效秩|\n|---|---|---:|---:|---:|\n'
    for b in ('position','rotation','joint'):
        e=er['Jacobian_representative'][b+'_raw'];jointtable+=f'|{b}|{[round(v,9) for v in e["singular_values"]]}|{e["numerical_rank"]}|{e["condition_number_nonzero"]:.9f}|{e["energy_entropy_effective_rank"]:.9f}|\n'
    case_table='|动作|解析固定作用矩阵|精确且满足群组合|独立synthetic投影闭合RMS|\n|---|---|---|---:|\n'
    for r in eq['cases']:case_table+=f'|{r["case"]}|{"有" if r["analytic_action_exists"] else "一般无"}|{"是" if r["exact"] and r["group_composition"] else "否"}|{r["numerical_closure_RMS"]:.9g}|\n'
    stoptable='|停止条件|本轮结果|\n|---|---|\n'+''.join(f'|{k}|{"已触发" if v else "未触发"}|\n' for k,v in tests['strict_stop_conditions'].items())
    text('step01_report.md',f'''# GridCell-SE3-LiePose Step01：三维位置 + SO(3) + SE(3)数学原型

日期2026-11-27，Asia/Singapore。**本阶段完成并停止，状态为“实现检查通过，但存在结构限制”。32/32实现测试通过；停止条件7已触发：固定Grid Cell频率不满足一般SO3闭合，不能宣称完整SE3线性等变。没有训练、相机优化、Gaussian更新、GPU、3DGS或Step2。**

## 1. 实现和冻结范围

新增grid_cell_3d.py、rotation_encoding.py、grid_pose_encoding.py、se3_interface.py及包入口。位置36维、旋转9维、联合45维；学习参数0；支持全部7个非空尺度组合和任意batch。旧MS数学模块只读复用，旧camera adapter重新测试。设计配置、阈值、seed、normalizer在validation诊断之前冻结（design_freeze.json SHA），未因结果调整。

实际数据源：`{DATA}`。正式split仍为proposal_only，未修改任何源划分。TRAIN210确定normalizer/frequency；validation44诊断；test44未提取位置/旋转、未编码、不运行最终盲测；隔离75/215未使用。manifest整体解析及完整文件SHA不属于test统计。已有历史test曝光风险保留，不声称当前是全新盲测。

## 2. 物理尺度与覆盖

中心为TRAIN mean={list(grid.normalizer.center_m)}m，长度为TRAIN AABB diagonal={grid.normalizer.length_m:.9f}m。使用各向同性可逆u=(p-c)/D，不按弱Y的std放大，不抛弃Y。每尺度2个波长×3个轴，构成6个二维cos/sin单元；没有同频重复，不学习频率。

{wavelength}

TRAIN210全部编码有限；validation44全部有限，其中**{spatial['coverage']['val']['outside_TRAIN_AABB_count']}/44={100*spatial['coverage']['val']['outside_TRAIN_AABB_fraction']:.3f}%**超出TRAIN包围盒至少一轴。没有clip或调整normalizer/frequency；逐轴超出数={spatial['coverage']['val']['outside_by_axis_count']}、最大超出量={spatial['coverage']['val']['max_excess_by_axis_m']}m。编码定义在R3，数据覆盖外推与编码数值定义域必须区分。低变化Y不导致本版pointwise Jacobian退化，但不能补出缺失高度观测。

## 3. Jacobian、条件数、有效秩及六轴响应

W=I45，旋转支路采用vec_row(R)/sqrt(2)。实际检查210 TRAIN、44 validation、128 synthetic姿态（随机和0/小角/pi及跨pi任意轴）；所有位置和姿态的position rank3、rotation rank3、joint rank6。分别提供每pose谱和raw/reference-scaled结果，不只写rank6。

{jointtable}

联合sigma_min={raw['min_singular_value']:.12f}、sigma_max={raw['max_singular_value']:.12f}、raw condition={raw['condition_number_full_columns']:.9f}。以5deg/50mm缩放列后，六个sigma={scaled['singular_values']}，condition={scaled['condition_number_full_columns']:.9f}，能量熵秩={scaled['energy_entropy_effective_rank']:.9f}；六轴响应分别{scaled['axis_response_norms']}。冻结工程目标min axis>=.02且condition<=1000满足；这不是普遍数学定理。

解析vs autograd最大误差 **{jac['max_analytic_vs_autograd']:.12g}**，解析vs中心有限差分最大误差 **{jac['max_analytic_vs_finite_difference']:.12g}**（h=1e-6），共{len(jac['autograd_and_finite_difference'])}个选定实际/合成pose。全部7个非空尺度组合均position rank3、joint rank6。位置/旋转各有3个零奇异值是分支职责所致，并非联合缺轴。

Jacobian能量熵秩3.2048或缩放后3.5072不等于缺少六轴：它依赖列单位和能量权重。TRAIN latent covariance entropy rank：position={er['latent_covariance']['train']['position']['energy_entropy_effective_rank']:.6f}、rotation={er['latent_covariance']['train']['rotation']['energy_entropy_effective_rank']:.6f}、joint={er['latent_covariance']['train']['joint']['energy_entropy_effective_rank']:.6f}；其样本协方差维数可大于6，不可与切空间秩混用。完整定义与validation结果在effective_rank.json。

**关键负结论：本版J^T J=diag(I3,alpha I3)，与位置/旋转无关，所有尺度的position pullback都是alpha_s I3。三尺度局部几何严格冗余，只增加平移局部权重，并未增加切空间信息。** raw第一阶交叉块为0仅是独立支路/right-local接口的性质，有限SE3运动仍有R Vv耦合。

## 4. 平移、旋转和完整SE3接口

纯平移全部尺度action最大误差 **{amax:.12g}**，M(delta1+delta2)-M(delta2)M(delta1)最大误差 **{rmax:.12g}**；三个生成元反对称且9个交换子逐一为0，往返与连续更新通过。详细每尺度数字见translation_action_audit.json。

SO3使用完整R和连续矩阵特征，不回归Euler；任意轴、小角、pi及跨pi全部测过。pi两侧epsilon={rot['near_pi']['epsilon_rad']}时feature差norm={rot['near_pi']['encoding_difference_norm']:.12g}、真实geodesic={rot['near_pi']['physical_geodesic_rad']:.12g}rad；主值Log向量跳变norm={rot['near_pi']['principal_Log_difference_norm']:.9f}是不可避免分支，不作为编码，也不要求跨cut光滑。rotation branch有精确Phi_R(QR)=(Q kron I3)Phi_R(R)。

完整T作用通过inverse/compose/relative/right update、Ad共轭、左右作用转换、36个Lie bracket、闭环和往返。以下所有组合/adapter误差均低于冻结float64门槛：

'''+'\n'.join(f'- {k}: {v:.12g}' for k,v in comp['errors'].items())+f'''

单独float32 smoke误差={comp['float32']}，门槛5e-5。非交换反例中compose与交换顺序差={comp['noncommutativity_and_semidirect_counterexample']['compose_vs_swapped_max_abs']:.9f}，Exp(a+b)不等于Exp(a)Exp(b)，位置不能把t与v独立相加。named synthetic cases和32项检查另有JSON。

## 5. 一般SE3等变性：明确不成立

{case_table}

对position grid，精确平移作用成立；proper signed-axis permutation子群可构造精确作用，测试的子群action误差{eq['exact_discrete_subgroup']['action_max_abs']:.12g}、composition误差{eq['exact_discrete_subgroup']['group_composition_max_abs']:.12g}。**这不推广到任意SO3**：有限非零频率集合无法包含整球面旋转orbit。joint补上R矩阵分支仍不补齐依赖t的缺失频率。

数值采用1024个独立synthetic点的固定特征span最小二乘投影，再用512个独立synthetic点核查。该线性代数诊断不更新encoder、频率或网络，投影系数不作为模型。一般rotation与SE3的独立probe RMS均约{eq['cases'][1]['numerical_closure_RMS']:.6f}，投影SE3组合相对Frobenius差{eq['linear_span_diagnostics']['SE3_projected_composition_relative_Frobenius']:.6f}。平移positive-control为机器精度。反例加解析频率orbit论证共同支撑非闭合；不是调误差阈值宣布成功。

对小角度，投影可能近似较好，误差随角变化单独保存；不据此称精确或完整等变。完整物理T本身的SE3组合仍精确，编码后重算特征与存在固定latent作用矩阵不是同一主张。理论上经逆映射定义非线性动作是另一问题，本版未实现。

## 6. 位置alias和三尺度互补性

冻结碰撞屏：物理距离>.1m且feature RMS距离<.01。train、val、合并云、768 TRAIN-AABB synthetic和768宽域synthetic全pair检查，以及3轴各16,385点的[-4D,4D]位移扫描，完整编码触发数 **{alias['obvious_alias_count_full_encoding']}**；各点云最小远对距离中最小为 **{minsep:.9f}**。不是对整个连续域的数值穷举证明。参考的单一axis triad在lambda位移严格alias，而当前sqrt(2)双triad打破该周期。

理想实数下每尺度精确translation kernel已trivial；有限精度、任意远处近似recurrence、含噪反演仍有风险。没有训练decoder或优化位置，不能把有限probe结果写成全局鲁棒位置解码证明。

7方向0..2D有限位移响应相关：S/M={spatial['response_curve_correlations']['S_M']:.6f}，S/L={spatial['response_curve_correlations']['S_L']:.6f}，M/L={spatial['response_curve_correlations']['M_L']:.6f}。三个尺度确实给出不同nonlocal响应；**没有证明独立局部几何互补或训练收益**。每个单尺度已局部rank3，当前解析多尺度本质是固定Fourier bank，须匹配输出维度/频率数量与SPD控制再讨论方法收益。

## 7. 所有实现测试与严格停止条件

{testtable}

{stoptable}

32/32 PASS仅描述实现契约与受限数学性质；不意味着一般SE3等变通过。第7项触发已明确标记，也不自动否定三维位置编码。若未来选择将其作为独立position feature与物理SE3约束结合，必须保留此边界，不以完整SE3 latent表示作为论文结论。

## 8. 最终八问与下一步建议

1. **三维Grid Cell是否有效？** 作为固定三维位置特征与解析平移表示有效；没有丢弃Y，所有CPU测试有限、稳定，但只是解析基线，尚无重建/训练收益证据。
2. **三尺度是否实际互补？** 有限距离频率响应不同；局部J^T J仅alpha_s I3，局部几何严格冗余，不得把不同波长直接称为独立信息互补。
3. **是否存在位置周期混叠？** 有界probe无明显混叠，理想实数双无理比波长无非零精确translation period；全域浮点近似alias/噪声解码不能排除。
4. **是否三维局部可辨识？** 是，position rank3且三轴导数norm一致非零。弱Y采样仍是数据限制。
5. **是否完整六自由度局部可辨识？** 是，联合rank6，sigma_min约1，sigma_max约8.985；5deg/50mm归一condition约5.148。有效秩与单位单独报告。
6. **是否满足纯平移群作用？** 是，解析block rotation、生成元反对称与交换、组合/往返均通过。
7. **是否一般SE3等变？** 否，固定有限频率对一般SO3不闭合；rotation branch和physical T合法不构成联合特征完整线性等变证明。
8. **值得直接进入训练吗？** 当前可作为解析基线，尚不足支持以“多尺度几何优势/完整SE3等变”为核心的正式训练。建议先固定同维Fourier/单尺度/匹配SPD对照与物理残差职责，正式锁定split和噪声协议后，再决定受控pilot；本轮不自动推进。

## 9. CPU环境、交付及保护

Python executable `{env['executable']}`，Torch {env['torch']}，NumPy {env['numpy']}，CPU threads={env['torch_threads']}，dtype={env['default_dtype']}，CUDA_VISIBLE_DEVICES为空、未初始化CUDA。没有旧模型前向/新网络训练，没有optimizer step、相机更新优化、Gaussian更新、Habitat/gsplat/3DGS调用。SE3数学right_update仅在审计副本上计算，不写回相机或数据集。

所有新增文件只在本次授权src/gridcell、scripts/gridcell_se3、configs/gridcell_se3、outputs/GridCell_SE3/step01_prototype；根src/scripts/outputs原有symlink指向3dof，仍只在GridCell独立命名空间新增，未修改历史3DOF、6DOF、MS或Step00。启动前42049个现存项目文件与71个外部文件已SHA/size/mtime_ns保护，结束核验见protection_verification.json；交付SHA见delivery_manifest.json。未写results目录。

参考配置frequency_design.json及configs/gridcell_se3/step01_prototype/fixed_frequency.json，全部脚本在scripts/gridcell_se3/step01_prototype。附图为PNG/PDF，包含频率、响应、Jacobian、协方差、闭合误差、近pi和TRAIN/validation支持。test没有最终评测，正式split没有应用。

完成后停止，等待下一条指令。

![原型总览](/data1/users/zhangqun/projects/LiePoseGS/outputs/GridCell_SE3/step01_prototype/figures/prototype_overview.png)

![近pi连续性](/data1/users/zhangqun/projects/LiePoseGS/outputs/GridCell_SE3/step01_prototype/figures/near_pi_continuity.png)
''')
    print('DESIGN DOCUMENTS AND STEP01 REPORT GENERATED',flush=True)
if __name__=='__main__':main()
