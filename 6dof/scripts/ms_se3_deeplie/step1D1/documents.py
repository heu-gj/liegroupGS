"""Evidence-based decisions and non-executable next-pilot designs."""
from common import *

def main():
    setup();eq=read(OUT/'structural_equivalence_audit.json');decision=read(OUT/'multiscale_decision_lock.json');graph=read(OUT/'graph_information_audit.json');evidence=read(OUT/'historical_evidence_extract.json');summary=read(OUT/'equivalence_summary.json');res=read(OUT/'se3_residual_numeric_audit.json')
    text('A_mathematical_recovery.md',r'''# A的准确恢复及等价性边界

以Step1D.0实际`candidates.py:a_feature/points`为准，未改该源码。T=[R,t;0,1]∈SE(3)，列向量T_c2w；xi=[omega(rad),v(m)]，t=V(omega)v。三个固定点（m）为p1=(.05,0,0),p2=(0,.2,0),p3=(0,0,.8)，d=.2m，theta=15deg(rad)，D=diag(theta I3,d I3)。

`phi_A(T)=stack_k[(Rpk+t-pk)/d]`∈R9；`ell_A=PH_delta(||phi_A||²)`，PH(q)=2q/(sqrt(1+q/delta²)+1)，delta²=.8960914078850615。只有一个I9，没有新增分支、gate或训练参数。

左动作是齐次点作用T[pk;1]的仿射坐标版本，严格L(g1g2)=L(g1)L(g2)。单点rank3、有稳定子，不能构造全SE3右作用；三点非共线，联合可恢复T，故有轨道右作用R_h(phi(T))=phi(Th)，R_(h1h2)=R_h2∘R_h1。右相机更新T Exp(delta)与采用左表示没有冲突。

在右体扰动T Exp(Du)下，`J_A,k(T)=R[-(theta/d)hat(pk),I3]`。记J0=J_A(I)，G=J0^T J0>0。每块rank3、两点rank5、非共线三点rank6；这就是方向核互补的全部来源。`J_A(T)^T J_A(T)=G`对任意T成立，故A的**向量嵌入pullback黎曼度量**全域等价同一个固定body SPD。这里没有证明任意标量cost的Hessian也恒定。

P为原单非线性SPD：`u=Log(T)/D; ell_P=PH(u^T u)`。A-equivalent按原提案定义为`ell_Aeq=PH(u^T G u)`。近I，phi_A(Exp(Du))=J0u+O(||u||²)，所以A与Aeq原点feature J相等、loss原点Hessian同为2G，但有限运动一般不相等；P原点Hessian是2I。A不是P的常数缩放，因为G不为cI、有限旋转又有弦几何变化。

为比较9维A和6维P/Cholesky-SPD的Jacobian，先固定polar等距嵌入U=J0G^-1/2，U^TU=I6，取phi_P9=Uu、phi_Aeq9=J0u。该嵌入不改变各自scalar损失或奇异值，只提供一个明确、固定的共同输出坐标；不同嵌入可改变跨模型Frobenius距离，故同时保存输入row-space角度、谱和Gram等坐标含义清楚的量。三者输入row space满rank时都为R6，不能将9维输出切面差异解释成新物理自由度。

全局与局部必须进一步区分。Exp的旋转左Jacobian为V(omega)，`R-I=V(omega)hat(omega)`，所以

```
phi_A(Exp(xi))=(I3 kron V(omega)) J0 u
M_A(omega)=J0^T [I3 kron (V^T V)] J0
||phi_A||²=u^T M_A(omega)u
```

这是**精确的状态相关单SPD6评分**，不是固定G的全局等价。principal ||omega||≤pi内，V^TV沿旋转轴特征值1，垂轴特征值sinc²(||omega||/2)，故 `(4/pi²)G <= M_A <= G`。零点V=I；纯平移A与Aeq对任意幅度精确相等；一般旋转/耦合只在小量极限匹配。跨principal pi的u分支不连续，但A的矩阵映射本身光滑。不能将M_A称为已积分的测地距离或把df的pullback与评分矩阵混称。

另一个全域精确等价：将三点拼起来使用单I9就是原A本身，根本不要求三个网络head。A只有有限运动映射及虚拟点度量的改变，没有新增RGB-D观测。有限运动函数差异真实存在，但不等于独立多尺度信息或已验证的任务优势。

源码与本次恢复公式一致。历史相机模块采用[v,omega]，本轮统一[omega,v]并在设计中显式换序；原Step1D.0没有声称这两个六维数组可原样互传。本轮所有算子只用冻结MS版SE3运算。
''')
    gate_table='|条件|判定|\n|---|---|\n'+''.join(f"|{r['id']}. {r['name']}|{'通过' if r['passed'] else '未通过'}|\n" for r in decision['gates'])
    text('multi_scale_stop_decision.md',f'''# 当前多尺度结构路线：正式关闭

2026-11-27。本次限定审计完成后关闭当前S/M/L结构探索，不再增加尺度、分支或门控。不是断言所有多尺度研究均无效，也不删除历史。

该判定在读取任何本轮synthetic val/test ID/OOD payload前，先用483个确定性数学输入和解析恒等式锁定。见multiscale_decision_lock.json及其源文件SHA；之后只作描述性ID/OOD复核，不重选结构。

{gate_table}

A不是P的常数倍，完整六轴、群组合与精确作用也成立；这些正面事实保留。A与固定Log-SPD G在有限运动确实不全局相等，不应为了关闭路线伪称全局函数相等。

但A的body pullback度量全域恒定为G，最大数值变化{eq['constant_body_pullback_G_max_error']:.3g}；A又精确等价单I9非线性映射，以及principal chart中的状态相关SPD6（最大评分恒等误差{eq['global_variable_SPD_identity_max_error']:.3g}）。这些事实支持其退回单映射/度量结果，没有独立多尺度信息或任务收益证据。条件2的“未通过”指独立几何增量没有建立，**不是否认有限运动映射不同**。

非cut固定比较中，A能量Jacobian熵秩在{decision['gates'][3]['decreased_smooth_cases']}/{decision['gates'][3]['total_smooth_cases']}处低于P；原点A约4.163、P=6。A条件数约9.963虽低于预设工程上限1000，不能补偿熵秩门槛未过。

三组保存的非恒等pi转动加平移均有非零A损失和约机器精度梯度，同时存在负曲率。feature rank6与cost驻点是不同对象；不能用前者掩盖后者。该反例使“近pi没有严重异常”未过。没有证据表明A在所有幅度统一改善优化，也没有新的外部观测可支撑相机估计收益。

保留原D为历史对照、固定均衡D为消融、A为数学研究结果；主基线继续使用**原单非线性SPD P**。不进入多尺度Step1D.2受控训练，不提出无限加尺度/分支/gate的后续。新的观测驱动方向独立设计，不能借本判定获得运行授权。
''')
    c=evidence['fact_4C'];b=evidence['fact_4B']['observation'];p=c['primary']
    histtable='|4C原方法|绝对平移RMSE mm|绝对旋转RMSE deg|相对GT平移RMSE mm|相对GT旋转RMSE deg|\n|---|---:|---:|---:|---:|\n'
    for n,v in p.items():
        histtable+=f"|{n}|{v['raw_absolute_pose']['translation_rmse_m']*1000:.4f}|{v['raw_absolute_pose']['rotation_geodesic_rmse_deg']:.5f}|{v['relative_GT_translation_RMSE_m']*1000:.4f}|{v['relative_GT_rotation_RMSE_deg']:.5f}|\n"
    text('historical_6dof_evidence_audit.md',f'''# 真实6DOF历史证据恢复

来源为指定五个输出目录的完整报告、summary、协议及实际scripts，路径/SHA/行数见artifact_inventory；精确字段摘录见historical_evidence_extract.json。本轮未运行任何历史训练/优化脚本或神经编码器，没有重新选择checkpoint。

## 已证实的事实

**4A** `se3_deeplie_gs_local_v1/scripts/prior4.py`及loss_mechanism_audit：B/C是E(T)-E(T0)的初始latent proximity，T0为同一带噪初值；P为归一化Log(inv(T0)T)。它们是先验，没有RGB-D相对运动外部观测。正交gauge在欧氏proximity中消去；B/C差异不能仅由群动作解释。历史预训练有训练GT位姿监督，不能把P与B/C称作同监督研究。

**4B** `se3_deeplie_constraint_audit_v1`：直接用原train RGB、深度和K估计Oij，192/196候选接受；在观测冻结后，训练GT事后评分平移中位{b['translation_error_m_posthoc']['median']*1000:.3f}mm、p90 {b['translation_error_m_posthoc']['p90']*1000:.3f}mm，旋转中位{b['rotation_error_deg_posthoc']['median']:.4f}deg。内点RMSE中位{b['inlier_RMSE_m']['median']*1000:.3f}mm。这些支持该场景局部RGB-D观测的实用价值，不是无GT选边规则，也不证明真实传感器泛化。图18分量、最大15/210、4孤立、无环，缺跨轨迹信息。

**4C** `build_cross_edges.py`实际先SIFT双向ratio匹配、深度lift，再`rigid(Pj,Pi)`估计Oij，把j坐标映射到i。匹配/筛选不读GT或带噪相机；GT只在随后评分/原优化日志的metrics中读取。`optimize_pose_graph.py`对C显式构造**LeftConstraint**，虽然基类文件还保留已拒绝的right候选；不能仅凭基类函数误判当前C方向。

保留192相邻边，新增387同轨非相邻及768跨轨边，共1347边；18分量变4分量，最大207/210，剩72/73/74三个孤立点，1141基本环与2075三角环。基本环平移中位13.472mm、p90 39.862mm，但42/1141环超过150mm、最大1.2771m；三角环56/2075超过150mm、最大1.2645m。跨轨事后GT平移中位10.879mm、p90 41.002mm，最大1.2701m，61/768边超过5cm或3deg。原阈值的中位/p90门槛通过，不能改写为“全部几何门槛失败”，但明显没有保证尾部。

{histtable}

以上是原同1347边、同4个带噪锚点、同60步CPU诊断，训练相机GT仅作离线评价，不是未知测试位姿或3DGS分数。P平移最好，B绝对/相对旋转优于P；C未同时胜P/B。不能笼统写“P在所有指标优于B/C”。4B的18锚点与4C的4锚点不同，跨阶段绝对误差变化也不能全部归因新增边。历史另有同18锚点对照，但图与响应标定仍不完全单因素。

**后续diagnosis/equivariance_attribution**：九个冻结teacher的群矩阵代数正确，最长组合误差约3.71e-13；编码闭合仍近似。C确实优于无等变监督B的等变指标，但不是精确intertwiner。4C同观测归一化下几何满足闭合RMS：相邻0.02845、同轨非相邻0.08143、跨轨0.24503；固定TiO=Tj时C仍有force。三个seed的逐边虚假梯度/自身带噪初始梯度均值约23.80%、19.64%、21.76%，不是全图梯度比或最终误差因果比例。

精确合成/精确训练相对运动下也有C闭合偏差，且FD通过，故RGB-D异常不是编码偏差的必要条件。矩阵群组合正确不意味着编码器E(gT)=rho(g)E(T)正确。旧代码的GT位姿预训练、scene office_0、single短预算均限制方法收益解释。

## 有证据支持但未定因果的假设

重复结构可能产生低局部RMSE的错误对应；现有异常图像及1.27m尾部支持该解释，但不是唯一已证因果。运动幅度、方向曝光、质量及纹理相互关联；闭合误差随运动增大，不证明容量不足或仅增加训练就有效。增加跨轨边有帮助的迹象，但不能把锚点/标定变化剥离后给精确因果份额。

## 尚未验证的推测

无GT多路径过滤、校准不确定性、鲁棒核、信息预条件或某种Deep Lie映射能改善真实相机优化，均需独立匹配实验。本轮未删边、未求解相机图、未重训练，也未证明修图会使C优于P。
''')
    text('se3_residual_derivation.md',r'''# 观测相对SE(3)残差、坐标与Jacobian

## 固定观测与坐标

T_i,T_j为OpenCV列点T_c2w。O_ij=T_ij^obs将相机j点映到i：p_i≈O_ij p_j。若存在一致的绝对观测链可写O_ij=inv(T_i^obs)T_j^obs；**实际4B/4C是直接RGB-D相对配准**，没有独立绝对Tobs_i需要恢复，也不使用GT绝对位姿来合成O。不同路径不一致时根本不存在全图精确满足所有边的Tobs。

H=inv(T_i)T_j，E=inv(O_ij)H，r=Log(E)=[omega(rad),v(m)]，位于相机j参考的误差切空间。E是“预测相对运动相对观测”的右差；不是两个世界平移的直接差。v包含V^-1耦合，只有小旋转时可近似实际平移。O在图外固定，不能随当前T变化生成新的目标。

两端点统一右扰动：Ti'=Ti Exp(delta_i),Tj'=Tj Exp(delta_j)，xi顺序omega_v。旧相机rho_phi接口显式换序，不改历史模块。则

```
H'=Exp(-delta_i) H Exp(delta_j)
E'=O^-1 Exp(-delta_i) O E Exp(delta_j)
   =E Exp(-Ad_(H^-1) delta_i) Exp(delta_j)
```

第二行中的右增量等式来自群共轭，合并成单一增量只在一阶忽略交叉项。因此

```
d r = Jr(r)^-1 [ -Ad_(H^-1) delta_i + delta_j ]
Ji = -Jr(r)^-1 Ad_(H^-1)
Jj =  Jr(r)^-1
```

Jr(r)=integral_0^1 exp(-s ad_r)ds，ad_[w,v]=[[hat(w),0],[hat(v),hat(w)]]。principal切面外可逆；用12×12块矩阵exp([[-ad_r,I],[0,0]])的右上块计算Jr，避免对有零特征值的ad直接求逆。r=0时Jr^-1=I；pi处Log不全局光滑，必须保存branch限制。

## 尺度和信息

未来图实验建议固定S=diag(5deg(rad) I3,.05m I3)，不能将裸m与rad等权欧氏求和。定义u=S^-1r，delta_i=S eta_i，则

```
Bi=-S^-1 Jr(r)^-1 Ad_(H^-1) S
Bj= S^-1 Jr(r)^-1 S
```

本轮残差解析验证见se3_residual_numeric_audit.json，使用相同冻结SE3 ops、全部12端点列、autograd及中心FD，不优化任何相机。

若物理r的协方差Sigma_r有单位，信息Omega_r=Sigma_r^-1；归一化Sigma_u=S^-1 Sigma_r S^-T，Lambda_u=S^T Omega_r S，故r^TOmega_r r=u^TLambda_u u。不能把Omega直接用在u上重复缩放，也不能在输入换序后忘记对信息矩阵做P Omega P^T。

设观测噪声O=Htrue Exp(epsilon)，epsilon在相机j切空间，几何满足时r≈-epsilon。这与RGB-D在O右侧扰动估计的协方差一致。若配准器输出左扰动/相机i协方差，应先用Ad将其转换到右侧j坐标，再使用上述信息。

## 几何残差的信息近似

固定对应(Pi,Pj)，点到点残差e=R Pj+t-Pi（m，在相机i）。对O右增量delta=[w,v]，J_point=R[-hat(Pj),I]。给定真实传感器/匹配噪声Sigma_point，Omega_delta≈sum J_point^T Sigma_point^-1 J_point。若只有经验inlier sigma，必须叫局部GN信息近似，不叫已校准后验：匹配选择、双侧深度误差、重复纹理、多边共享图像会破坏独立同分布假设。

点到平面残差n_i^T e的行Jacobian是n_i^T R[-hat(Pj),I]，共面/单法向能出现明显退化；本轮使用的是固定对应点到点近似，不能据其rank6否认dense点到平面或真实场景歧义。

## 梯度、GN与鲁棒核

q=u^T Lambda u，ell=a rho(q)，a为无GT冻结置信度，Lambda冻结在观测坐标。端点梯度 `2a rho'(q) B^T Lambda u`；鲁棒GN约为 `2a rho'(q) B^T Lambda B`，完整Hessian还含rho''和残差二阶导数，可能非正定。信息rank、GN rank与完整Hessian曲率分开记录。

Huber：rho(q)=q(q<=c²)，否则2c sqrt(q)-c²；Cauchy：rho(q)=c² log(1+q/c²)。同一批固定观测/尺度/候选/预算，不能针对不同模型另筛边。必要时同一外层核套在不同组预先定义的q_m上，E3的内部pseudo-Huber是待比较几何的一部分，必须披露与外层组合造成的双重鲁棒性，不能将其收益都称为SPD收益。

共同世界左变换Ti→GTi,Tj→GTj使H/E/r精确不变。该物理gauge产生每分量6维自由度；不要求任意SPD对全SE3 Ad都不变。Deep Lie近似编码可能人为惩罚gauge方向，这不构成额外物理可观测信息。
''')
    text('observation_driven_geometry_design.md',r'''# 观测驱动几何设计：从外部信息到评分

本文件为设计，新的观测生成、过滤、权重应用、优化、训练全部not_run。原始RGB-D、所有旧边和权重只读。

## A. 独立RGB-D相对运动

复用office_0原train210节点及已保存1347 Oij、对应点、内点mask和K；先复核观测manifest锁。RGB-D直接估计j→i变换，不读GT或初始相机。初始相机仅是后续求解起点，不能参与候选挑选、几何验证或权重校准。本轮只复算保存inlier RMSE/信息，不重做配准。

若未来需要观测重验证，在新命名空间操作同一候选集合：双向描述子ratio、深度范围/不连续检查、足够内点、几何分布及双向重投影。独立的反向估计不同于将O取逆；使用同一RANSAC内点算出的小残差与inlier ratio也不是两份独立证据。

深度有效率应分为全图有效深度、候选关键点深度有效率、双视对应深度有效率。现有manifest只支持后两者的部分数据，不能把它们冒充dense可见重叠。本轮统计valid_depth_matches/raw_mutual_matches；dense overlap、遮挡、深度噪声校准未测，not_run/not_available。

## B. 统一物理误差

固定O，r=Log(O^-1 inv(Ti)Tj)，右扰动及信息坐标见se3_residual_derivation。所有E1–E4共用观测及gauge。物理误差在所有组始终独立报告，不以各自latent loss数值排名。GT只可在离线评价进程读取，求解器输入接口拒绝GT字段。

## C. 无GT不确定性/置信度

观测质量字段包括inlier数量/比例、深度对应有效率、pixel hull、inlier几何/重投影残差、点集/法向分布、左右独立配准一致性、额外未参与拟合对应点误差、多路径一致性。单指标不足；重复结构可以同时通过局部刚体和重投影检查。

初始版本冻结既有无GT质量标量，不按事后GT尾部调参。新信息估计作为审计：点Jacobian组成物理/规范化信息矩阵，报告谱、弱轴、sample correlation与sigma下界。采用特征值地板是数值正则，不得称补足真实观测；弱轴应保留低信息并在图中报告。可信协方差尚未校准时禁止用chi-square置信概率包装经验分数。

只有几何验证样本或预先声明的无GT观测验证集可以校准噪声/权重，不能用每边GT估计误差回归权重。残差相关权重须区分图优化IRLS与固定观测质量，若用同一次优化的残差评权，应披露依赖初值、容易锁定错误共识的风险。

## D. 跨轨迹异常与闭环

使用顺序固定的Oij Ojk Oki、最大质量forest基本环、排除被检边的多条替代路径。优先较短、尽可能边不重合的路径，不能因为一个坏环把三条边全部定罪，也不能把共享图像/深度的环当成独立噪声样本。

在路径间用Adjoint传播右扰动信息/协方差；没有校准协方差时同时给m/deg原始闭合和长度/可靠性，不宣称统计显著性。若多路径支持相互矛盾，标记歧义、降权或暂缓使用，而非按GT指定哪条边错误。桥边没有替代路径时必须标证据不足，不作“无闭环异常即可信”。

建议分层：重复验证/留出对应几何 → 多路径支持 → 公共Huber/Cauchy。硬删除仅用于确定无效深度/无匹配等硬失败；歧义边优先隔离/低权，任何过滤都在所有组共用的图锁之前完成。新图若分裂，重新计算组件、锚点和6N信息谱；不能让各模型生成各自更有利的图。

当前1347边中本轮没有删除任何边，没有按GT重估质量，没有训练或自动开始pilot。
''')
    sp=graph['spectra'];adapter=read(OUT/'noisy_pose_precision_adapter.json')
    text('graph_quality_requirements.md',f'''# 图质量、信息可观测性和gauge要求

## 本轮实际信息审计

复用冻结1347条RGB-D边/对应点、原210带噪相机。所有inlier点到点Jacobian均rank6；这只说明固定匹配正确这一条件下的局部GN近似可辨识。信息condition中位{graph['local_information_condition']['median']:.3f}、p95 {graph['local_information_condition']['p95']:.3f}、最大{graph['local_information_condition']['max']:.3f}；不能称均衡或校准可靠。

用固定右侧5deg/.05m单位、经验sigma=max(.005m,sqrt(SSE/(3n-6)))及原quality_weight形成完整6N块信息H。该sigma是本次审计约定，不是利用GT拟合的真实传感器噪声。没有把新信息写回历史观测或应用到优化。原inlier RMSE复算最大误差{graph['inlier_RMSE_reproduction_max_error']:.3g}。

|矩阵|维数|数值rank|零空间维数|正谱condition|\n|---|---:|---:|---:|---:|
|未锚定几何信息H|{sp['unanchored_geometry']['dimension']}|{sp['unanchored_geometry']['rank']}|{sp['unanchored_geometry']['nullity']}|{sp['unanchored_geometry']['positive_condition']:.6g}|
|只固定frame0|{sp['one_anchor_geometry']['dimension']}|{sp['one_anchor_geometry']['rank']}|{sp['one_anchor_geometry']['nullity']}|{sp['one_anchor_geometry']['positive_condition']:.6g}|
|每分量固定一个锚点|{sp['one_anchor_per_component_geometry']['dimension']}|{sp['one_anchor_per_component_geometry']['rank']}|{sp['one_anchor_per_component_geometry']['nullity']}|{sp['one_anchor_per_component_geometry']['positive_condition']:.6g}|

数值rank阈值max(1e-9,1e-10*lambda_max)，完整谱保存在graph_information_audit.json。共4分量[207,1,1,1]，理论gauge24；固定一个相机剩18个自由度，按[0,72,73,74]固定后剩1236维满rank。三个孤立节点被固定是记账，并没有获得观测。共同世界左gauge的HV相对误差{graph['gauge_HV_relative_residual']:.3g}。只用标量Laplacian无法评估上述方向病态或语义错误。

输入精度问题如实保留：历史保存float32旋转转double后的orthogonality误差{adapter['raw_orthogonality_max_error']:.3g}，初版严格gauge检查失败。最终只在一次性新审计副本做polar正交化，最大元素校正{adapter['rotation_entry_max_correction']:.3g}、平移改变0；原文件完全不改，没有求解或优化更新。失败日志/原精度结果在development，未放宽1e-10验收阈值。

## 进入下一pilot的硬性要求

1. 冻结所有节点/观测/质量/信息、过滤规则和分割SHA；求解器不读GT。相同图用于E1–E4及所有鲁棒候选。
2. 连接数只证明拓扑；逐边六轴谱、全图6N谱、anchor后弱模和robust加权后的有效连通性必须报告。SPD地板与LM阻尼是正则，不能当真实信息。
3. 多路径/三角环在无GT条件下识别可疑边；既看中位/p90，也看p95、max、既定150mm尾部数量，不允许中心分位数掩盖米级坏边。不能根据旧GT尾部反调数值阈值。
4. 定义跨轨连通目标及孤立节点策略；当前207-node主分量可作限定范围图实验，210-node全图需明确4个独立gauge。固定每分量最小ID的同一带噪位姿，不使用GT锚点/对齐进入目标。
5. 图边的错误共识可局部rank6、全图满rank而物理错误。观测正确性、信息条件与rank是三条独立检查，不以H满rank宣告所有边可用。
6. 锚点选择如需质量策略必须无GT、一次冻结、所有组一致。允许离线分量对齐评价，但与raw误差分开，不能把Oracle对齐作为输出或用于权重选择；跨分量相对世界位姿不可观测。
7. 当前信息未做真实协方差校准，dense overlap/独立反向/留出对应验证也未补测；这些是下一阶段readiness门槛，不是本轮已通过。

## 当前准备状态

具备观测文件、矩阵约定、解析Jacobian及有限CPU图信息审计的工程基础。**尚未通过正式pilot放行**：鲁棒观测验证/信息校准/统一验证分割未执行，语义长尾仍在。可以在另行确认后先运行有限无GT质量预检；不得直接称已具备可靠全图3DGS相机优化条件。
''')
    text('deeplie_role_reassessment.md',r'''# Deep Lie角色重新界定

所有比较必须在相同外部RGB-D边下进行。外部信息来自Oij，不来自E(T)、正交换基、初始latent proximity或编码器闭合误差。

|角色|可研究的具体对象|应有对照|当前证据|
|---|---|---|---|
|局部残差度量|规范化Log残差的固定/有界SPD；输入单位明确|普通Log、固定SPD、原单非线性SPD|可定义，新增优化收益not_run|
|不确定性模型|只读RGB-D质量/几何信息预测协方差；禁止GT每边误差标签|经验信息、固定SPD、冻结质量|有模型设计价值，校准/训练not_run|
|非线性残差映射|f(Exp(r))，f(I)=0，df满rank，零误差梯度为0|Log+SPD+匹配原点Hessian的非线性控制|可检验，但A已无多尺度独立收益；新网络not_run|
|预条件/曲率|SPD求解预条件器，只改变求解路径且保留同一目标|Jacobi/块对角、LM、相同评估次数|不增加观测或改变最优解；not_run|
|辅助相机约束|已测Oij下的编码/重编码距离|物理P与同teacher重编码|旧C有一致几何处虚假force，需作负对照而非新观测|

原Deep Lie E4应明确采用哪一个历史teacher及哪一种loss。实际4C C左动作：`z(Tj)-rho(Ti Oij Ti^-1) z(Ti)`，两个端点及共轭有梯度，O固定；不是“右乘相机就选择右表示”。该残差精确分解为

```
[z(Tj)-z(Ti Oij)] + [z(Ti Oij)-rho(Ti Oij Ti^-1) z(Ti)]
```

第二项是编码闭合缺陷，几何满足时仍可能非零。它不构成外部信息，也可能破坏共同世界gauge不变性。原群作用代数正确不够；应分别检查f(I)、一致几何force、六轴rank、闭合、世界左变换、latent/decoded误差。

旧C的正交gauge在Euclidean重编码距离中消去，在含平移的非正交群动作中不能简单消去整套作用；报告不能把这两件事混淆。A物理解析码、B普通MLP、C Lie teacher以及本轮数学A/P的命名分开，不能以字母相同混为一类。

目前合理角色是**候选辅助度量/预条件或严格诊断对照**。没有证据支持其在相同观测下提供普通物理SE3残差没有的独立几何观测，亦没有足够证据证明一定能改进优化。如果新任务中E1/E2/E3已足够，应允许E4退出核心方法。旧teacher有GT pose预训练，比较时披露历史监督，禁止把它与无GT物理基线称同监督从零学习。

本轮没有加载或执行teacher，没有训练新不确定性模型、没有改原P主基线。
''')
    text('next_pilot_protocol.md',r'''# 最小观测驱动相机图pilot协议（仅设计，全部优化not_run）

## 目标与边界

研究同一RGB-D观测下物理残差、度量和冻结Deep Lie是否改变相机估计。不是重新验证多尺度，不新增数据、分支、gate或teacher训练。本轮不启动此pilot。

第一阶段仅做固定Gaussian的**纯相机图**求解：优化目标没有光度项，不调用renderer，不读取/更新Gaussian；“冻结Gaussian”在此意味着场景不参与求解。若今后要渲染，另作固定同一Gaussian状态的评价，不将旧GT场景checkpoint的特权结果冒充未知场景表现。通过后才考虑独立3DGS接入协议。

## 组别与预先固定目标

E0：保存的同一带噪初始化，不优化，只作共同起点；它是从历史GT扰动得到的受控初值，不能宣称无先验未知位姿。优化器不读生成初值时的GT。

E1：普通物理r=Log(O^-1 inv(Ti)Tj)，u=S^-1r，q1=u^Tu。

E2：同一r及固定SPD W2，q2=u^T W2u。避免“固定SPD=I”使E2等同E1：在无GT fitting边上以预先定义的inlier点GN信息规范化为单位trace平均M，再设W2=I+M；由于trace(M)=1且M为PSD，eig(W2)∈[1,2]。这只是候选度量标定，不是精确协方差；不得由GT误差拟合。若W2数值近I，则报告组近等价，不人为扩大各向异性。

E3：保持原主基线单非线性SPD形式q3=PH_delta(u^Tu)，delta²=.8960914078850615；S在图实验统一5deg/.05m，与历史合成任务15deg/.2m的单位变化单独披露，主基线原代码/配置不改。E3是单映射，不引入新的S/M/L。

E4：冻结历史seed101 C teacher，采用实际4C训练相容的左动作残差；另报告同一teacher重编码差分解，不新训练或按GT换teacher。先做零误差force、gauge、closure和FD；若原已知偏差复现，它是带偏约束负对照，不能据H增秩声称新信息。若偏差严重，记录ineligible/诊断对照，不能强行放行为默认相机约束；是否运行其有限负对照需在下一授权中明确，E1–E3不依赖E4通过。

各组最外层统一两种候选Huber/Cauchy：ell_m=sum a_e rho_k(q_m,e/c_m)/sum a_e。a_e为同一无GT观测质量，c_m为固定校准量。E3内部PH叠加外层核是明确的比较因素，不能将其变化归为SPD矩阵增益；独立报告原物理u误差。E4的scalar响应校准只用同一train noisy anchors和历史8固定扰动，保留闭合bias，不detach或减去bias来替换原方法。

## 数据和共同观测图

使用既有office_0 210 TRAIN节点、1347已测边，锁定无GT预检后的**一份公共图**。不得给不同方法挑不同边。只有确定无效几何/非有限输入才硬拒绝；语义歧义、多路径冲突先标识/降权候选，规则在图拟合前写死。若预检不能控制长尾，停在观测模型，不进入求解。

dense overlap、深度噪声、独立反向与留出对应验证尚未运行，先补无GT preflight；不得使用已有posthoc_quality.csv的GT误差选择、删除或调边权。旧GT已看过，不能称后续同场景评价全盲。

## 无GT验证与公平搜索

在公共图锁后、任何求解前，对固定边建立一次共同fitting/validation划分：按原质量最大spanning forest保留桥接；其余边按SHA256(edge_id)排序，前floor(.2*n_chords)作为held-out观测validation，其余fitting。此规则不读取GT，保证validation不切断拟合连通性；共享图像使二者仍相关，不能称独立数据总体或新test。validation边不参与目标、信息标定/优化梯度，只评价物理规范化残差中位与p90、几何多路径一致性。未来若改用原45张val图，必须先单独定义其观测与相机初始化，不能偷用Oracle val相机。

仅validation选候选：主顺序按held-out物理规范化残差median，近似平局(1e-6内)再按p90、最后固定候选顺序。所有组用同一指标；不能按各自训练loss或训练GT误差选模。validation中的异常也可能偏置排名，必须披露分布、所有候选与失败。

每个E1–E4相同外层核候选{Huber,Cauchy}及强度{.5,1,2}，共6格；强度作用在归一化q上而非纯乘总loss（纯图目标整体乘权不应作为有意义超参）。核的基础尺度预先固定1。每格只运行同一初值一次，总搜索6次/组，不能不给物理基线同等核预算。E0无可调参数，明确非训练组。若新增edge-weight超参，应作为另一完整预注册公平因子，不能临时给E4搜索。

## 优化、gauge及停止

CPU float64，两线程，所有组同一实现的右扰动求解。建议固定60个LM外迭代、每步最多2次阻尼尝试，累计目标求值上限180（包含初值/acceptance），达到上限或数值失败即停；全部accepted/rejected步、梯度、阻尼、线性系统谱与耗时记录。不能因某方法未收敛单独增加预算，不以GT选迭代。终点仅固定60步/预算结束，超参仅由上述validation选择；不存在GT early stopping。

单seed/同原noise0初始化配对，小pilot不扩大随机种子。本轮确定性数学无随机seed；原teacher固定101，历史teacher带GT pose预训练的监督差异披露。原float32相机如需进入double，用同一保存的polar精度适配，最大改变量记录；不是优化前按GT调整初值。

固定每连通分量最小frame ID的同一带噪相机；当前图为0/72/73/74。孤立3点不优化、不制造观测。若预检公共图变化，重新冻结分量/锚点，所有组一致。锚后H秩必须等于6(N-C)，方向信息及病态比单Laplacian更重要；阻尼带来的可逆不算观测满rank。E4可能虚假固定gauge，不能算作增加可观测性。

求解器进程仅可读取RGB-D观测、无GT信息/质量、fitting索引、初值/锚点及冻结teacher；训练GT不得出现在新增目标。离线评价进程在所有候选、超参及输出SHA锁定后读取GT，独立写raw TRAIN相机/相对误差（mean/median/p90/p95/RMSE）、各轴、分量/跨轨分组。Oracle分量对齐仅补充诊断，与raw结果分开；不得回写选模/目标。未知test姿态性能not_run。

## 因果消融与进入条件

主比较只改残差/度量，其余边、质量、初值、gauge、核候选、validation、预算完全一致。E1↔E2看固定各向异性；E1↔E3看单非线性；E4↔同teacher重编码仅作额外机制诊断，不再搜索新teacher。若要比较去异常边/新增信息矩阵，必须作为未来公共图或公共信息因子全部组同改，不能与换模型同时归因。

preflight若几何/FD/信息或公共图失败，停止。相机更新非有限、近pi不稳定、弱信息方向、步长爆炸、闭环尾部未受控，记录失败不换seed继续。对E4零几何force或gauge缺陷，降级负对照、不用其强迫改变主物理规范。

是否值得接3DGS的判断：在同观测、同公平预算、无GT选择下，先确认可靠有限相机图的可重复机制，再设计独立重复/场景；单scene/noise0小幅胜出不够。当前最小pilot的运行、观测重验证、相机优化、GT离线评分、渲染全部 **not_run**；仅协议和数学接口已准备，须等待人工确认。
''')
    print('DESIGN DOCUMENTS COMPLETE',flush=True)
if __name__=='__main__':main()
