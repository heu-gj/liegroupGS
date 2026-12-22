from common import *

def main():
    setup();p=read(OUT/'pose_distribution.json');audit=read(OUT/'replica_data_audit.json');v2=audit['captures'][1];align=read(OUT/'depth_alignment_audit.json');rgb=read(OUT/'RGB_depth_association_audit.json');split=read(OUT/'split_proposal.json');noise=read(OUT/'noise_protocol.json');hist=read(OUT/'historical_experiment_audit.json');other=read(OUT/'additional_Replica_capture_audit.json')
    text('coordinate_convention.md',r'''# GridCell-SE3-LiePose 坐标约定（Step00审计版，未修改旧接口）

## 物理位姿与原始文件

主数据`6dof/data/processed/replica_office0_6dof_v2/transforms.json`逐帧保存完整4×4 T_c2w、T_w2c及canonical OpenGL传感器位姿。列向量：X_world=T_c2w X_camera；T_w2c=inverse(T_c2w)，相机点投影为K T_w2c X_world。世界+Y向上；OpenCV相机+X向右、+Y向下、+Z向前；平移以米计。

源Replica Ptex loader与navmesh在当前安装中相差固定Rx(+90deg)配准。capture源码实际将canonical agent state先乘A=T_sim_from_canonical_world，再将返回sensor pose乘A^-1回canonical，最后右乘F=diag(1,-1,-1,1)转OpenCV。保存的`T_c2w_habitat_opengl`已经回到canonical，不能再额外乘一次A^-1；RGB/Depth传感器都设position=[0,0,0]，共用FOV/分辨率。

像素(row=v,col=u)中心用[u+.5,v+.5,1]反投影；深度是camera-forward Z depth（m），不是视线欧氏距离。K=(fx=fy=95.34028740753679,cx=80,cy=60)，160×120，水平FOV80deg。新分辨率/裁剪必须相应更新K，不能直接套该K。时间戳未保存，frame_id/trajectory_frame只是序号，不能假设30FPS或把不同轨迹边界当时间连续。

## Twist与左右约定

旧`6dof/src/cameras/se3.py`采用`xi_old=[rho_x,rho_y,rho_z,phi_x,phi_y,phi_z]=[v,omega]`；rho单位m、phi单位rad。`update_pose(T,xi)=T@Exp(xi)`，右局部相机坐标更新；Exp实际平移为V(phi)rho。renderer_6dof将完整T_c2w求逆作为gsplat viewmats。

冻结MS数学模块`6dof/src/ms_se3_deeplie_v1/se3_ops.py`采用`xi_new=[omega,v]`。新GridCell接口建议统一omega_v并严格标记；接旧camera函数时显式拼接[v,omega]，信息矩阵/协方差也用同一置换矩阵换序，不能只改变量名。

默认扰动`T'=T Exp(xi)`：omega和V(omega)v在原相机局部坐标；世界位移R Vv。左扰动`T'=Exp(xi)T`则增量在世界坐标，且旋转可绕世界原点改变相机位置，不与右局部噪声混用。右相对运动H=inv(T_i)T_j，T_j=T_iH；左运动g=T_j inv(T_i)，T_j=gT_i。左群作用描述与右乘相机更新可以同时成立，二者不同职责。

omega_v下Ad_T=[[R,0],[hat(t)R,R]]，共轭T Exp(xi)T^-1=Exp(Ad_T xi)。RGB-D观测Oij将j点映到i，物理残差r=Log(Oij^-1 inv(Ti)Tj)，O必须独立于当前位姿，不能从当前估计自造监督。

## 姿态统计的定义

capture实际`R_GL=Ry(yaw) Rx(pitch) Rz(roll)`，对应world-Y heading、X pitch、Z roll；本轮从真实矩阵恢复并与保存capture angles核对。另保存OpenCV矩阵标准ZYX Euler只作辅助：它受固定GL/CV翻转及±180deg分支影响，不能把该Euler范围当成六轴激发。优化、噪声、误差均用SO3 geodesic或SE3 Exp/Log，不优化Euler角。

principal Log在pi有不可避免的轴符号分支；用矩阵往返检查近pi，不宣称全域唯一光滑。漂浮点旋转可在明确的一次性副本正交化，不能静默改原始数据。

## Gaussian和评估边界

已有GaussianModel是全3D位置/3尺度/四元数/颜色/opacity；24k初始点来自TRAIN深度+RGB，经共同带噪相机变世界坐标。旧E0在相同初始点上用GT训练相机构建场景；该checkpoint是Oracle/已建场景参照，不能作为未知位姿新方法的无特权初始化。旧test render有Oracle-camera模式，不能冒充估计相机渲染。新协议需分开训练相机校正、未知相机推断与重建评估。
''')
    table='|阶段|实际数据范围|是否使用Replica像素|结论/用途|\n|---|---|---|---|\n'
    for r in hist['stages']:table+=f"|{r['stage']}|{r['actual_data_scope']}|{r['uses_Replica_pixels']}|{r['note']}|\n"
    text('reusable_modules.md',f'''# 可复用模块及历史边界

完整源码/协议恢复见historical_experiment_audit.json与artifact_inventory，逐阶段矩阵如下；本轮只读，不执行旧训练或renderer。

{table}

## 可以直接复用的数学/数据构件

- `/data1/users/zhangqun/projects/LiePoseGS/6dof/src/ms_se3_deeplie_v1/se3_ops.py`：omega_v SE3 Exp/Log、inverse、compose、Adjoint、左右relative、SO3 geodesic。保持物理单位及principal chart限制。
- `6dof/src/ms_se3_deeplie_v1/analytical.py`：精确vec_c及左右群作用；可作新模型数学参考，不能借它宣称任意Grid Cell自动SE3等变。
- `6dof/src/cameras/se3.py`：全6DoF右回缩、pose_errors；旧rho_phi顺序要显式适配。数据读取优先保持float64审计，旧ReplicaDataset.camera返回float32是精度接口差异。
- `6dof/src/data/replica_dataset.py`：读取RGB/Depth/K/T_c2w的机制；不能直接让它的`f['split']`硬编码代替新split-proposal ID清单。未来需在新命名空间写只读adapter，而非改旧loader。
- `6dof/src/gs/gaussian_model.py`与`renderer_6dof.py`：全3D Gaussian及OpenCV gsplat接口。renderer明确要求CUDA，本轮not_run；未来单独授权GPU时再做版本/投影复核，不能用CPU替代图宣称同render结果。
- 4B/4C的RGB-D lift、对应配准、相对残差与周期顺序可作参考；旧图存在误匹配长尾、分量/gauge限制，不能把全部旧边自动视为可靠监督。

## Checkpoint只读核验

已按实际manifest验证 **{len(hist['checkpoints'])}** 个旧checkpoint的字节SHA，无反序列化或推理。绝对路径、seed、step和SHA见historical_experiment_audit.json.checkpoints：原6DOF-1选模E0/E1/E2、2B九个best、3的A/B/C best、3E A0/A1 best/final。

它们可作为限定scene/split/normalizer/模型结构的冻结参考或工程复现来源；没有任何一个已是新GridCell-SE3模型。E0是GT场景参照；2B教师用了office_0/office_1训练数值GT；3/3E已有未见轨迹泛化问题。若采用新划分，旧checkpoint的训练/验证曝光不能消除，禁止直接计为新协议从零公平基线。3E旧CPU/GPU严格复现差异已有独立说明，不能把其历史验证误差武断称checkpoint损坏。

## 不能直接复用

MP3D `[x,z,yaw]`、二维location grid表/二维方向索引、只围绕单轴的view code、旧16维块数及二阶指数近似，不能当作三维位置/完整SE3表示。`3dof/src/lie/deep_lie.py`默认location为2D，位置/旋转码也不自动满足完整SE3半直积关系。legacy/mentor_py保持冻结，仅有思想参考价值。

MS Step1B/1C的“三尺度损失”不是三维Grid Cell；原D的二维径向响应和旧多尺度停止结论仍保留。新GridCell是**待验证的空间位置编码假设**，不能把旧分支改名就作为新证据。不能复用MS synthetic Predictor checkpoint当作RGB-D/Replica位姿优化模型。

v1被拒绝采集、3E的840增强图和office_1不是本阶段office_0主集默认组成；增强必须按原TRAIN源轨迹绑定，不能跨入heldout。旧GT Oracle test/render/checkpoint和初值GT扰动属于不同特权条件，应分别报告。
''')
    text('gridcell_interface_design.md',r'''# Grid Cell三维位置接口：仅设计，模型实现/训练not_run

职责拆分：Grid Cell编码t=[x,y,z]∈R3的空间位置；SO(3)模块负责R及测地几何；完整相机始终T=[R,t;0,1]∈SE(3)。不以位置phase替代旋转，也不把独立二维head拼接当群表示。

建议接口：

```
encode_position(t_world_xyz_m, train_only_normalizer) -> spatial_code
rotation_geometry(R_c2w) -> valid_SO3_data
compose_pose(T_left,T_right) -> T_left @ T_right
right_retract(T,xi_omega_v) -> T @ Exp(xi)
relative_motion(Ti,Tj) -> inverse(Ti) @ Tj
```

所有tensor必须检查末维3、R正交/保向、完整齐次矩阵和坐标标记；禁止隐式取`[x,z]`或只保留yaw。normalizer的中心与各向同性长度只由新TRAIN IDs拟合；频率/相位/尺度边界不由val/test全域范围或模型排名拟合。

候选三维phase模板（不是本阶段已接受模型）：u=(t-c_train)/s_train，phi_m(t)=[cos(K_m u),sin(K_m u)]，每个K_m的波向量必须在R3张成rank3，多个空间尺度对应实际米单位的波长。尺度数、方向数和学习自由度在Step1预先固定并与单尺度/普通Fourier及raw3D位置等容量对照；不能无限加分支或加入gate寻找正结果。本轮不选最优波长，候选可先用train-only长度基准的有限比例族，需明确别名风险。

对固定平移delta，phase有精确二维旋转块作用，可检验R3平移表示。但一般世界旋转会把频率集合旋转为另一集合，有限任意K通常不闭合，所以`phi(t)` **不是已验证完整SE3表示**。合法平移phase不等于合法非紧SE3全表示。SO3动作、群乘法、坐标换基与latent动作若只局部近似，必须这样标记，不能继承解析T表示的等变保证。

完整位置耦合来自SE3：gT的t'=Rg t+tg；Ti Oij的t_pred=ti+Ri tij_obs，而不是ti+tij_obs。若研究空间编码约束，可比较phi(tj)与phi(ti+Ri tij_obs)，但它只是对相同外部Oij的新非线性评分，不提供独立新观测。需同时保留物理Log残差、旋转残差、六轴梯度、匹配SPD控制；任何Grid Cell损失都不能单独掩盖SO3或半直积错误。

Step1 CPU检查：全三维位置Jacobian rank3、六轴完整接口rank6、周期别名/大尺度与局部可辨性、左右复合/非交换、Exp/Log与FD、旋转作用闭合或明确not_run、不同尺度是否只改权重、相同观测下是否超出单非线性SPD。相位编码原点正则/全局相位多解、重复房间纹理及有限训练高度要独立报告。通过数学与协议门槛后再申请有限任务/训练，不直接进入3DGS。
''')
    text('risk_register.md',r'''# 风险登记与进入Step1条件

|风险|本轮证据|处置与边界|
|---|---|---|
|数据身份混淆|office_0 v1失败；v2是Habitat从Replica资产生成的300帧，不是官方预录序列|主集固定v2 manifest SHA；v1、840增强、office_1分别保留，不默认混入|
|六轴名义完整但覆盖偏|相邻归一化twist rank6但能量熵秩约2.70；Y/roll/pitch及朝向俯仰范围有限|称受限6DoF pilot；报告轴分布、弱方向与大运动外推，不能声称均匀SE3|
|空间Grid Cell缺少体积覆盖|只20条相关短路径，0.5m格仅40格；相机高度非均匀扫描|不能用位置AABB体积当已观测自由空间体积；训练尺度只用TRAIN拟合|
|近重复/相邻泄漏|整轨迹分开；5cm/5deg无跨split近对，但10cm/10deg发现val/test一对|推荐对称隔离ID75/215为210/44/44；另给保持300帧的整轨迹替代，仅提案|
|旧test已被反复看过|历史多阶段同office0 |不称新盲测；冻结新协议后只一次终评，未来新场景独立验证另行设计|
|标定/坐标|Ptex/navmesh Rx90，GL→CV flip，pixel+.5，Z depth|复用实际源定义；避免重复旋转/把深度当距离；微米/子像素标定未承诺|
|twist换序|camera v_omega，MS omega_v|显式adapter及协方差同置换；单位m/rad|
|噪声规格歧义|50mm/5deg是整体样本norm RMS，不是每轴sigma或每帧恒定角|合法右Exp，测V耦合后的实际位移；训练统计只在TRAIN校准|
|时间/动态误称|没有采集timestamp/FPS，只有frame序号|按轨迹顺序处理，不构造真实速度、IMU或动态基准|
|图异常与gauge|旧4C有米级尾部、3孤立；连通不等于可观测|观测无GT筛选/信息/鲁棒与每分量锚点先审计；不能把旧图全部当准确标签|
|旧模型/Oracle优势|E0场景GT训练，2B教师GT预训练，旧test多为Oracle-camera|限定复用作参考；新方法须匹配初值、观测、Gaussian、预算并拆分Oracle/estimated-camera|
|Grid Cell不自动SE3|3D phase只能直接验证平移表示，旋转频率集合通常不闭合|Step1独立数学检查；SO3模块与完整T保留，不包装未经证实的全SE3等变|
|周期与冗余|多尺度可能只是不同loss权重/周期别名|单尺度、固定SPD、单非线性SPD和普通3D位置对照；不沿用旧多尺度已验证收益说法|
|目录链接|指定src/scripts/outputs实际指向3dof|只新增gridcell命名空间，旧文件/legacy全SHA保护；记录逻辑及真实路径|
|GPU/运行限制|本阶段只CPU数据统计与扰动验证|未运行Habitat渲染、gsplat、Pose Encoder、训练或相机优化；未自动进入Step1|

允许进入下一CPU Step1的是数据身份、坐标/ID/SHA、划分提案、合法噪声和接口规范，不是正式训练批准。若要补高度/roll/pitch覆盖、重采数据或启动GPU，必须另行指令；本轮未生成新RGB-D场景数据。
''')
    # New namespaces are explicitly authorized; documents/proposals only, no implementation.
    for folder in NEW_LOGICAL:folder.mkdir(exist_ok=True,parents=True)
    source=ROOT/'src/gridcell/README.md'
    with source.open('x') as f:f.write('# GridCell-SE3-LiePose 三维空间接口（设计占位）\n\n本目录仅存放新方法设计，不复用MP3D二维代码。模型实现/训练not_run。完整接口和数学限制见 '+str(OUT/'gridcell_interface_design.md')+'。位置输入必须[x,y,z]，旋转由SO3处理，完整运动用SE3。\n')
    proposal=dict(project='GridCell-SE3-LiePose',stage='Step00',status='proposal_only_not_applied',dataset='Replica office_0',active_dataset=str(DATA),manifest_sha256=sha(DATA/'transforms.json'),split_proposal=str(OUT/'split_proposal.json'),split_proposal_sha256=sha(OUT/'split_proposal.json'),noise_protocol=str(OUT/'noise_protocol.json'),noise_protocol_sha256=sha(OUT/'noise_protocol.json'),step1_started=False,training=False)
    with (ROOT/'configs/gridcell_se3/step00_proposal.json').open('x') as f:json.dump(proposal,f,ensure_ascii=False,indent=2);f.write('\n')
    with (ROOT/'results/GridCell_SE3/step00_summary.md').open('x') as f:f.write('# GridCell-SE3-LiePose Step00\n\n仅数据与协议审计，无新模型精度。主报告：'+str(OUT/'step00_report.md')+'。数据：'+str(DATA)+'。主划分提案210/44/44，隔离ID75/215；仅提案，原数据未改。\n')
    print('COORDINATE / REUSE / GRIDCELL / RISK DOCS COMPLETE',flush=True)
if __name__=='__main__':main()
