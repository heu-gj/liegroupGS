from common import *

def main():
    setup();a=read(OUT/'replica_data_audit.json');v=a['captures'][1];p=read(OUT/'pose_distribution.json');split=read(OUT/'split_proposal.json');noise=read(OUT/'noise_protocol.json');h=read(OUT/'historical_experiment_audit.json');rgb=read(OUT/'RGB_depth_association_audit.json');da=read(OUT/'dataset_discovery.json');other=read(OUT/'additional_Replica_capture_audit.json')
    xyz='|世界分量|最小m|最大m|范围m|标准差m|\n|---|---:|---:|---:|---:|\n'
    for k in 'XYZ':
        r=p['XYZ'][k];xyz+=f"|{k}|{r['min']:.6f}|{r['max']:.6f}|{r['max']-r['min']:.6f}|{r['std']:.6f}|\n"
    rot='|实际capture角|最小deg|最大deg|标准差deg|\n|---|---:|---:|---:|\n'
    for k,r in p['capture_roll_pitch_yaw_deg'].items():rot+=f"|{k}|{r['min']:.6f}|{r['max']:.6f}|{r['std']:.6f}|\n"
    levels='|seed|目标mm/deg|实际位移RMS mm|实际旋转RMS deg|\n|---|---|---:|---:|\n'
    for r in noise['records']:levels+=f"|{r['seed']}|{r['translation_target_RMS_m']*1000:.0f}/{r['rotation_target_RMS_deg']}|{r['physical_translation_m']['rms']*1000:.9f}|{r['rotation_geodesic_deg']['rms']:.9f}|\n"
    text('step00_report.md',f'''# GridCell-SE3-LiePose — Step00 Replica六自由度数据与协议审计

2026-11-27，Asia/Singapore。**Step00完成并停止：具备office_0受限六自由度相机校正的工程条件，但不具备均匀SE3、广域三维位置或新盲测覆盖的证明。** 新研究名称按本次指令调整为GridCell-SE3-LiePose；MP3D的[x,z,yaw]三自由度不作为新方法主实验，旧结果保留。

本轮仅CPU读取数据/源码、统计、候选划分和合法噪声发生器验证；没有GPU初始化、Habitat渲染、gsplat、Pose Encoder、网络训练、相机优化或Gaussian更新，没有启动Step1。8项指定交付全部在本目录，另有逐帧/轨迹CSV、来源索引、14阶段审计、19 checkpoint SHA、扰动探针及附图。

## 1. 实际数据目录和文件

主数据是：

`/data1/users/zhangqun/projects/LiePoseGS/6dof/data/processed/replica_office0_6dof_v2/`

逐帧元数据是该目录的`transforms.json`；RGB为`rgb/000000.png`…，深度为`depth/000000.npy`…，相机ID通过manifest逐条对应，不能按假定文件名盲配。该集由Habitat-Sim 0.3.3从本地Replica office_0源资产采集，**不是下载的官方预录RGB-D轨迹**。

原始源资产：`/shares/zhangqun/Camera_pose_representation/replica_dataset/office_0/`，含mesh.ply、textures、semantic、navmesh及stage配置；源数据根发现{len(da['external_scenes'])}个Replica场景目录。逐目录文件后缀/大小/metadata候选已实际列举，不能把纹理图当相机RGB。

项目内发现4个Replica RGB-D capture manifest：office_0失败v1（300帧）、正式v2（300帧）、office_1独立capture（300帧）、3E office_0 train-only增强（840帧）。本轮实际打开并核对这些采集的RGB/Depth与保存SHA；增强/office_1不默认加入当前主集。v1存在坐标与净空历史拒绝记录，保留但不得训练。另需注意v2 manifest的version字符串仍为replica_6dof_baseline_v1；数据身份必须由实际目录、配准字段和SHA确定，不能只看version。3E增强manifest仍带生成中间状态，最终eligibility应结合finalization审计，不能只看文件存在。

v2实测：**{v['image_files']}幅RGB、{v['depth_files']}幅Depth、{v['pose_entries']}组完整T_c2w/T_w2c**，20条独立短轨迹，每条15帧；RGB160×120×3，Depth120×160 float32（m）。ID唯一、无图像/深度hash mismatch、无exact RGB/depth重复。PNG没有可用采集时间戳，manifest只有frame_id/trajectory_frame；不能推断真实FPS、速度或同步时间误差。

## 2. 坐标、单位、标定及实际对齐

T_c2w列点、canonical world+Y up、OpenCV camera+X右/+Y下/+Z前；T_w2c是完整逆，用于投影和gsplat viewmats。v2旋转orthogonality误差 **{v['rotation_orthogonality_max']:.3g}**，T_c2w T_w2c-I最大误差 **{v['c2w_w2c_inverse_max_error']:.3g}**；无异常/重复位姿。

Ptex render/world与native navmesh之间的Rx(+90deg)配准已在采集时处理；GL/CV相机轴转化F=diag(1,-1,-1,1)。不能再给保存位姿重复施加world配准。深度为camera-Z，像素中心u+.5/v+.5。K实际为fx=fy95.3402874、cx80、cy60，与160×120及水平80deg FOV一致。

以(.15,20)m为有效深度范围，v2每帧平均有效率 **{100*v['valid_depth_015_20']['mean']:.5f}%**，最低 **{100*v['valid_depth_015_20']['min']:.5f}%**；(.2,8)m的RGB-D观测范围均值 **{100*v['valid_depth_RGBD_02_8']['mean']:.5f}%**。有效深度统计不等于free-space碰撞保障。

本轮重新做560个方向的相邻跨视图深度投影：可投影比例均值{100*a['alignment_summary']['projectable_fraction']['mean']:.3f}%，投影深度一致率均值{100*a['alignment_summary']['all_projectable_depth_consistency']['mean']:.3f}%，排除可解释遮挡后{100*a['alignment_summary']['unoccluded_depth_consistency']['mean']:.3f}%。门槛max(.02m,.01z)，最近像素深度，方法/所有pair保留。

280个相邻RGB warp核对在相同depth-consistent支持上：正确RGB重投影MAE均值 **{rgb['correct_RGB_reprojection_MAE']['mean']:.6f}**（[0,1]），错配目标图像negative-control均值 **{rgb['wrong_RGB_negative_control_MAE']['mean']:.6f}**；正确关联在{rgb['correct_better_pairs']}/{rgb['pairs']} pair更好。实际文件、像素/位姿重投影与源码的共位传感器共同支持RGB-D对齐；不把它扩大成亚像素外参/时间标定证明。本轮GT位姿仅用于离线数据质量核验，不生成新的优化观测目标。

旧camera SE3采用[v,omega]（m/rad），右更新T Exp；MS数学模块采用[omega,v]。新接口建议omega_v且到旧renderer/camera边界显式换序。Exp平移V(omega)v不等于一般的v。详见coordinate_convention.md。

## 3. 轨迹与六自由度实际覆盖

{xyz}
{rot}

上述角从真实R矩阵恢复，capture convention为R_GL=Ry(yaw_Y) Rx(pitch_X) Rz(roll_Z)，恢复与保存角最大差{p['capture_angle_recovery_max_error_deg']:.3g}deg。标准OpenCV ZYX Euler也单独保存，但包含GL/CV固定翻转和±180分支，不用它夸大roll/pitch覆盖。

相邻帧只在同一trajectory内统计，共280步：平移median **{p['adjacent_translation_m']['median']*1000:.3f}mm**，p95 **{p['adjacent_translation_m']['p95']*1000:.3f}mm**，最大{p['adjacent_translation_m']['max']*1000:.3f}mm；SO3 geodesic median **{p['adjacent_rotation_deg']['median']:.4f}deg**，p95 **{p['adjacent_rotation_deg']['p95']:.4f}deg**，最大{p['adjacent_rotation_deg']['max']:.4f}deg。不同轨迹间连续frame_id不算时间相邻。

用固定5deg/.05m标定、中心化相邻right-local twist，6个奇异值为{[round(x,5) for x in p['adjacent_twist_normalized_spectrum']['singular_values']]}，数值rank **{p['adjacent_twist_normalized_spectrum']['numerical_rank']}**，能量谱熵秩 **{p['adjacent_twist_normalized_spectrum']['energy_entropy_rank']:.5f}**。六轴都有非零变化，**满秩不能证明样本充分或均衡**；20条相关路径不是300个独立SE3样本。

Y标准差{p['XYZ']['Y']['std']:.4f}m，远低于Z的{p['XYZ']['Z']['std']:.4f}m；capture roll/pitch受限，朝向仰俯在约±19deg，world方向二阶矩特征值{[round(x,6) for x in p['facing_moment_eigenvalues']]}，朝向明显偏近水平。0.1/.25/.5/1m格相机占用数分别{list(p['spatial_cell_coverage'].values())}；这是相机采样网格数，不是整个场景或free-space覆盖率。

20条轨迹端点在0.1m/10deg标准下闭合数 **{p['closed_endpoint_trajectory_count']}**，不能声称已采集显式回环长轨迹。跨轨近位姿在5cm/5deg为0对、10cm/10deg为1对、25cm/15deg为26对；不等于RGB-D匹配图的实际边数。旧4C在相同TRAIN帧上构建的1347边/1141基本环只说明观测图连接机制，仍有1.27m长尾和3孤立节点，不能作为场景采样闭环质量保证。

结论：可开展**带噪初始化、有限高度及roll/pitch条件下的完整6DoF pilot**；不足以证明一般三维体积/广SO3/未知位姿泛化。新GridCell若强调三维空间收益，应特别报告弱Y与有限朝向，不能只写“文件是4×4所以覆盖充分”。

## 4. 历史实验逐项核查

14个指定阶段的实际源码/配置/报告已经完整读取，矩阵见historical_experiment_matrix.csv，详细结论见reusable_modules.md。6DOF-1使用office_0 v2；1B加入office_1与多seed；2A/2B主体是完整R+t数值pose研究（2B两场景），2A另有读取TRAIN RGB的冻结场景诊断；3/3D/3E为office_0 RGB/泛化及train-only增强；4A是带噪latent prior，4B/4C是真实RGB-D相对约束；4C-1为闭合/动作诊断。

**MS Step1B、Step1C、Step1D.0不是Replica RGB-D重建实验**：分别主要是解析运动、独立合成SE3学习、保存数学探针。不能因它们处理SE3就列为office_0图像实验证据。

已有Gaussian初始化：TRAIN深度/颜色，经共同带噪相机投到世界，24k全3D Gaussians；degree0 RGB appearance、固定数量、无densification；3000步、600 warmup、0.8L1+0.2DSSIM，gsplat1.4接口packed=False、near .05m、far30m、背景.03，viewmats=inv(T_c2w)。本轮只读核查，不运行renderer，不保证未来环境未经验证即可复现CUDA数值。

原E0使用GT训练相机、旧test多为Oracle-camera渲染；未知相机估计与RGB-D初始化/pose-free重建是不同实验。新方法必须拆开声明。旧3/3E未见轨迹泛化风险及4C的近似编码闭合偏差不能被新名字抹掉。

## 5. 新train/validation/test提案（未应用）

原分配可由seed0整轨迹排列精确复现，14/3/3轨迹即210/45/45，不是随机相邻抽帧。在旧5cm/5deg门槛下没有cross-split近重复；更严格的10cm/10deg guard发现ID75(val,traj_005)与215(test,traj_014)相距.080328m、角差8.9544deg。

推荐：保持原轨迹标签和TRAIN210不变，按预先说明的对称guard将两端点 **75/215** 标为quarantine，仅在新协议中不训练/不评价，候选split为 **210/44/44 + 2隔离**。所有frame/trajectory ID在split_proposal.json；完全未改原transforms/split文件。完整轨迹仍不跨集合，隔离造成的短片段缺口明确记录。

若必须保留300帧，另给可复现整轨迹替代：固定原TRAIN14条，对heldout6轨迹枚举3/3划分，把近重复轨迹放同一集合，最少变更并用seed20261127 SHA定序。它仅为替代提案，改变了旧val/test身份，不能直接沿用旧已选checkpoint作为新盲测结果。主建议采用隔离版。

10cm/10deg是工程guard，不是没有视觉泄漏的普遍证明；同场景共享表面属于重建内插。旧test已经历史多次使用，不因提案新名成为未知盲测。空间区域holdout可以另立外推轨道，但本轮未按模型表现挑区域，也未应用新划分。840增强默认不并入，任何未来使用必须受源TRAIN轨迹约束。

## 6. 合法SE3噪声协议及实测

右扰动T_noisy=T_clean Exp([omega,v])，旋转与实际位移Vv位于原相机局部坐标，世界位移R Vv。raw omega/v各自独立各向同性Gaussian；omega按整体角norm RMS校准，v再根据实际Exp中V耦合位移校准到50/100mm。5/10deg指SO3 geodesic整体RMS，不是每轴sigma、固定每帧角度或Euler元素扰动。

{levels}

每条记录来自本轮300个原pose的**内存/审计探针**，6组都实际生成并统计；只在新报告目录保存xi与DeltaT，未修改/输出新的主数据位姿或训练集。实际mean/p95/max、各轴及每split RMS均记录noise_protocol.json；整体RMS目标不意味着每个子split恰等目标。未来训练噪声必须只在TRAIN校准，不能用heldout统计调训练振幅，观测噪声、初始化噪声与GT监督应明确分开。

## 7. 三维Grid Cell如何接入

位置输入固定[x,y,z]，只由TRAIN拟合坐标normalizer；SO3处理R与旋转误差；完整运动保留SE3组合/Adjoint。候选空间phase多尺度波向量需span R3、单位为米，并检验局部rank3和周期alias。三维平移phase的合法作用不自动成为完整SE3表示，旋转通常使有限频率集不闭合，必须单独验证或如实称局部映射。

给独立观测Oij=[Rij,tij]，位置预测是ti+Ri tij，不是ti+tij。空间编码可比较phi(tj)与phi(ti+Ri tij)，同时保留物理Log/SO3残差，不能以编码距离自造外部信息。该设计与旧二维location网格、旧S/M/L径向loss不同；旧多尺度负结果保留，新的三维假设仍需与单尺度/普通位置/Fourier及固定/单非线性SPD公平对照。

本轮src/gridcell只有设计说明，不实现模型；scripts为本审计；configs/仅proposal JSON；results/仅摘要。具体接口、数学边界与Step1门槛见gridcell_interface_design.md。

## 8. 最终10问

1. **有完整6DoF实验条件吗？** 位姿/相机/渲染工程条件有，六轴有数值支持；高度/roll/pitch/体积和朝向不均衡，限于受控pilot，不足广域SE3主张。
2. **实际路径？** 主集为`{DATA}`；源资产为`{EXTERNAL/'office_0'}`，两者不是同类数据。
3. **可复用？** 全SE3 Exp/Log/Adjoint/relative/geodesic、只读Replica loader机制、全3D Gaussian/renderer接口、观测配准和数学验证；19旧checkpoint仅条件化冻结参考。
4. **不能直接复用？** MP3D二维[x,z,yaw]假设/lookup/单轴rotation，失败v1、Oracle特权成绩、旧MS合成模型当Replica模型；840增强不默认入新集。
5. **坐标系？** canonical worldY up、OpenCV camera x右y下z前、T_c2w与完整逆T_w2c、米/弧度，旧v_omega与新omega_v边界显式适配。
6. **合法扰动？** 原相机局部右Exp，实际位移用V耦合后统计，50mm/5deg及100mm/10deg均已CPU探针验证。
7. **如何划分？** 整轨迹优先，推荐210/44/44并隔离75/215；seed与完整ID清单已保存，仅提案不应用；另有300帧整轨迹替代。
8. **Grid Cell接入？** 三维位置code+独立SO3几何+完整SE3物理约束，不把位置phase假称完整SE3表示。
9. **先解决风险？** 弱方向/有限体积、heldout近重复/旧test曝光、标定/单位、周期alias、外部RGB-D异常及gauge、Oracle/监督差异、预算公平。
10. **Step1做什么？** 先在CPU实现新命名空间三维位置编码与SE3接口最小原型；检查rank3/rank6、Exp/Log/FD、半直积/左右/非交换、波长/alias及与匹配单SPD区别；确认并锁定split/noise，再制定有限office0任务协议。未通过前不训练、不接3DGS、不补采数据。

## 9. 保护和停止

严格只读指历史源码/配置/checkpoint/数据/legacy；本轮新增审计文件仅位于本次指定的五个GridCell命名空间。根src/scripts/outputs为指向3dof的已有链接，报告保留requested/resolved双路径，没有重定向或移动任何历史目录。CPU解释器为py310环境实际可执行文件`{PYTHON}`，CUDA未初始化。

启动前扩展完整保护41,992个项目历史文件与71个外部Replica源/metadata文件；最终SHA256、大小、mtime_ns、symlink核验见protection_verification.json。新文件SHA清单见delivery_manifest.json，数学/数据独立复核见diagnostic_validation.json。

未运行：任何新网络/旧模型前向、训练、优化位姿、Gaussian更新、GPU渲染、真实时间标定、dense空间可见体积估计、新区域holdout应用、Step1。完成后停止，等待进一步指令。
''')
    print('STEP00 REPORT GENERATED',flush=True)
if __name__=='__main__':main()
