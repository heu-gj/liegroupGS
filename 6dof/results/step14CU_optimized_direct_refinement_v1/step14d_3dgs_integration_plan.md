# 从真实 VGGT 位姿到 3DGS 的接入审计与后续方案

**Step14C-U 只提供冻结的逐轨迹位姿修正。** 这一步能替换历史上用 GT 人工构造起点的操作。要让 14 条 TRAIN 轨迹共同训练一张场景地图，还需要从 TRAIN 视觉观测建立跨轨迹坐标关系、为高斯提供与相机一致的三维初始化、分离训练和留出评分。本次只读核查 Step12B、Step13B 及其依赖，没有执行 3DGS 训练、额外跨度训练或修改渲染器。下文实验设计均未运行。

## 1. 历史代码实际做了什么

下列路径相对仓库的 `6dof/`，行号对应本轮基线提交 `b56634aaa758646c533f47d9782e046dfc6cd639`。历史协议、结果与实现分别交叉核对。

- Step12B [协议](../step12B_d1_deeplie_3dgs_downstream_v1/protocol_lock.json) 和 [诊断](../step12B_d1_deeplie_3dgs_downstream_v1/diagnosis.md) 比较 G1 物理项、D0 和 D1 先验。两种 VAL 位姿拟合方式下，D1 对 D0 均为 0/9 个单元取得位姿与渲染联合胜出。此处 G1 指下游物理约束，和 Step14 的纯几何修正头 G 不同。
- Step13B [协议](../step13B_replica_pose_noise_nvs_v1/protocol_lock.json) 和 [诊断](../step13B_replica_pose_noise_nvs_v1/diagnosis.md) 比较 N0 固定带噪相机、N1 位姿优化加物理项、N2 再加 D0、N3 再加 D1。三场景、三种子、三噪声级、四方法共 108 条方法结果，含复用的 27 条 1× 结果。2× 噪声下 N3 相对 N1 的宏平均 PSNR、SSIM、LPIPS 收益仅为 +0.0233 dB、+0.00014、+0.00235。该结果适用于受控噪声和 TRAIN RGB-D 条件，无法直接预测真实 VGGT 初始化下的收益。

|环节|历史入口与关键位置|实际输入和操作|
|---|---|---|
|采集与划分|[step9_preflight/prepared.py](../../scripts/step9_preflight/prepared.py#L14) 第 14–44 行，[step13b/campaign13b.py](../../scripts/step13b/campaign13b.py#L44) 第 44–62 行|Step9 清单含 TRAIN、VAL 两个 split。PreparedReplica 选择帧，但读取完整 transforms 清单和共享 K。TRAIN 14×15 帧，VAL 3×15 帧。只筛选 dataset 的帧并不能保证进程没有读取完整 GT 元数据。|
|起始相机|[step12b/campaign.py](../../scripts/step12b/campaign.py#L87) 第 87–128 行，[step13b/campaign13b.py](../../scripts/step13b/campaign13b.py#L65) 第 65–86、226–247 行|Step12B 从 TRAIN 和 VAL 真值分别生成带噪 C2W。Step13B 从 TRAIN 真值生成三档带噪相机，验证 1× 相机摘要与 Step9 一致。|
|噪声构造|[run_po3dgs_6dof.py](../../scripts/run_po3dgs_6dof.py#L28) 的 noisy_cameras 第 28–36 行|CPU 双精度高斯六维采样，分别调平移与旋转 RMS，并校正 SE(3) 指数中的平移耦合。右乘 Exp 得到带噪位姿。Step12B 用 0.05 m、5°，Step13B 以同一随机方向乘 0.5、1、2。|
|高斯起点|[run_po3dgs_6dof.py](../../scripts/run_po3dgs_6dof.py#L38) 的 initialize 第 38–47 行，[gaussian_model.py](../../src/gs/gaussian_model.py#L5) 第 5–20 行|使用 TRAIN RGB 和 Replica 渲染的真实深度，步长 5，保留 0.2–8 m 深度，按 K 反投影。用传入的带噪 C2W 变换到场景系，抽样 24,000 点，颜色来自 RGB，初始尺度为 1.3d/fx，四元数为单位，初始不透明度 0.5。点云没有直接用干净 GT 位姿，但起点依赖 GT 加噪位姿和真实深度。|
|物理观测边|[step9_prepare.py](../../scripts/step9_prepare.py#L124) 第 124–155 行，[step7a_constraints.py](../../scripts/step7a_constraints.py#L21) 第 21–51 行|同轨迹 ORB 匹配、真实深度反投影和 PnP 得到相对观测 Z。计算 Log(Z⁻¹ Tᵢ⁻¹ Tⱼ) 的加权 Smooth L1。构图不需要 GT 外参，但需要 RGB-D，且这些边无法连接不同轨迹。|
|历史冻结 DeepLie|[step12b/campaign.py](../../scripts/step12b/campaign.py#L50) 第 50–84、167–180 行，[step7a_constraints.py](../../scripts/step7a_constraints.py#L60) 第 60–96 行|加载 Step12A 第 8000 步 D0/D1 的 16 维 PoseRepresentation。旧 priors() 从 TRAIN 真值重算中心、尺度，重放隐向量 RMS。参数冻结，保留对当前位姿的梯度。由 Tᵢ Z Tᵢ⁻¹ 左作用预测终点隐向量，按 TRAIN RMS 归一化残差，再加入光度和物理损失。没有调用 Step14 的六自由度前向修正头。|
|标定与优化|[run_step7a_deeplie_3dgs.py](../../scripts/run_step7a_deeplie_3dgs.py#L54) 第 54–87 行，[run_po3dgs_6dof.py](../../scripts/run_po3dgs_6dof.py#L68) 第 68–163 行|按 TRAIN 光度位姿梯度中位数标定辅助项。Step13B 物理、隐空间目标比例分别为 15%、10%，采样流不同。FP32，160×120，单帧采样，固定 24,000 个零阶 RGB 高斯，无增密。3000 步，前 600 步固定相机。光度为 0.8 L1 + 0.2 DSSIM。可动相机使用独立 Adam 和右局部更新，历史累计平移李代数范数限制 0.2 m，旋转限制 20°，与本轮 H1 头分开。|
|Step12B 验证|[step12b/campaign.py](../../scripts/step12b/campaign.py#L228) 第 228–261 行，[step9_1/downstream.py](../../scripts/step9_1/downstream.py#L71) 第 71–142 行|冻结高斯后，在 VAL 上用带噪起点、VAL RGB 和 RGB-D 边另拟合 300 步相机。physical_only 采用光度和物理项，prior_active 再加对应先验。分别渲染 GT 相机和估计相机。估计相机结果包含留出图像拟合。|
|Step13B 新视角评分|[step13b/campaign13b.py](../../scripts/step13b/campaign13b.py#L175) 第 175–223、308–350 行，[run_po3dgs_6dof.py](../../scripts/run_po3dgs_6dof.py#L50) 第 50–60 行|训练器用带噪起点填充旧诊断参数，留出列表为空，固定终步冻结。方法训练完成后用 45 个真实 VAL 相机渲染，对留出 RGB 算 PSNR、SSIM、VGG LPIPS，保留逐视图值。TRAIN 位姿误差另算。此种已知目标相机的 NVS 协议更适合作为下一阶段主评价。|

## 2. 冻结网络的调用边界

接口说明见 [inference_interface.md](inference_interface.md)。每次调用只接收同一轨迹按帧号有序排列的 15 个 OpenCV C2W。批维可以并行处理多个独立轨迹，但不会估计它们之间的外参。示例中的方法名用于演示读取已冻结的条目，不在这里选择正式配置。

```python
from step14cu.inference import load_pose_corrector

item = manifest["models"][method_id]
corrector = load_pose_corrector(item["checkpoint"], {**item, "device": "cuda"})
local_c2w = corrector.refine_poses(vggt_c2w, frame="first")
corrector.export_poses(export_path, vggt_c2w)
```

沿用 [step14a/vggt.py](../../scripts/step14a/vggt.py#L47) 第 47–59、208–259 行。VGGT 给出 OpenCV W2C，求逆得到 C2W，轴为右、下、前。若已读取缓存中的 c2w，就直接使用，不再求逆或翻转轴。记第 a 条轨迹的原始首相机为 Bₐ，局部位姿为 Lₐᵢ = Bₐ⁻¹ Tₐᵢ。修正器保持首帧不变，返回局部结果 L′ₐᵢ，选择 input 模式则返回 Bₐ L′ₐᵢ。Bₐ 只对应本次视觉模型推理的原始坐标，不能用作统一 Replica 世界锚点。

网络按 [step14a/model.py](../../scripts/step14a/model.py#L88) 第 88–109 行和 [direct14b/model.py](../../scripts/direct14b/model.py#L61) 第 61–81 行构造历史首帧参考及固定 D1 数值标准化，随后右乘六维修正。U 输入不估计每轨迹尺度，不需要真实深度、真值位姿或 GT 相对运动。**参数是经过 TRAIN 监督得到的**，因此只能主张推理端无 GT。接口输出复制为普通、无计算图的独立张量，再为下游新建可优化的相机增量。不把历史 D1 先验损失与本轮一次前向得到的相机起点合并计作一项收益。

## 3. 必须处理的相机与地图问题

### 3.1 内参和像素约定

已核对 [Step14A TRAIN 缓存清单](../step14A_vggt_deeplie_pose_refinement_v1/vggt_train_pose_manifest.json) 以及服务器 14 份 TRAIN predictions.npz 的 SHA256。每轨迹 K 为 15×3×3，预测深度为 15×392×518×1。VGGT 预处理版本 `a288dd0f14786c93483e45524328726ab7b1b4ce`，crop 模式将 160×120 RGB 放大至 518×392，本批次没有竖向裁剪。K 以处理后的像素为单位。按宽高分别缩回原分辨率，210 帧的预测 fx 最小、中位、最大为 102.84、126.49、189.43 像素，fy 为 101.34、125.32、186.89 像素。使用单帧焦距代表全部相机会改变射线。

- 固定像素坐标约定，保存图像变换 A，按 K 原图 = A⁻¹ K 处理图计算。当前批次按连续图像边界坐标，焦距分别乘 160/518、120/392。其他比例需恢复裁剪和平移，任何补边都要记入 A。VGGT 的 geometry.py 以整数像素网格反投影，历史 gsplat 和 initialize 采用 j+0.5、i+0.5。若按 VGGT 整数中心复用射线，先将主点加 0.5 转成边界坐标，再做逆缩放。插值、反投影、PnP 与光栅化要共用同一约定。用 TRAIN 像素做往返投影，检查半像素偏移和 x/y 互换。
- [renderer_6dof.py](../../src/gs/renderer_6dof.py#L10) 已接受 K 和批 K。但历史 run_method、calibration、evaluate 单帧调用把相同 K 传给所有相机。新适配器须在调用处按图像索引取 Kᵢ，且将反投影用的 K 与对应帧绑定。可单列已知固定设备内参的对照，此条件需在结果中显式声明，不能替代预测 K 的 RGB 路线。
- 留出图像不参加 VGGT 推理或内参估计。主 NVS 在所有高斯冻结后才由独立评分器读取目标相机的基准 K 和外参，并明确标记为已知目标相机。若要考察未知目标相机定位，另立任务和评价协议。

### 3.2 不同轨迹的共同坐标系

1. 将 TRAIN 轨迹和图像 ID 固定，选预先指定的第一条 TRAIN 轨迹首相机为场景原点。只使用 TRAIN RGB 的跨轨迹匹配、三角测量、稳健 PnP 与回环一致性，或仅由 TRAIN 执行的共享视觉重建，估计每条轨迹首帧到公共系的变换 Aₐ。与主对照共享同一组锚点、关联、内参和有效帧名单。图像检索与几何验证须在每个场景内独立完成。
2. 对不含显式尺度恢复的比较，锁定同一锚点基线的原始视觉单位，归档初始全局 C2W = Aₐ Lₐᵢ 或 Aₐ L′ₐᵢ。Aₐ 为刚体，只改变原点和方向。独立视觉序列的尺度若实际不同，刚体变换无法修复这一差异。记录各轨迹重投影偏差、环路误差、深度一致性、连通分量、正深度和覆盖率。禁止对各轨迹用真值尺度、GT 首帧或半径强行统一。
3. 若纯刚体拼接不满足预注册的 TRAIN 几何一致性要求，先只报告独立局部地图的重投影诊断和覆盖失败。可另开视觉配准或 R 输入对照，对每条轨迹的相机中心、深度、点图和高斯尺度使用同一估计倍率，记录倍率来源。任何含尺度解算的跨轨迹配准需单列，不能归到无尺度的 U 收益中。图不连通时不得静默删除轨迹或把分离的局部地图拼成一个场景。
4. 固定公共原点相机和尺度规范，防止联合优化任意漂移。只在评分阶段，用预先指定的一台 TRAIN 锚相机定义 GT 查询相机到场景系的刚体换基。该相机只参与坐标表达，不能用来反推训练相机或高斯。未恢复尺度的分支若用 1 视觉单位对应 1 m，须将结果标为单位假设下的 NVS，说明它同时受尺度、相机和重建影响。禁止基于留出视图拟合 SE(3)、Sim(3) 或倍率。若需要物理尺度的主评价，可另设预先声明的独立标定输入对照。

### 3.3 三维初始化和观测边

优先使用共同的 TRAIN 视觉特征轨迹和固定的原始视觉起点建立一份共享稀疏点云，或由 TRAIN VGGT 的预测深度反投影。用该起点的相机、内参和对应深度坐标建立共同高斯快照，在同一输入组内各修正方法加载完全相同的快照，单独测量改变相机起点的收益。另设端到端对照，在各自修正后的相机下用相同像素 ID、点数、颜色和随机种子重新三角测量，验证点云与相机同步调整的影响。两个实验回答不同问题，分别报告。

- 深度是相机 z 值，使用 d K⁻¹[u,v,1]ᵀ。若用原始 world_points 需先换到首帧系，再使用轨迹锚点。局部相机位置被修正后，不能默认缓存的原始点图仍与修正射线一致。检查正深度、遮挡、重投影误差及跨帧一致性。Step14A 缓存没有存置信图，不能把缺失置信度当成实测筛选依据。
- 不能沿用由 GT 加噪相机生成的旧 initial_gaussians.pt。若沿用真实 TRAIN 深度或旧 Step9 RGB-D 边，须单独命名为 RGB-D 辅助实验。纯 RGB 分支删除这两项依赖。首轮主比较可只用光度位姿优化，后续需要物理边时从 TRAIN RGB 匹配和预测深度重建，检查其单位及与 VGGT 同源的偏差。
- 原始尺度影响深度有效阈值 0.2–8、近远裁剪 0.05–30、高斯 log 尺度限幅、平移学习率和累计平移限幅。这些旧常数具有数值单位。记录触界率与裁剪率，先在 TRAIN 预检并统一锁定。使用相同数值时标记单位假设。不得按每条轨迹的半径改写起点或借用留出数据调节阈值。R 输入需将对应深度和三维点按有记录的原尺度变换同步转换，不能把原生 VGGT 深度当成米制深度。

## 4. 下一阶段的具体文件改造清单

下表列出未来适配工作。优先新建独立场景驱动和数据适配器，保留旧实验复现入口。

|旧入口|建议新增或替换的行为|
|---|---|
|`scripts/step13b/campaign13b.py` 的 data_assets、noise_matrices、run_cell，以及 `scripts/step12b/campaign.py` 的 setup|单独准备仅含 TRAIN 场景、轨迹、帧号、RGB 路径和预测缓存摘要的清单。用视觉初始化替换 pose_index(train)、noisy_cameras 和历史噪声校验。加载冻结接口，记录每轨迹输入、输出、锚点、方法、K、变换和 SHA256。禁止复用训练时已读取完整 transforms 的数据对象。|
|`scripts/step12b/campaign.py` 的 priors、method_constraints，`scripts/step7a_constraints.py`|主对照仅前向调用修正器一次。另测旧 D1 约束时只从已冻结模型及已归档训练统计加载，停止从相机真值重算 normalizer 或 RMS。检查先验坐标系与新场景系是否兼容，新的观测边仅由 TRAIN 构造。|
|`scripts/run_po3dgs_6dof.py` 的 initialize、run_method、retract_pose|增加视觉点云初始化入口、可选诊断参考及显式 optimize_pose 开关。目前仅 method 等于 E2 或提供 pose_constraints 时才会启用相机 Adam，单改方法名会静默固定相机。移除训练时的 GT 诊断和 E0 路径，更新协议中固定写死的 RGB-D、人工噪声描述，锁定公共锚点。|
|`scripts/run_step7a_deeplie_3dgs.py` 的 calibration，`scripts/step13b/campaign13b.py` 的 select_weights|按当前 TRAIN 视觉起点、逐帧 K 及新观测重新标定可选辅助损失，不借用 N10 历史倍率。仅比较初始化时统一损失与超参数，不加可学习先验。|
|`scripts/run_po3dgs_6dof.py` 的 evaluate，`scripts/step13b/campaign13b.py` 的 score、`report13b.py`|独立评分进程根据全部终步 checkpoint 的封存清单打开留出相机和 RGB。记录查询相机来源、逐视图 K、坐标换基和单位假设。输出逐视图、逐轨迹及等权场景汇总，区分数值失败与正常分数。|
|`src/gs/renderer_6dof.py`、`src/gs/gaussian_model.py`、`src/gs/losses.py`|保留 gsplat 光栅化、参数化与光度定义。相机索引、转换和坐标审计由外部适配器负责。|

## 5. 建议先做的真实下游实验

1. **预注册与数据隔离。** 先做 office_2 / 401 工程 Pilot。正式损失配置由独立 TRAIN 内划分或按轨迹交叉验证确定。若使用折内指标做选择，重建折内依赖监督的先验、标定与修正器，不能把当前完整 TRAIN 权重当作折外预测。Step14C-U 的 TRAIN 输出是同场景有监督结果，后续须补充跨场景或严格折外复验。历史 VAL 已观察，只能作探索性评估。
2. **成对初始化。** 固定同一场景配准办法与同一配置，在 U0、U-G、U-M、U-D 间比较。在 R0、R-G、R-M、R-D 内平行比较。先固定相机，再在相同高斯初始化和光度目标下解冻相机增量。只比较同模型同配置的 U 与 R 来考察额外尺度步骤，同输入同配置的 D 与 M 来考察结构差异。跨输入若改变了点云和深度单位，明确其为整条流程的差异。
3. **检查与预算。** 候选预算沿用 Step13B 的 30 步预检、15 步预热。所有方法从独立初始状态重启，正式预算 3000 步，前 600 步固定相机，固定终步，统一采样顺序、点数和随机种子，记录几何有效性、梯度、显存、耗时、检查点哈希。旧先验是否在优化过程中继续生效另做开关实验。
4. **冻结后评分。** 先封存全部分支的高斯和相机，再用 3 条共 45 个 VAL 目标相机评估 PSNR、SSIM、LPIPS，另报 TRAIN 位置、旋转和 RPE。保留每一视图及失败率。同一 TRAIN 锚点仅用于定义评分坐标，禁用 GT 最优拟合。已知查询相机 NVS 会在评分时读取 GT，相机和像素仅由评分器使用。留出相机、RGB、深度、特征都不得进入建图、VGGT 输入、初始化、梯度标定、训练、姿态微调或 checkpoint 选择。禁止使用 Step12B 的 300 步 VAL 拟合为此主对照加分。TEST 保持封存。

**结论边界**　逐轨迹推理可用后，下一项工作是验证 TRAIN 场景配准、相机与点云尺度一致性、独立评分器。位姿修正精度本身不能证明 3DGS 新视角合成收益。
