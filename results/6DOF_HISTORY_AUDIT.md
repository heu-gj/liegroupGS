# Replica-6DOF 历史与数据审计

本报告生成于2026年12月14日（Asia/Singapore）。用户已确认继续使用 `/shares2/zhangqun/LiePoseGS`；原指定 `/data1/users/zhangqun/projects/LiePoseGS` 在当前主机不存在。历史文件的11月日期按文件原值保留，本轮不沿用执行主机日期。只使用 Replica 数值数据，全程CPU、冻结模型，无新训练、数据生成、Gaussian或相机优化。

证据根目录：`/shares2/zhangqun/LiePoseGS/6dof/outputs/replica_6dof_continuation_audit_v1`。本次只读审计的结果与历史实验的结果明确分开。

## 1. 实际数据来源与坐标

Replica上游只读根目录为 `/shares/zhangqun/Camera_pose_representation/replica_dataset`，当前可访问。证据：`6dof/data/raw/replica_source.json`、原baseline配置和完整metadata。此次确认参与原6DOF相机/表示实验的场景为 **office_0、office_1**，没有在已有配置/summary里发现另一个参与场景。目录存在不代表运行过实验。

| 数据版本 | 实际处理后目录 | train/val/test | transforms SHA前缀 |
|---|---|---:|---|
| office_0 v1（拒绝） | /shares2/zhangqun/LiePoseGS/6dof/data/processed/replica_office0_6dof_v1 | 210/45/45 | fbb5e82786ba09ac… |
| office_0 v2（正式） | /shares2/zhangqun/LiePoseGS/6dof/data/processed/replica_office0_6dof_v2 | 210/45/45 | c9c73779728903c9… |
| office_1（正式） | /shares2/zhangqun/LiePoseGS/6dof/outputs/replica_6dof_baseline_v1b/office_1/data/processed | 210/45/45 | 65e30b047680b76f… |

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

`/shares2/zhangqun/LiePoseGS/6dof/outputs/se3_deeplie_equivariance_improve_v1/smoke/C0/trial0/resume_step100.pt`

SHA-256：`384c80d228d75f1f3ce00b5cd2a7fea68cf160c3064e25948eeaaf8e6280b9b6`。

该文件是恢复中间checkpoint，**不是best，也不是final**。200步验收失败时model/指标仍在内存，未持久化，不能把100步数值改写成200步。原traceback在 `logs/preflight.log`，断言行检查群矩阵、局部rank和covariance；本轮只读100步独立证实code有效秩告警。

原val100有效秩office_0约1.67050、office_1约1.31374，门槛2；总方差非零，局部rank6/FD通过。C1/C2/C3未运行，不是训练失败；全部12个正式5000步run均not_run_preflight_failed。耗时/峰值显存及完整loss曲线未在失败前持久化，不可编造。后续diagnosis标注“stopped-stage交付通过”，不等于正式实验通过。

## 4. 后来出现的独立分支不能当4C-3续训

MS_SE3_DeepLie（Step1A–1D.1）是解析齐次表示、局部度量、径向损失/多尺度等另行研究。Step1C明确是人工生成H与多次条件噪声观测的小任务，不是Replica图像/相机轨迹训练集，且采用[omega,v]次序；原C0是[rho,phi]，不能直接混用。其完成的训练/后续停止结论不补齐C0–C3，也不能冒充Replica真实数据6DOF收益。本轮仅把这些文件作为历史范围审计，不加载其样本进行当前数值评价。

GridCell_SE3 Step02是9种固定编码×3seed的world XYZ解码器benchmark（27run），虽然读取Replica位姿元数据，但不是完整旋转恢复或原DeepLie表征重训，另有3DOF历史源代码依赖。本轮不导入/运行该分支和其3DOF依赖；只记录正式/提案划分区别与任务边界。不能把其translation指标混入C0六自由度等变性比较。

最新历史MS Step1D.1已明确关闭当前多尺度结构路线，提出观测驱动pilot但not_run。当前续接决策必须承认这个历史停止状态，不从旧4C-3自动重启另一条已停止路线。

## 5. 本轮执行边界

保留历史3DOF和所有6DOF文件；没有读取或运行MP3D数据、pose.txt、MP3D-dev500或其[x,z,yaw]接口，没有复制相机/划分/结果。本轮新数值仅Replica现有train/val pose与C0 checkpoint；历史test指标只在审计文本中遇到，未作新评价或选择。

重复旧实验没有必要：4C-1/4C-2完整数学表复用，本次仅补C0保存100步的全协方差、510个位姿Jacobian、方向响应、邻居/collision及六轴/真实轨迹缺失检查。无optimizer.step、训练或GPU占用。完整保护结果见独立输出的 `audit/protection_verification.json`。
