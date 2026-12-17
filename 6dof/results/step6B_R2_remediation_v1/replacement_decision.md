# 验证轨迹替换决定

**没有可新增的合格验证轨迹。** 当前项目只登记了一份与 Step6A 冻结数据吻合的 `office_1` 6DOF 数据，位于 `6dof/outputs/replica_6dof_baseline_v1b/office_1/data/processed/transforms.json`。合法验证轨迹为 `traj_005`、`traj_016`、`traj_019`，每条 15 帧，三条都已纳入 Step6B。Replica 原始场景目录提供场景资产和 Habitat 文件，未找到另一份可审计的现存验证轨迹捕获与划分。本轮保留原三条验证轨迹的独立性要求。

排除 `traj_005` 后对其余两条逐一执行原 Step6B ORB、偏移 1–3、PnP 和固定分量 A/B 拆分，观测矩阵与冻结清单逐边核验。

| 轨迹 | ORB 每帧中位数 | 有效深度 | 中位互配 | A 的 RANSAC 内点中位数 | A PnP 接受 | A 最大分量 / Chain | 可独立评价的 B 边 | 替换资格 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| traj_016 | 412 | 100.0000% | 76 | 46 | 39/39 | 15/15 / 15/15 | 39 | 已在验证集 |
| traj_019 | 787 | 99.9993% | 159 | 118 | 39/39 | 15/15 / 15/15 | 39 | 已在验证集 |

两条轨迹的 RGB-D 哈希、帧序、尺寸和相机内参核验通过，ORB 四个图像象限平均均有关键点。A/B 共享特征分量计数均为零。匹配、PnP 和选择均只使用 RGB-D、内参及帧顺序。没有用验证 GT 选择轨迹或选边。由于未登记任何独立候选，增加非相邻帧配对也无法产生新的验证轨迹，保留原窗口策略。

[逐轨统计](candidate_trajectory_screening.csv) · [替换清单](replacement_trajectory_manifest.json) · [每帧质量及独立观测图](replacement_graph_audit.json)
