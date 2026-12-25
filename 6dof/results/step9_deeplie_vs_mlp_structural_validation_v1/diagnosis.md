> 此页为首次审计记录。补齐数据后的当前状态见 [Replica 数据准备](dataset_structure.md)。

# Step9 · 新场景可用性审计

**阶段一停止。** 在现有项目资产和本机数据目录中，找到 **0 个符合要求的新场景**，低于协议要求的 3 个。C1 与 MLP 的结构性对照尚未开始，A–D 实验结论均待验证。

| 已核对的数据 | TRAIN / VAL | 有效 TRAIN RGB-D 边 | Step9 状态 |
|---|---:|---:|---|
| Replica office_0 正式 v2 | 210 / 45 | 508 | 已用于 Step7/8 |
| Replica office_1 正式版本 | 210 / 45 | 477 | 已用于 Step7/8 |
| office_0 旧 v1 和 TRAIN 扩增版本 | 同一个场景的旧版或扩增资产 | 不适用 | 同一个已使用场景 |
| 其余 16 个历史 Replica 场景 | 未找到现有的独立 6DoF TRAIN/VAL | 未找到对应的观测图 | 未满足资格条件 |

历史清单中的 apartment_0–2、frl_apartment_0–5、hotel_0、office_2–4 和 room_0–2 记录的是原服务器上的网格、导航网格、场景配置和纹理。当前主机无法访问清单所指的 /shares/zhangqun/Camera_pose_representation/replica_dataset，共享目录 /data1/datasets 为空。现有冻结 6DoF 采样清单只覆盖 office_0 和 office_1。场景可用性表里的 210/45 张与边数量来自既有 TRAIN/VAL 归档。本轮只读取数据清单头部和历史统计，未解码 TEST 位姿或读取 TEST 图像与指标。

已核对 Step7 的 0.05 m / 5° 经验 RMS 噪声和右局部施加方式。Step7 标定用八张单图光度梯度范数的中位数作参考，辅助项用整张 TRAIN 观测图。Step9 需要在新场景上锁定相同相机范围和采样定义的梯度标定，以及实际估计 VAL 相机的评价方式。模型公平性审计、数值标定、Smoke 和正式训练均待前置条件满足后执行。本轮没有初始化 CUDA 或运行优化器。

恢复需要至少三个新场景的独立 6DoF TRAIN/VAL 位姿、内参、RGB 和深度数据，以及对应的 TRAIN 观测边或可据以建立观测图的 TRAIN RGB-D 数据。待确认这些资产后，再核验运动覆盖并锁定 C1/MLP 的等监督设计。
