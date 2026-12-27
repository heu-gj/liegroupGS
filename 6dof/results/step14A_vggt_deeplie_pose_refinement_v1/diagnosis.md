# Step14A · office_2 / seed401

TRAIN 尺度超出预设范围，已暂停六自由度训练。B0 在 VAL 上按每单位 1 米比较，首帧归一化后的平移 RMSE 为 445.597 mm，旋转 RMSE 为 4.5551°。尺度不明时前者只表示数值偏差。逐轨迹刚体和 Sim(3) 拟合仅作诊断。

- traj_000: scale or radius ratio outside [0.8, 1.25]
- traj_001: scale or radius ratio outside [0.8, 1.25]
- traj_002: scale or radius ratio outside [0.8, 1.25]
- traj_003: scale or radius ratio outside [0.8, 1.25]
- traj_004: scale or radius ratio outside [0.8, 1.25]
- traj_005: scale or radius ratio outside [0.8, 1.25]
- traj_007: scale or radius ratio outside [0.8, 1.25]
- traj_009: scale or radius ratio outside [0.8, 1.25]
- traj_010: scale or radius ratio outside [0.8, 1.25]
- traj_011: scale or radius ratio outside [0.8, 1.25]
- traj_012: scale or radius ratio outside [0.8, 1.25]
- traj_014: scale or radius ratio outside [0.8, 1.25]
- traj_015: scale or radius ratio outside [0.8, 1.25]
- traj_016: scale or radius ratio outside [0.8, 1.25]
- TRAIN median scale outside [1/1.1, 1.1]
- TRAIN scale Q3/Q1 exceeds 1.1

TRAIN 逐轨迹留一诊断中，每次只用另外 13 条轨迹估计一个共享倍率，汇总平移 RMSE 从 728.27 mm 变为 452.71 mm，14 条中有 12 条改善。这些诊断未用于 VAL 或训练。若轨迹间变化明显，单独评估 RGB 尺度预测或仅旋转修正。禁止逐条用 VAL GT 校准。

历史 D1 没有专用位姿修正头。正式实验必须从核验过的权重开始，先审计 TRAIN 尺度，再依次运行 100 步 Smoke 和独立初始化的 1000 步 Pilot。本次没有完成四组真实位姿比较，不能判断修正收益、等变误差或下游价值。

VGGT 训练数据包含 Replica，具体帧重叠未知。本实验只报告 TRAIN 和 VAL，不声称独立 TEST 或零样本泛化。

## A100 实测与尺度处理提案

冻结官方 VGGT，office_2 每条轨迹 15 帧，14 条 TRAIN 和 3 条 VAL。每条轨迹独立以首帧为原点。表中为全部帧平方误差汇总后开方。原始值假设一个输出单位等于一米，ATE 与位置 RMSE 同义。以下两种拟合都使用各自轨迹真值，只用于诊断。

| 数据 | 方式 | 位置 RMSE (mm) | 旋转 RMSE (°) |
|---|---|---:|---:|
| TRAIN | 原始 | 728.27 | 4.129 |
| TRAIN | SE(3) 拟合 | 387.07 | 55.964 |
| TRAIN | Sim(3) 拟合 | 102.13 | 55.964 |
| VAL | 原始 | 445.60 | 4.555 |
| VAL | SE(3) 拟合 | 230.55 | 15.323 |
| VAL | Sim(3) 拟合 | 34.70 | 15.323 |

对齐最小化相机中心的平方距离，未约束朝向。在接近直线的轨迹上，绕轨迹轴的旋转可能很不稳定。拟合后朝向误差增大，不能用拟合后的位置改善推断姿态也改善。原始 VAL 的 k=1 到 k=10 旋转 RPE 从 1.152° 增至 4.990°，可独立研究旋转漂移。

TRAIN 的 Sim(3) 倍率范围 1.402 至 5.047，中位数 2.715，Q3/Q1 为 1.719。固定首帧、仅拟合倍率的投影法得到另一候选中位数 2.594，二者拟合自由度不同。没有将任何拟合值写回 VGGT 缓存。VAL 三条轨迹的诊断倍率分别为 1.229、2.381、2.012。官方[训练归一化实现](https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/training/train_utils/normalization.py)按点距归一化，无法从外参直接读出米制尺度。[论文训练数据](https://arxiv.org/html/2503.11651v1)包含 Replica，具体帧重叠未知。

### 提议的下一轮，尚未执行

1. 保留原始 B0。增加仅乘 TRAIN 共享倍率的 B0-S，并单独报告。将 TRAIN 内逐轨迹留一的 452.71 mm 作为待超越的尺度基线。现阶段不把共享倍率视为已解决尺度问题。
2. 用冻结 VGGT 的预测焦距、预测深度分位数、相邻相机中心距离分位数构成每轨迹特征。仅从 RGB 推理得到这些值。用 TRAIN 投影倍率的对数作目标，拟合低维岭回归。14 折按完整轨迹留一，标准化和正则强度选择均在折内训练子集进行。检验汇总 RMSE、逐轨迹胜负和最坏轨迹。禁止将 GT 深度、相机内参、起点或轨迹编号作为输入。
3. 若尺度预测相对共享倍率同时降低留出 RMSE 和中位轨迹误差，再评审是否开启米制训练。用折外预测生成 TRAIN 校准输入，用全部 TRAIN 重拟合并冻结后生成 VAL 校准输入。为校准后的输入另报无修正基线，B1、B2、B3 共享同一输入。只将相对该基线的改善归于修正网络。
4. 若尺度仍不可靠，先比较固定平移的 SO(3) 右局部修正和尺度归一化轨迹形状误差。单列结果，避免声称米制六自由度能力。保留原定 100 步 Smoke 与 1000 步 Pilot 顺序，完成 Pilot 后再评审。
5. 历史 D1 缺少修正头。当前无法据此判断 DeepLie 相对 MLP、多跨度相对单跨度的收益，或训练后的等变性与跨轨迹稳定性。暂不进入 3DGS。
