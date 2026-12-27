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
