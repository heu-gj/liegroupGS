# Step4C4B-4 Metric–Equivariance 梯度协调 Pilot

## 最终判定：C，Pilot失败

PCGrad 确实改变了优化机制，也带来了明确的等变性收益；但它没有通过训练前冻结的非劣化门槛。office_0 验证平移 RMSE 从 0.124320 m 上升到 0.128012 m，恶化 2.97%，超过预注册的2%边界。因此按协议判定 No-Go，不继续修改 PCGrad，也不扩大随机种子或训练预算。

## 梯度机制

同一组六个固定 train-only batch 上，原始 Metric–Equivariance 平均余弦从 -0.295238 移到 -0.189404，冲突从 5/6 降为 4/6，机制门槛通过。100个训练更新中有 93 步触发投影；投影只作用于共享 Encoder，Decoder 与 Gauge 保持原总 Loss 梯度。

冲突发生了部分转移：Reconstruction–Equivariance 从 -0.113187、4/6 变为 -0.167917、5/6。这说明只协调 Metric–Eq 并没有使三目标关系整体改善。

## 实际几何指标

|场景|指标|Control|PCGrad|相对变化|
|---|---|---:|---:|---:|
|office_0|Val translation RMSE (m)|0.124320|0.128012|+2.97%|
|office_0|Val rotation RMSE (deg)|18.629553|18.671038|+0.22%|
|office_1|Val translation RMSE (m)|0.125372|0.124605|-0.61%|
|office_1|Val rotation RMSE (deg)|16.992786|16.961233|-0.19%|
|office_0|Val equivariance RMSE|0.600138|0.517409|-13.78%|
|office_1|Val equivariance RMSE|0.626456|0.545551|-12.91%|

两场景等变性宏平均改善 13.35%，超过3%实际收益门槛。大角度固定探针也改善。位姿四项 RMSE 的宏平均改善为 -0.60%，没有达到3%。这里的位姿指标是 latent→pose 重建，不是 RGB 相机定位。

六轴 Jacobian 在两个场景均保持45/45满秩；最大条件数从 30.735/45.772 降到 30.243/42.088。局部六自由度可辨识性没有退化。

## Effective rank

office_0 验证 effective rank 从 2.1863 变为 2.2015；office_1 从 1.6218 变为 1.6233。这些数值仅描述 latent 能量集中，未参与成功判定，也不据此建议修改网络或 Loss。

## 研究结论

本实验排除了“只要消除 Metric–Eq 冲突，所有几何指标都会改善”的简单假设。PCGrad 明显改善等变性和 Jacobian 条件，但 office_0 平移恢复越过非劣界，且 Reconstruction–Eq 冲突加重。单 seed 和六个固定 batch 不能证明普遍因果，但预注册 No-Go 已足以停止当前 Loss 协调分支。

下一步不应继续调 PCGrad、Loss 权重或 Variance Loss。按协议转回物理 SE(3) 与 RGB-D 相对运动观测的相机优化主线，利用已有可靠边与图结构开展最小、独立的局部优化验证。本阶段未启动该后续实验。

## 执行边界

从同一 C0 seed401 step100 模型和完整 Adam 状态受控续训，原始 Pair、顺序、曝光、Normalization、网络、Loss 数值与预算均未改变；历史 RNG 缺失已披露。恰好100次 optimizer.step，global step200停止。未读取test、未使用GPU、未运行3DGS、未重训Control。
