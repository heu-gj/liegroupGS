# 下一阶段最小可证伪实验

## 问题

在保持原始C0数据、网络、Loss值和总训练预算不变时，只协调共享Encoder上的Metric与Equivariance梯度，能否改善六自由度位姿恢复、等变性和未见轨迹诊断，同时保持局部Jacobian有效？Effective rank仅作辅助观察。

## 最小设计

从同一个C0 seed401 step100 checkpoint出发，使用原始Pair pool与冻结schedule第101–200步，CPU两线程，100次更新：

- Control：原C0标准加权求和。
- Treatment：仅在共享Encoder上，对 `0.1 L_metric` 与 `1.0 L_eq` 使用预注册的冲突投影，例如对称PCGrad；Decoder的重建梯度和Gauge路径保持原实现。

不使用Step4C4B-2大角度Treatment，因为同时改变数据与梯度规则会失去单因素归因。不修改Variance Loss，不改权重，不调学习率，不增加step，不使用val选择规则。

## 预注册评价

- 同一六个固定batch上的三组梯度余弦、加权梯度范数和冲突比例。
- office_0/office_1 train与val effective rank、PC1/PC12和完整谱，作为辅助诊断而非成功门槛。
- 冻结Pair与固定大角度探针的等变误差。
- 位姿平移/旋转重建误差与train/val gap。
- 六轴Jacobian秩、最小奇异值和条件数。

## 可证伪判据

协调机制只有在两场景均满足以下方向性条件时才获得初步支持：Metric–Eq冲突降低；验证等变性和固定未见轨迹诊断不低于Control；位姿重建没有实质恶化；六轴Jacobian保持有效。Effective rank只作辅助解释。若冲突降低但几何和定位指标不改善，协调机制缺少实际价值；若主要几何指标改善而rank不升，仍按几何效果评价，不因rank单独否决或修改Loss。

这只是单seed Pilot，不足以形成最终结论。通过后才考虑多seed；失败则保留负结果，不扩大训练。
