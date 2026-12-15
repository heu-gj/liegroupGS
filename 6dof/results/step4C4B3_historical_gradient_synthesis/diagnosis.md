# Step4C4B-3 历史梯度冲突整合诊断

## 一句话结论

现有证据支持开展一个小规模、单因素的 Loss 协调 Pilot，但还不能说梯度冲突导致了低有效秩。Metric–Equivariance 冲突随 C0 训练自然减弱，effective rank 同期提高；然而大角度 Treatment 也减弱了冲突并改善等变性，却使两个场景的 effective rank 都略降。这一反例说明梯度冲突最多是多个因素之一。

本阶段只读取历史结果并重新整理已有数值，没有训练、参数更新、GPU、test 数据或 3DGS 操作。

## 历史梯度时间线

所有数值均来自共享 Encoder 的六个固定 train-only 诊断 batch。余弦小于零记为冲突；`n/6` 是 batch 计数，不是六次独立随机重复。

| 条件 | Step | Reconstruction–Metric | Reconstruction–Equivariance | Metric–Equivariance |
|---|---:|---:|---:|---:|
| C0 | 100 | +0.1412，1/6 | -0.2587，6/6 | **-0.7068，6/6** |
| C0 | 200 | -0.0396，4/6 | -0.1132，4/6 | **-0.2952，5/6** |
| C0 | 300 | -0.1947，4/6 | -0.1179，5/6 | **-0.1722，5/6** |
| C0 | 400 | -0.0955，3/6 | -0.1085，5/6 | **-0.0031，2/6** |
| Treatment | 200 | -0.0062，3/6 | +0.0486，2/6 | **-0.2088，4/6** |

这张表回答了第一个问题：Metric–Equivariance 冲突确实随训练减弱，但“所有 Loss 冲突自然消失”并不成立。到 step400，Reconstruction–Equivariance 仍在 5/6 个 batch 冲突；优化竞争只是从最初很强的 Metric–Equivariance 关系转移为更复杂的三目标权衡。

梯度方向和梯度大小必须分开解释。乘入实际 Loss 权重后，Metric/Equivariance 平均梯度范数比从 step100 的 0.727，变化为 step200 的 0.935、step300 的 1.340、step400 的 1.099。冲突减弱不是简单因为某一项梯度消失。Treatment step200 的该比值为 1.017，尺度更接近，但仍有 4/6 个 Metric–Equivariance 冲突 batch。

## 冲突与有效秩是否同步

| 条件 | Step | office_0 Val Rank | office_1 Val Rank | office_0 Val Eq RMSE | office_1 Val Eq RMSE |
|---|---:|---:|---:|---:|---:|
| C0 | 100 | 1.6705 | 1.3137 | 0.6484 | 0.9025 |
| C0 | 200 | 2.1863 | 1.6218 | 0.6001 | 0.6265 |
| C0 | 300 | 2.2498 | 1.6520 | 0.3487 | 0.4021 |
| C0 | 400 | 2.2659 | 1.6835 | 0.2600 | 0.2622 |
| Treatment | 200 | 2.1187 | 1.5998 | 0.5569 | 0.5893 |

从 C0 step100 到400，冲突减弱、rank 上升、PC1 能量集中缓解和等变误差下降同时发生。但变化不成比例：step300 到400 的 Metric–Equivariance 平均余弦从 -0.1722 几乎归零，而验证 rank 只增加 0.0161（office_0）和 0.0316（office_1）。同期两个场景的验证旋转 RMSE 都从 step300 回升。这说明“继续消除该冲突”不能自动推出谱结构和全部位姿指标继续改善。

六自由度 Jacobian 在所有检查点保持满秩。局部可辨识性没有随低全局 effective rank 一起坍缩；它描述每个位姿附近六轴是否有响应，而 covariance effective rank 描述整批 latent 在数据分布上的全局能量方向，两者本来就可以不同。

这里只有一个 seed、四个时间点和六个固定 batch。上表可以证明同时发生和构成机制线索，不能支持因果回归，也没有使用简单相关系数冒充因果证据。

## 大角度 Treatment 的关键反例

Baseline 与 Treatment 都从同一 seed401 step100 模型和 Adam 状态出发，使用同一 step101–200 schedule、Pair ID、顺序、网络、Loss 和优化预算。梯度诊断也使用同一六个原始固定 batch，因此 step200 是严格配对比较。

- Metric–Equivariance：`-0.2952, 5/6` 改善为 `-0.2088, 4/6`。
- Reconstruction–Equivariance：`-0.1132, 4/6` 改善为 `+0.0486, 2/6`。
- office_0/office_1 固定验证 Pair 等变 RMSE 分别改善 7.20% 和 5.93%。
- 大角度非 Y 几何探针分别改善 5.82% 和 5.55%。
- office_0 rank 却从 2.1863 降到 2.1187；office_1 从 1.6218 降到 1.5998。
- 位姿重建没有一致改善。

因此，补充大角度旋转主要改善了它直接监督的等变行为。Effective rank 是全数据 latent covariance 的谱性质，还受 Metric、重建、原数据分布和各方向能量分配共同影响。冲突只小幅改变，且样本只有六个固定 batch；这不足以抵消或识别其他机制。

## Variance Loss 为什么没有保证 rank

实际目标为：

`L = L_rec + 0.1 L_metric + 0.1 L_var + L_eq`

其中：

`L_var = ReLU(0.01 - mean_k Var_pop(z[:,k]))`

它约束的是协方差迹除以16，也就是平均总方差下限。一个 latent 方向携带绝大多数能量、其余方向接近零时，平均方差仍可超过0.01。因此它在数学上不保证 PC1 占比、最小特征值或 effective rank。

观测结果与此一致：B0 step100 六个固定 batch、C0 step101–400 的300步、Treatment step101–200 的100步中，Variance Loss 全为零；梯度路径存在，但阈值没有触发。office_1 step400 的 PC1 占比仍为85.56%，验证 rank 仍只有1.6835。历史 step1–100 没有逐步日志，所以不能声称它从训练开始就从未激活，也不能仅凭它为零断言实现错误。

## 五项假设判断

| 假设 | 判断 | 主要依据 | 限制 |
|---|---|---|---|
| H1 训练时间不足 | 部分支持 | 100→400 两场景 rank、等变性和位移重建总体改善 | office_1 未过2；后期旋转重建回升 |
| H2 Replica 运动覆盖不足 | 部分支持 | B1 发现 ≥60° 非 Y 曝光近乎缺失；B2 补样改善对应等变性 | 补样没有提高 rank 或一致改善重建 |
| H3 Metric 与 Equivariance 优化竞争 | 部分支持 | step100 为 -0.7068、6/6；训练后冲突明显减弱 | Treatment 是冲突减弱但 rank 下降的反例；单 seed、六 batch |
| H4 总方差下限不能保证 effective rank | 支持 | 由 Loss 数学定义直接成立，且观察区间内始终未触发 | 不能据此断言它是低 rank 的唯一成因 |
| H5 重建与几何等变目标存在权衡 | 部分支持 | 后期等变性继续改善而旋转重建回升；Rec–Eq 冲突持续 | 尚未对这对 Loss 做受控干预 |

## 对研究问题的明确回答

1. **梯度冲突是否自然减弱？** Metric–Equivariance 是；三组关系整体不是，Reconstruction–Equivariance 到 step400 仍冲突5/6。
2. **是否与有效秩改善同步？** 宏观同向，但不同步、不成比例，不能解释为因果。
3. **大角度 Treatment 是否改变冲突？** 是，三组冲突都减弱，尤其 Rec–Eq；样本规模不足以判断稳定效应。
4. **冲突是否可能造成低 rank？** 可能是贡献因素之一；Treatment 反例排除了“冲突减弱必然提高 rank”的简单解释。
5. **是否值得做 Loss 协调？** 值得做一个最小、可证伪 Pilot，不值得直接扩大正式实验。
6. **应优先协调哪两项？** 首先是共享 Encoder 上的 Metric 与 Equivariance，因为它有最强历史冲突和清楚的配对时间线；同时必须监控 Reconstruction–Equivariance，防止冲突转移。
7. **现在是否修改 Variance Loss？** 不在同一实验修改。它确实不能保证 rank，但应另做谱约束单因素实验，否则无法归因。
8. **是否保留大角度 Treatment？** 保留为运动覆盖诊断资产；下一项 Loss 协调实验使用原始 C0 数据，避免同时改变数据和梯度规则。

## 下一步最小可证伪实验

从同一 C0 seed401 step100 checkpoint 出发，用原始 Pair pool 和冻结 schedule 训练到 step200：Control 保持原加权求和；Treatment 只在共享 Encoder 上，对 `0.1 L_metric` 与 `L_eq` 使用预注册的对称冲突投影。网络、Loss 数值、权重、Variance Loss、学习率、优化预算和数据全部不变。

只有在两个场景都同时满足“Metric–Eq 冲突降低、验证 rank 不低于 Control、等变性不低于 Control、位姿重建没有实质恶化”时，才初步支持协调机制。若冲突下降而 rank 仍不升，H3 作为低 rank 主要原因会进一步被否定，后续应转向独立的谱防塌缩实验。

本阶段没有执行该实验。
