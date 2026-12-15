# Step4C4B-3 可比性审计

## 结论

Step4C4B0、Step4C4A 的 C0 step100/200/300/400，以及 Step4C4B-2 Treatment step200 的三组梯度余弦可以直接比较。它们使用同一组六个固定 train-only 诊断 batch、相同 Pair 顺序、相同 `representation_loss`、相同 float64 诊断口径，以及相同的共享 Encoder 六个参数张量。所有诊断均为只读 Autograd，没有执行参数更新。

Step4C4B0 的 step100 记录与 Step4C4A 重新评价的 step100 记录逐 batch 核对，cosine、`norm_a`、`norm_b` 的最大差异小于 `1e-14`。因此时间线中的 step100 使用信息更完整的 B0 原始记录，避免重复计数。

## 固定 batch 与参数范围

- 六个 batch：office_0、office_1各三个，每批96个 Pair。
- 来源：历史 original schedule 的零基行94–99；每个场景将两个历史48-Pair子批按保存顺序合并成96 Pair。
- 这些 batch 是固定场景内诊断 batch，不是历史训练时混合场景96-Pair batch的逐位重放。
- 参数范围：Encoder的六个参数张量，即12→64→64→16 MLP的三个线性层权重与偏置。
- Decoder不参与 Metric/Variance/Equivariance；Gauge虽在图中，但Metric/Eq因正交换基不变性仅产生舍入量。因此本报告采用共享Encoder口径。
- `conflict` 表示该batch聚合梯度余弦小于0，不是逐样本冲突率，也不是六个统计独立样本。

## Loss与权重

实际训练目标始终为：

`L = 1.0 L_rec + 0.1 L_metric + 0.1 L_var + 1.0 L_eq`

CSV中的 `norm_a/norm_b` 是未加权分项梯度范数。`weighted_norm_a/weighted_norm_b` 才是乘以训练权重后的实际贡献。正权重不会改变余弦方向，但会改变相对步长。本报告同时保留两套范数及比值。

## Baseline与Treatment step200

两者均从同一个 C0 seed401 step100 model与13组Adam状态出发，采用相同的schedule第101–200步、相同Pair ID与顺序、相同网络、loss、normalization、batch size与学习率。唯一训练数据差别是Treatment将预注册的152个唯一合成Pair替换为固定大角度版本，实际曝光460次。

二者step200梯度诊断仍在相同的原始六个固定batch上完成，不是在Treatment batch上完成。因此这是一项严格的“训练数据条件改变后，模型在同一诊断输入上的梯度关系”配对比较。

## 精度与限制

- checkpoint参数与Pair最初以float32保存，梯度诊断统一转float64。
- 4C4A与Treatment均为受控续训：历史step100 checkpoint没有RNG快照，但模型无Dropout/BatchNorm，Pair schedule显式冻结。
- 只有一个seed、四个时间点、六个固定batch。可描述同时发生和局部机制，不能据此完成因果回归。
- Rank、谱、重建和等变性使用相同冻结train/val口径；没有读取test。
- Step4C4B-1仅提供运动覆盖背景，不提供模型梯度，不与梯度时间线混合。
