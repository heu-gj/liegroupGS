# Variance Loss审计

## 实际定义

项目代码为：

`mean_variance = mean_k Var_pop(concat(z_i,z_j)[:, k])`

`L_var = ReLU(0.01 - mean_variance)`

训练权重为0.1。它对一个batch内192个端点latent计算16维逐维population variance，再取16维平均。这个量等于协方差迹除以16；它只要求总方差达到下限，不要求每个方向都有方差，也不约束特征值均衡、最小特征值、PC1比例或effective rank。

## 是否激活

- Step4C4B0 step100的六个固定batch：`mean_variance=0.071840–0.157837`，均高于0.01；loss与Encoder梯度均为0。
- Step4C4A实际训练step101–400：300/300步的Variance Loss为0；记录的mean variance范围0.125821–0.203275。
- Treatment实际训练step101–200：100/100步的Variance Loss为0；mean variance范围0.125066–0.193769。

这说明它在已观察的受控续训区间没有参与优化。历史step1–100没有逐步loss日志，因此不能声称它从训练开始就从未激活。

## 梯度路径

Loss没有stop-gradient。若 `mean_variance<0.01`，梯度可以通过zi/zj传入Encoder和Gauge；Decoder不在该路径。当前固定batch上它属于“connected but zero”，不是图断开。

## 为什么总方差足够仍会低秩

例如，一个latent方向具有较大方差、其余方向接近零，16维平均方差仍可超过0.01。此时PC1占比可以很高，effective rank仍接近1。历史结果正符合这种可能性：所有观测训练步Variance Loss为0，但office_1验证PC1占比从step100的93.32%到step400仍有85.56%，有效秩仅从1.3137升至1.6835。

这证明当前 Variance Loss 在数学上不保证 `effective_rank>=2`。Effective rank 在本研究中仅作为 latent 能量集中程度的辅助诊断，因此这不等于模型失败，也没有证明该 Loss 导致了位姿恢复、等变性或泛化问题。不能仅凭其为0断言实现错误。

## 研究建议

当前没有足够证据建议为了提高 effective rank 而修改 Variance Loss、增加谱正则或扩展网络。下一项最小实验继续固定原始数据与现有 Variance Loss，只诊断 Metric–Eq 共享 Encoder 梯度协调是否改善实际几何指标。只有未来证明特定 latent 集中方向稳定对应位姿恢复、等变性或跨轨迹泛化错误，才有必要重新讨论防塌缩目标。
