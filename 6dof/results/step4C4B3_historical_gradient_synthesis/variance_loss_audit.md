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

这证明当前Variance Loss在数学上不保证 `effective_rank>=2`，但没有证明它是训练失败的唯一原因，也不能仅凭其为0断言实现错误。

## 研究建议

如果研究目标明确要求多方向谱覆盖，未来可以单独比较逐维方差下限、协方差去相关或最小特征值类约束。但不能与Metric–Eq协调同时修改，否则无法归因。下一项最小实验应先固定原始数据与现有Variance Loss，只改变Metric–Eq共享Encoder梯度的协调方式；谱正则另立单因素实验。
