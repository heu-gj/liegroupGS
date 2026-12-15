# Step4C4B-2 synthetic angle support Pilot

Pilot completed exactly at global step200 (100 new optimizer updates) and stopped. No test set, 3DGS, extra seed, loss change, network change, or post-step200 update was used.

## Core comparison

|Scene|Metric|Baseline step200|Treatment step200|Delta|
|---|---|---:|---:|---:|
|office_0|val_effective_rank|2.1863098|2.1187282|-0.067581654|
|office_0|val_PC1_fraction|0.76666939|0.78066951|+0.014000118|
|office_0|val_translation_RMSE_m|0.12431996|0.12916885|+0.00484889|
|office_0|val_rotation_RMSE_deg|18.629553|18.745623|+0.11606979|
|office_0|val_Jacobian_condition_max|30.735153|37.883974|+7.1488201|
|office_1|val_effective_rank|1.6217662|1.5998064|-0.021959782|
|office_1|val_PC1_fraction|0.86977518|0.87574571|+0.0059705377|
|office_1|val_translation_RMSE_m|0.12537169|0.1249461|-0.00042559952|
|office_1|val_rotation_RMSE_deg|16.992786|16.974667|-0.018119812|
|office_1|val_Jacobian_condition_max|45.771516|47.216866|+1.44535|

Both versions use the same C0 seed401 step100 model and Adam state, same frozen rows101-200 and Pair order. The treatment changes only the pre-registered rotation magnitude of 152 fixed unique synthetic Pair IDs.

Actual treatment exposure was 460/9600 (4.7917% of all Pair exposure; 9.5833% within synthetic_rotation+synthetic_coupled). Unique Pair fraction remains 38/384=9.8958% per scene/type. These denominators are intentionally distinct.

170-179 degree samples appeared on 60 training steps, with 93 exposures; all latent values, residuals, losses and gradients were finite: True.

The source checkpoint has no stored historical RNG snapshot. Model parameters and all 13 Adam states were restored exactly; explicit schedule makes Pair exposure deterministic, and the model has no dropout or batch normalization. This remains a controlled continuation rather than a bitwise restoration of the historical RNG stream.

Detailed rank, full 16-dimensional covariance spectrum, pose reconstruction, Jacobian, frozen-probe equivariance, angle-axis buckets and gradient-conflict results are in the CSV and raw files. The conclusion must be based on the observed deltas in summary.json rather than the intended coverage change.

## 等变性与旋转分桶

|场景|评价|Baseline|Treatment|相对变化|
|---|---|---:|---:|---:|
|office_0|Val frozen-pair equivariance RMSE|0.600138|0.556925|-7.20%|
|office_1|Val frozen-pair equivariance RMSE|0.626456|0.589307|-5.93%|
|office_0|大角度非Y探针|0.640520|0.603265|-5.82%|
|office_1|大角度非Y探针|0.592393|0.559511|-5.55%|
|office_0|小角度探针|0.645850|0.633559|-1.90%|
|office_1|小角度探针|0.606096|0.589703|-2.70%|

大角度X/Y/Z/Composite四类探针在两个场景均改善。大角度总体下降6.00%（office_0）和5.35%（office_1），没有发现以小角度等变性退化为代价。170–179°样本共曝光93次，分布在60个训练step，latent、残差、loss和梯度全部有限。

## 表示质量与权衡

等变性改善没有转化为有效秩改善。office_0验证有效秩下降3.09%，office_1下降1.35%；两个场景PC1占比上升，表示反而更集中。office_0平移/旋转重建分别变差4.85 mm/0.116°；office_1仅改善0.426 mm/0.018°，幅度很小。六自由度Jacobian仍为90/90满秩，但最大条件数均上升。

metric–equivariance梯度冲突从baseline的5/6批、平均余弦-0.295，变为4/6批、-0.209；冲突减弱但仍存在。数据支持范围不足确实解释了一部分大运动等变误差，但不是有效秩不足的充分解释。

## 结论

原假设得到部分支持：固定10%左右唯一合成Pair的大角度扩展，可以改善大角度非Y以及整体验证等变性，而且没有损害小角度等变性。它没有改善latent effective rank、PC1能量集中、Jacobian条件数或位姿重建的一致性，因此不支持直接扩大该采样策略或开展正式多种子训练。

下一步最有辨识力的单因素实验应针对仍存在的metric–equivariance梯度竞争，而不是继续增加角度范围。当前结果也不构成启动3DGS的依据。
