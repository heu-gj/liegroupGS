# Step4C-4A：C0 seed401 固定300步续训结果

单纯增加300步有明确帮助：全局能量分布、局部条件数、等变误差、重建显著改善；但office_1验证有效秩仍低于2，旋转泛化后期回升，不能宣称整体门槛通过或批准正式长训。

## 恢复和公平性

从原100步模型及Adam动量继续，原始联合场景训练、float32、batch96、Adam lr0.001、clip10、rec+0.1metric+0.1variance+eq和原normalizer均未改变。冻结schedule的零基100–399行共28800个pair曝光，两个场景各14400对；每个pair有两个端点，不能当作57600张独立图像。原算法的真实/纯平移/纯旋转/耦合比例各25%，未换balanced池、未引入OOD补采样。

CPU两线程，实际300次更新壁钟时间 2.591 s；完整加载、检查点、评估流程 51.987 s。GPU1有他人进程，未使用任何GPU或停止任何他人进程。新checkpoint保留model、Adam、global step、完整配置、Python/NumPy/Torch RNG、完整原始schedule及下一行游标；数据池外部引用有SHA。恢复模式为受控续训（旧RNG缺失、历史GPU转CPU），不承诺逐位原运行重现。

## 完整秩进展

|场景|全局step|Train有效秩|Val有效秩|Val PC1|Val PC1+2|Val ≥2|
|---|---|---|---|---|---|---|
|office_0|100|2.0015|1.6705|83.64%|98.07%|未通过|
|office_0|200|2.8106|2.1863|76.67%|88.12%|通过|
|office_0|300|2.9089|2.2498|76.03%|88.23%|通过|
|office_0|400|3.0453|2.2659|76.08%|86.96%|通过|
|office_1|100|1.8324|1.3137|93.32%|99.21%|未通过|
|office_1|200|2.7346|1.6218|86.98%|96.42%|未通过|
|office_1|300|2.8315|1.6520|86.45%|96.60%|未通过|
|office_1|400|2.9243|1.6835|85.56%|96.18%|未通过|

原45个验证相机scope不变。中心化协方差/(N−1)，不对latent做L2归一化或whitening；负特征值截0，按熵指数算effective rank。主结果float32复用原实现；局部Jacobian诊断转float64。全16维谱及协方差分别在raw/spectrum_step*.csv与raw/evaluation_step*.pt。

## 原始相机位姿重建（不是RGB定位）

|场景|step|Train平移RMSE mm|Val平移RMSE mm|Train旋转RMSE°|Val旋转RMSE°|Train rec|Val rec|
|---|---|---|---|---|---|---|---|
|office_0|100|394.95|457.56|36.590|77.968|0.104783|0.195074|
|office_0|200|144.76|124.32|14.799|18.630|0.021659|0.026912|
|office_0|300|87.05|113.36|14.120|17.372|0.016262|0.024454|
|office_0|400|38.41|62.05|13.500|19.462|0.013448|0.026619|
|office_1|100|451.64|444.43|42.663|48.168|0.133183|0.126987|
|office_1|200|132.00|125.37|15.240|16.993|0.021075|0.023462|
|office_1|300|83.10|92.64|14.459|17.523|0.016439|0.021475|
|office_1|400|37.43|45.45|14.156|17.770|0.014474|0.020512|

rec是原始相机集合上t与旋转列MSE之和；历史checkpoint selection口径还含split的合成目标（Train1362/Val333），已另列于pose_reconstruction_progression.csv，不混作45张验证评价。所有MAE、xyz分量和逐帧矩阵/误差也保留。两个场景100→400重建显著改善，但office_0的Val旋转300→400从17.372°升至19.462°，office_1从17.523°升至17.770°。本阶段不据此回选更好checkpoint或加步数。

## 六自由度可辨识性

|step|rank6数量/510|最小奇异值最小值|最大规范化条件数|
|---|---|---|---|
|100|510|0.00201075|52.8467|
|200|510|0.00292609|45.7715|
|300|510|0.00371455|32.0247|
|400|510|0.00640121|20.5369|

J=dE(T Exp(Du))/du，D为50mm×3和5°×3，六个局部轴全部非零。每个时点全部510个位姿都保存六个奇异值和六轴列范数；固定首/中/尾位姿、多epsilon有限差分全部通过。局部可辨识性和全局分布有效秩衡量不同性质，不能以J满秩替换rank≥2门槛。

## 等变性（验证集场景宏平均，越低越好）

|冻结数据来源|运动组|100|200|300|400|
|---|---|---|---|---|---|
|2B_frozen_pairs|all_frozen_pairs|0.775416|0.613297|0.375399|0.261087|
|2B_frozen_pairs|pure_translation/small|0.610182|0.586627|0.432753|0.242122|
|2B_frozen_pairs|pure_translation/large|0.618140|0.595564|0.426387|0.245202|
|2B_frozen_pairs|pure_rotation/small|0.831277|0.793791|0.603376|0.601785|
|2B_frozen_pairs|pure_rotation/large|0.860094|0.781054|0.554754|0.560418|
|4C3_fixed_synthetic_probe|coupled/all|0.695301|0.654717|0.473668|0.418669|
|4C3_fixed_synthetic_probe|large_rotation/all|0.655757|0.615371|0.498216|0.474428|
|4C3_fixed_synthetic_probe|near_pi/all|0.593411|0.571350|0.481377|0.462169|
|4C3_fixed_synthetic_probe|noncommuting2/all|0.649456|0.645668|0.501651|0.438017|
|4C3_fixed_synthetic_probe|noncommuting3/all|0.661087|0.607320|0.461252|0.388437|
|4C3_fixed_synthetic_probe_pooled|ID|0.718036|0.580550|0.378317|0.266470|
|4C3_fixed_synthetic_probe_pooled|OOD|0.645263|0.616298|0.480476|0.426504|

每场景误差为sqrt(sum||E(Tj)−M(Tj inv(Ti))E(Ti)||² / sum||P(Tj)−P(Ti)||²)，再取两场景平均。2B pair的small/medium/large沿用train导出的联合平移旋转score分桶；4C3 probes是历史冻结的诊断合成运动，large_rotation为90–170°、near_pi为179–179.999°，不能混同2B的large档。ID/OOD严格复用既有train-only阈值及位置范围标注；合并ID/OOD数值只汇总七种固定probe，完整逐桶结果保留，空桶不填0。

整体冻结pair误差持续下降；纯平移改善明显。旋转并非每个桶单调改善：纯旋转large从300步0.554754升至400步0.560418，旋转验证重建也有回升。不能只报告总平均并宣称所有运动均改善。各真实轨迹、纯合成运动、ID、OOD结果在equivariance_progression.csv与raw/equivariance_scene_macro.csv中分开。

## 损失和竞争

|step|两项损失（encoder参数空间）|平均梯度cosine|冲突batch数|
|---|---|---|---|
|100|reconstruction / metric|0.141194|1/6|
|100|reconstruction / equivariance|-0.258708|6/6|
|100|metric / equivariance|-0.706787|6/6|
|200|reconstruction / metric|-0.039616|4/6|
|200|reconstruction / equivariance|-0.113187|4/6|
|200|metric / equivariance|-0.295238|5/6|
|300|reconstruction / metric|-0.194715|4/6|
|300|reconstruction / equivariance|-0.117897|5/6|
|300|metric / equivariance|-0.172201|5/6|
|400|reconstruction / metric|-0.095505|3/6|
|400|reconstruction / equivariance|-0.108549|5/6|
|400|metric / equivariance|-0.003142|2/6|

使用4B0同一六个train-only固定batch（每场景3批），在冻结副本上求各项独立梯度，没有额外参数更新。metric-eq从100步−0.706787、6/6冲突，变为400步−0.003142、2/6冲突。原来的强冲突并非持续不变；余下个别batch仍有冲突，不能从均值接近0推断每批一致。梯度冲突的变化和有效秩改善同时发生，不足以证明前者是后者的唯一原因。

训练每步损失均已保存，权重不变。方差floor在300个新增更新中均未激活；平均总方差阈值并不约束谱的均匀程度。原100步以前逐步loss缺失，不补造1–100曲线。损失曲线仅绘新增101–400步骤的更新前batch loss；检查点评价是更新后的模型，口径明确。

## 逐问结论与下一步

1. office_0验证有效秩1.6705→2.2659，提高且过2。
2. office_1为1.3137→1.6835，提高但未过2；两个场景整体门槛未通过。
3. Val PC1占比均下降（83.64%→76.08%，93.32%→85.56%），能量仍有明显集中。
4. 每个时点510/510 Jacobian满秩，最差条件数52.85→20.54，六轴保持有效。
5. 等变总体下降，但纯旋转大档后期小幅回升；不是所有桶单调下降。
6. 位姿重建从100到400大幅改善；后期旋转有泛化回升。
7. 400步Train/Val仍有差距：office_0平移38.41/62.05mm、旋转13.50/19.46°；office_1平移37.43/45.45mm、旋转14.16/17.77°。
8. metric-eq冲突明显缓解但未在每批消失。
9. 单纯延长训练有帮助，支持“100步不足”的部分解释；不支持“100步低秩即不可逆坍缩”，也不证明时间是全部问题。
10. 结果有A的部分证据及D的后期权衡，不能机械归为全面A；B的字面条件“验证没有提升”和C“秩没有变化且冲突持续很强”均不符合实际。

最小下一步：先利用现有checkpoint与train-only数据定位旋转轴/轨迹覆盖和残余误差，再预注册只改变Pair采样的对照，保留相同模型/初始化、Adam及训练预算，使用本次原始采样结果作时间对照。若研究损失权重则另开独立单因素实验，不能与采样同时改。以上仅为建议，没有执行。暂不进入正式5000步或3DGS。

## 限制与文件

- 单个seed、100→400的固定预算时间诊断；无多种子因果普适性结论。
- 历史RNG缺失且GPU改CPU，因此是加载同一模型/Adam并接续同一Pair序列的受控续训，不是逐位历史恢复。
- 有效秩由有限分布决定，满秩局部Jacobian不保证全局谱均衡；office_1低有效秩不等同于完全表示塌缩。
- 未使用测试指标、未选择最佳checkpoint；200/300/400均报告，400为预注册终点。
- 合成ID/OOD用于几何诊断，不能冒充RGB观测或真实轨迹定位；ID/OOD标签与阈值继承4C3，不重调。
- 未比较新P/B方法，不能据此证明Deep Lie优于物理约束或改善3DGS相机优化。
- 六轴为右局部rho/phi，不将phi三轴当作全局Euler角；连续旋转输入保持原完整SO(3)。

所有200/300/400 checkpoint独立进程加载成功；路径和SHA见checkpoint_manifest.json。恢复依据见resume_audit.md与audit/resume_verification.json。42,458个历史文件的复核以audit/protection_verification.json为准；交付验收以delivery_verification.json为准。

![Rank](figures/rank_progression.png)

![Loss](loss_curves.png)

![Pose](figures/pose_reconstruction.png)

![Equivariance](figures/equivariance_progression.png)
