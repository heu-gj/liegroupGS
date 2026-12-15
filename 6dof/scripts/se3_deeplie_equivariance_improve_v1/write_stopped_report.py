from common import *

def main():
 s=read(OUT/'summary.json');audit=read(OUT/'audit/smoke_failure_readonly_checkpoint100.json');eq=read(OUT/'equivariance_loss_audit.json');sample=read(OUT/'motion_sampling_audit.json');init=read(OUT/'protocol_audit.json');v=audit['metrics'];rows=[]
 for scene,x in v.items():rows.append(f"| {scene} | {x['code_total_variance']:.6f} | {x['code_effective_rank']:.6f} | {x['translation_RMSE_m']:.6f} | {x['rotation_RMSE_deg']:.3f} |")
 text=r'''# 6DOF-4C-3：审计、采样冻结及 smoke 停止报告

2026-11-18。**本阶段未完成正式四组实验；在首个C0 smoke阶段按预设门槛停止。** 没有启动12组5000步正式训练，没有C1/C2/C3训练结果，不能报告三种子稳定性、改进效果或声称等变性问题已解决。

## 已完成工作

1. 只读复核原2B模型、训练入口、配置、采样器、规范化A/B矩阵、decoder、损失、optimizer/checkpoint和4C-2诊断代码；来源SHA见 `protocol_audit.json`。
2. 原101/202/303的随机初始化逐字节digest复原成功，与旧配置和checkpoint一致；历史Adam状态可加载。为新401/402/403各生成独立fresh初始化，四组计划共享同seed同状态，不从旧C微调。
3. 冻结C0–C3的两因素定义与训练预算。C0/C1保留原C已有等变项1.0，“无”解释为不增加额外等变项；C2/C3另加几何规范化监督。否则删除原C项将不再是原始基线。
4. 完成train-only均衡池和三seed确定采样序列，得到5948个新几何合成pair，双场景合计93728个balanced池pair（原真实pair+新合成）。所有新目标位置在各场景train包围盒，旋转合法SO(3)。没有伪装成RGB或使用渲染监督。
5. 用户明确批准完整SO(3)与单独标记OOD后，冻结train-only留一完整训练轨迹的覆盖阈值，未以4.08°间隔替代：office_0 30.7853°、office_1 33.4331°。ID/OOD判据为目标旋转到该场景全部train旋转的最近角度是否超过上述train-only P95，校准样本是每个train位姿到其他train轨迹的最近旋转角。
6. 预定每个balanced batch：24真实ID、24纯平移ID、12纯旋转ID、12耦合ID、12纯旋转OOD、12耦合OOD，合计75%ID/25%OOD。每seed计划480000曝光，360000ID/120000OOD。**这是预先保存的采样计划，不是实际训练曝光。** C1/C3尚未训练，真实曝光为0。
7. 152个场景×类型×幅度×轴桶中150个有样本。两个场景的大幅竖直纯平移桶因相机高度范围不足为空，未超包围盒填充或伪造。旋转/耦合保留ID/OOD不同子池，原C0/C2样本完全保留；旧合成pair本身可超经验位置域，另列位置OOD统计而不改原基线。
8. 完成8个固定train batch的初始梯度标定，额外项候选lambda为0.00935786 / 0.02807358 / 0.08422075，尚未通过验证集选定任何一个。C2/C3原计划同候选、同搜索预算、共享选择值，未进行搜索训练。
9. 物理GPU1通过UUID绑定，逻辑cuda:0，显存上限10%；启动前可用24175MiB、利用率0%。未停止任何其他进程。只有C0 seed401的短smoke使用GPU，没有RGB、Gaussian、相机图或3DGS训练。

## 首个 smoke 为什么停止

首个C0 seed401 smoke主优化执行至200步，在验证群作用、局部rank和全局code covariance的组合断言行失败。代码未在该断言前持久化200步统计或模型，因此**不能把以下100步数值写成200步数值**，也不虚构200步具体指标。

保存的 `smoke/C0/trial0/resume_step100.pt` 可以严格加载；对它只读复算，确认预先固定的code有效秩门槛已不满足：

| 保存的100步checkpoint | code总方差 | covariance有效秩 | Val平移RMSE(m) | Val旋转RMSE(°) |
|---|---:|---:|---:|---:|
METRICS

门槛是原2B已有的有效秩<2坍缩告警；没有看完结果后更改阈值。该检查失效已足够触发用户规定的停止规则，故不继续后续smoke/正式训练。

需要准确解释：code不是常量，总方差仍约1；4个只读训练位姿的局部Jacobian全部rank6，规范化条件数15.12–25.61，有限差分最大绝对误差2.65e-10。群作用逆检验通过。全局协方差能量集中和局部六维敏感性是不同概念，并不矛盾。这里只确认**早期低有效秩告警**，不是证明C0最终5000步会持续坍缩、不能收敛或数学实现错误。

原防塌缩项只惩罚跨维平均方差低于0.01，不能保证协方差有效秩≥2；有足够总方差时仍可能有低有效秩。这是源码层面的已确认差异，但不能在本轮擅自改损失或验收时点。

数学与梯度检查没有发现需要修改SE(3)接口的证据。未将告警归结为大角度OOD训练：**失败的是原始采样的C0，尚未使用新的balanced采样。**

## 梯度路径审计

原始群动作矩阵是已知齐次表示的可训练正交换基，正常规化center/scale是buffer，不训练。gauge_upper参与optimizer，但欧氏等变项对正交换基本身不敏感。

初始第一个train batch的梯度范数：原总损失encoder0.020749、decoder0.391464、gauge0.005699；重建项对gauge0.005699；原等变项encoder0.014646、gauge约1.49e-10；额外规范化等变项encoder0.220989、gauge约4.73e-9。后两项gauge量级符合浮点消去精度，不能说它学出新动作族。

8个batch的原总encoder梯度与新增项方向余弦约0.371–0.643，没有在这些初始样本上发现明显反向竞争。不是整个训练过程的保证。loss路径、W定义和全部标定数据见 `equivariance_loss_audit.json`。

额外W是由物理pair运动特征能量及train P10 floor决定的标量×I，对同一pair固定，不依赖latent大小或S，不能靠正交换基降低这一项。C2/C3额外项只使用同batch的既有精确合成pair，未增加样本曝光。它是现有等变监督的规范化重加权，不能称为新增群结构或独立观测。

## checkpoint恢复与日志的可用范围

100步checkpoint含完整model与Adam状态，独立只读加载通过。smoke程序在101/102步比较原进程和恢复分支的继续更新，断言已越过后才到200步验收行；但比较数值存在内存、未在异常前写入文件，不能伪造一个精确最大误差。恢复分支额外执行2步，单列为恢复测试开销，不计正式预算。

本次日志实现存在一个可明确改进的工程问题：smoke逐50步loss和计时保存在内存，原计划验收后写出，异常使这些中间日志没有持久化。已保留原始traceback和100步checkpoint，不重复训练来补造历史曲线。因此实际GPU训练秒数、峰值显存、完整smoke loss曲线均标为不可用。不能将文件mtime跨度冒充GPU时间。正式训练预算与搜索预算尚未消耗。

不把200步当成4000/5000步实验，也不把smoke100验证误差放进正式四组指标。所需CSV的正式模型行使用 `not_run_preflight_failed` 和空指标，没有填0。

额外只读使用已冻结的train/val探针评价保存100步模型，结果位于 `smoke/C0/trial0/readonly_probe_ID_OOD_metrics.csv`、`readonly_probe_per_axis_gradients.csv`，每行保留旋转OOD、位置OOD、绝对/相对等变误差、组合误差及两端六轴梯度。该评价不选择lambda、不更新模型、不能替代四组对照。

## 四组状态及预算

| 组别 | 原计划采样 | 额外等变项 | 正式seed401/402/403 | 实际训练 |
|---|---|---|---|---|
| C0 | 原始 | 无（原C等变项保留） | 全部not_run_preflight_failed | 仅seed401 smoke200步；保存100步checkpoint |
| C1 | 均衡ID+OOD | 无（原C等变项保留） | 全部not_run_preflight_failed | 未训练 |
| C2 | 原始 | 固定W、lambda待选 | 全部not_run_preflight_failed | 未训练 |
| C3 | 均衡ID+OOD | 与C2相同候选 | 全部not_run_preflight_failed | 未训练 |

原计划每组5000步、batch96、Adam1e-3、无scheduler、clip10、验证/保存250步、日志50步、原始训练重建等损失相同。C0/C2共享精确原始采样序列，C1/C3共享均衡序列，四组同seed共享fresh初始化。额外项的前向/反向有额外计算成本，应报告实测时间，不能用相同step宣称完全相同计算量。

`training_configs/` 已保存12个状态为不可启动的计划配置；C2/C3 lambda仍null，不制造“已选定配置”。C2/C3各3次200步候选搜索、C0/C1单次200步smoke是原计划，实际只有首个C0执行，后续为0。完整三种子正式统计、最佳/最终模型、收敛曲线和正式ID/OOD泛化指标均不存在。

## 当前能回答什么

- 原初始化和训练协议是否可恢复：是，3个历史seed逐字节验证。
- train-only采样、OOD和曝光计划是否冻结：是；与val/test无关，用户补充约束已记录。
- 数学接口是否需要改：未发现证据，维持原定义。
- smoke是否全部通过：否；早期低有效秩触发停止。
- C1是否优于C0、C2是否有效、C3是否互补：未训练，不能判断。
- 接近pi、长链、残余梯度是否改善：没有正式模型比较，不能判断。
- 是否真正解决等变性：没有证据，不能宣称成功。
- 是否进入RGB-D相机图优化或3DGS：否。

下一步只建议先审查**早期smoke验收时点与原2B有效秩门槛的适用性**：一个200步预检查中使用正式表征秩门槛是否应被视为不可逆坍缩，还是仅瞬态预警，需要独立、预先冻结的恢复/诊断方案支持。必须明确授权并形成新协议版本，不能在本轮原地放宽门槛、延长smoke或继续正式训练。此建议不表示已经确认门槛错误，也不表示允许忽略告警。

若以后获准恢复，还应先将smoke日志、每个验收前checkpoint与独立检查项立即flush，完整保存失败现场和时间/显存；随后按原两因素设计执行，不增加第三个结构/损失变更因素。当前未执行这些后续训练。

## 保护和交付

所有新代码在 `SCRIPTPATH`，配置在 `CONFIGPATH`，输出在 `OUTPATH`。所有历史目录保持只读。

开始快照40730个历史文件，结束SHA-256/大小/mtime_ns复核结果见 `audit/protection_verification.json`。历史9个A/B/C最佳checkpoint另按来源manifest核对。没有旧数据、划分、manifest、代码、checkpoint或结果被覆盖。

交付包含协议审计、12组计划配置、采样审计、损失/梯度审计、停止状态CSV、checkpoint清单、summary、本报告、实际smoke只读指标和2张状态/采样图。`motion_coverage_comparison.csv`明确区分已冻结计划曝光与实际smoke曝光；不会把计划当实验。正式对比图仅展示NOT RUN状态，不伪造loss曲线或四组指标。

最终状态：**按预设smoke门槛停止，正式实验未完成；未自动启动任何后续阶段。**
'''
 text=text.replace('METRICS','\n'.join(rows)).replace('SCRIPTPATH',str(SCRIPT)).replace('CONFIGPATH',str(CFG)).replace('OUTPATH',str(OUT))
 with (OUT/'diagnosis.md').open('x') as f:f.write(text)
 write(OUT/'audit/protocol_stop_report.json',{'date':'2026-11-18','status':'stop_preflight_gate','formal_run_count':0,'root_report':str(OUT/'diagnosis.md'),'rule':'User section8: stop if codecollapse; preflight frozen covarianceeffrank threshold2 from2B','failed_200state_not_saved':True,'readonly100confirm_loweffrank':True,'no_gate_threshold_change':True,'no_new_training_after_failure':True,'no_complete_claim':True});print('STOP_REPORT_WRITTEN',len(text),flush=True)
if __name__=='__main__':main()
