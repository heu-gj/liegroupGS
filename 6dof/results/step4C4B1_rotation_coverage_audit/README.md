# Replica rotation coverage audit — Step4C4B-1

结论：E，主要缺口是大角度非Y/复合旋转；候选池与实际曝光必须区分。详见 [diagnosis.md](diagnosis.md)、[summary.json](summary.json)。

服务器完整证据目录：`6dof/outputs/MS_SE3_DeepLie/step4C4B1_rotation_coverage_audit/`。此Git目录只含报告、聚合CSV及只读脚本副本。逐Pair记录、checkpoint和原始数据不上传。provenance_scripts用于审阅；原执行脚本在服务器outputs/scripts内，勿在归档目录直接运行。

101–400步28800个Pair ID与历史schedule、训练日志和checkpoint核对一致；1–100步仅由冻结schedule和执行证据恢复，非独立逐步日志。

![rotation_angle_distribution](../../figures/step4C4B1_rotation_coverage_audit/rotation_angle_distribution.png)

![rotation_direction_comparison](../../figures/step4C4B1_rotation_coverage_audit/rotation_direction_comparison.png)

![stage_rotation_exposure](../../figures/step4C4B1_rotation_coverage_audit/stage_rotation_exposure.png)

![train_validation_rotation](../../figures/step4C4B1_rotation_coverage_audit/train_validation_rotation.png)

![trajectory_rotation_distribution](../../figures/step4C4B1_rotation_coverage_audit/trajectory_rotation_distribution.png)

历史时间诊断的原样归档：[Step4C4A](../step4C4A_time_diagnostic_v1/diagnosis.md)。
