# Step4C4B-2 数据预检报告

**数据预检通过，训练尚未启动。按用户最新要求停在预检阶段，等待检查。**

每场景每类从384个唯一Pair固定选择38个（9.8958%），共152个。seed401一次选择，无重选；每个ID始终通过静态treatment池查表，未选ID永远原版。只改选中目标旋转角，保留原轴、anchor、物理平移、类型、Pair ID、顺序和原尺度层标签。

## 曝光口径

|场景|类型|唯一Pair|101–200计划treatment曝光/该类总曝光|计划比例|
|---|---|---|---|---|
|office_0|synthetic_rotation|38/384|115/1200|9.58%|
|office_0|synthetic_coupled|38/384|111/1200|9.25%|
|office_1|synthetic_rotation|38/384|111/1200|9.25%|
|office_1|synthetic_coupled|38/384|123/1200|10.25%|

合计460/9600=4.7917%的全部计划Pair曝光；在两种允许改动的合成类型中为460/4800=9.5833%。这不是已发生的treatment训练曝光，实际训练更新和曝光均为0。原baseline101–400的历史实际曝光用于角度donor统计。

## 角度规则与单因素检查

角度donor仅取各场景train真实Pair在历史101–400的实际曝光，保留重复计数；分60–90、90–120、120–179三层按最大余数法分配38个，再用各层经验中点分位数取值。排除≥179°；角度与ID的分配使用固定独立随机流。没有按验证指标或新结果挑选seed。
- office_0：donor三层曝光[207, 221, 426]，每类38个对应分配[9, 10, 19]。
- office_1：donor三层曝光[213, 201, 385]，每类38个对应分配[10, 10, 18]。

完整90,084个Pair池中89,932个未选Pair逐位不变。所有anchor、两端绝对位置及右相对物理平移逐位不变；旋转轴类别不变。R满足float32精度下正交与det=1，SE(3) Exp/Log及右乘复合通过。未修改任何采样尺度标签，也没有重新执行原Pair Sampler。

|数值检查|最大误差|
|---|---|
|axis_max_component|4.123097186e-08|
|angle_recovery_deg|3.338272265e-06|
|rotation_orthogonality|1.216403689e-07|
|rotation_determinant|1.253116767e-07|
|SE3_ExpLog|9.128846135e-08|
|right_composition|7.806520941e-08|
|relative_inverse|1.780168881e-07|
|relative_translation_m|0|

原局部变换 O=inv(T_i)T_j，xi=[rho,phi]；物理平移t=V(phi)rho。此次保持t，不能声称保持rho；角度变化使Log中的rho发生必然变化，属于SE(3)坐标耦合，不是另改物理平移。固定相对平移与目标位置不能保证所有原合成点都在train包围盒内，本轮不追加位置筛选或修改。

## 大角度联合覆盖（冻结schedule预计算，未训练）

|场景|版本|区间°|X|Y|Z|Composite|
|---|---|---|---|---|---|---|
|office_0|original|60-90|0|80|0|2|
|office_0|original|90-120|0|72|0|0|
|office_0|original|120-179|0|141|0|0|
|office_0|treatment|60-90|3|82|32|21|
|office_0|treatment|90-120|10|77|12|28|
|office_0|treatment|120-179|21|166|24|45|
|office_1|original|60-90|0|63|0|3|
|office_1|original|90-120|0|79|0|0|
|office_1|original|120-179|0|123|0|0|
|office_1|treatment|60-90|12|81|17|14|
|office_1|treatment|90-120|12|95|18|17|
|office_1|treatment|120-179|16|140|34|46|

新增非Y大角度支持是真实的数据变化；是否改善effective rank、等变性及重建尚未检验，不宣称实验假设得到训练结果支持。ID/OOD仅按历史train-only阈值标注，未用其筛选。
- office_0：被选76个中旋转OOD由0变为66，冻结阈值30.785325°。
- office_1：被选76个中旋转OOD由1变为62，冻结阈值33.433086°。

## 运行与保护

CPU数据运算；无网络forward/backward、无optimizer、无GPU、无新checkpoint。未读取test标签，未使用val设计补样；frozen_data容器含train/val但生成过程只索引train。完整性SHA按不透明字节读历史文件，不构成标签用于实验。

首次报告写入因numpy.bool_不能被JSON序列化而中断；保留audit/preflight_interruption.json与audit/preflight_report.partial.json。独立脚本从已经保存的副本复核全部数值和哈希，不重新生成、不改标准、不重选Pair。

历史保护最终结果见audit/protection_verification.json及delivery_verification.json。root outputs链接至受保护3dof，故实际新增目录为6dof/outputs/MS_SE3_DeepLie/step4C4B2_synthetic_angle_support_pilot。

## 下一步

本次到此停止。用户检查通过后才可从同一step100模型与Adam状态运行原schedule101–200，唯一替换静态treatment池。此时需再核对manifest/config/输入SHA；训练不超过step200，不改损失/网络/seed，不扩展训练预算。当前没有训练指标，不能填造training_log或evaluation_metrics。

最终验收：42,633个历史文件SHA-256、大小与mtime核验通过，变化/缺失/意外新增均为0；step100/200/300/400 checkpoint哈希一致。没有新增训练checkpoint或训练日志。
