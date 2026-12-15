# Replica-6DOF 继续实验决策报告

本报告生成于2026年12月14日（Asia/Singapore）。用户已确认继续使用 `/shares2/zhangqun/LiePoseGS`；原指定 `/data1/users/zhangqun/projects/LiePoseGS` 在当前主机不存在。历史文件的11月日期按文件原值保留，本轮不沿用执行主机日期。只使用 Replica 数值数据，全程CPU、冻结模型，无新训练、数据生成、Gaussian或相机优化。

证据根目录：`/shares2/zhangqun/LiePoseGS/6dof/outputs/replica_6dof_continuation_audit_v1`。本次只读审计的结果与历史实验的结果明确分开。

## 结论

**本轮完成继承审计与补充诊断，不开始新的正式训练，也不重跑smoke。** 原4C-3没有通过预设smoke门槛；现有证据确认早期能量集中而非恒定编码，但没有匹配seed401后续状态证明告警会消失，也没有明确的单因素代码修复可以据此放行。

保留原effective rank门槛2、原5000步/seed401–403计划、原210/45/45数据划分和全部旧checkpoint。没有把未完成C1/C2/C3标成训练失败，没有引用MS或GridCell成绩补齐正式四组指标。

## 最终九项回答

1. **实际场景**：Replica office_0正式v2与office_1的1B处理版本。office_0 v1是拒绝证据，不用于正式比较；上游根与所有图像/完整pose映射已恢复。没有使用MP3D或其他数据。
2. **4C-3执行**：C0 seed401 smoke主步200，恢复测试额外2步；只保存100步checkpoint。200步现场未持久化，100步val有效秩1.67050/1.31374，低于2；C1/C2/C3与所有正式5000步run未执行。
3. **有效秩不足**：val covariance前两PC占98.07%/99.21%，能量集中；轨迹分布本就相关，早期模型进一步强化集中，原平均方差下限不约束有效秩。已确认这些现象，尚未定位损失/采样的唯一因果因素或证实永久坍缩。
4. **完整6DOF是否正确**：是，数据有三平移与完整SO3、捕获roll/pitch/yaw变化。T_c2w/OpenCV/Y-up、[rho,phi]、右局部更新、左右共轭和Adjoint正确。不要混入后期MS的[omega,v]排序或任何3DOF定义。
5. **六轴是否有效**：本轮C0在两个场景全部510个train/val位姿J rank6，最小奇异值约0.00201（50mm/5°单位），FD通过。局部条件数最差52.85，不能拿完整2B模型旧4.34上限套给早期C0。
6. **等变性是否通过**：群矩阵组合/指数/逆与解析接口通过；学习编码器闭合仍非零，真实捕获trajectory也有偏差。不能宣布Deep Lie等变性问题已解决。
7. **是否开始正式训练**：没有，GPU未占用、optimizer steps=0、相机/Gaussian更新=0，未训练RGB/DeepLie或新分支。
8. **新增文件**：根results下五份要求报告；独立代码在 `/shares2/zhangqun/LiePoseGS/6dof/scripts/replica_6dof_continuation_audit_v1`，原始诊断与图在 `/shares2/zhangqun/LiePoseGS/6dof/outputs/replica_6dof_continuation_audit_v1`，配置在 `/shares2/zhangqun/LiePoseGS/6dof/configs/replica_6dof_continuation_audit_v1`；旧目录只读。
9. **最应做什么**：先把早期低有效秩、局部可辨识性、最终约束用途分开，以独立新版本明确单因素恢复/修正假设、预先冻结验收时点与完整日志，再决定是否授权smoke。不得直接继续5000步或因为告警不永久就降低门槛。长期几何优化也要承认RGB-D异常尾部与旧C闭合偏差，优先独立观测/公共物理基线，不能绕过历史MS路线停止结论。

## 已确认、未确认及可执行边界

已确认：路径迁移请求与实际环境不同，用户明确选择shares2；正式Replica处理数据可完整加载、hash一致；历史记录未显示新的正式C0–C3训练；C0低有效秩可复现，局部六轴非零；无有限样本数值collision；方差损失不能保障熵rank。

未确认：100步低有效秩是否随训练恢复、原门槛在早期的预测能力、改权重/采样/网络能否独立解决问题、任何新方案是否改善实际3DGS。不能用新阈值、未授权训练或旧test试错回答。

用户“若代码错误或表示坍缩则独立修正分支”的前提当前没有获得足够明确的单因素修复证据：全局低有效秩不等于常量或六轴断裂。已知原smoke日志落盘不及时是历史工程缺陷，足以要求未来先修logging，但它不会解释/修复低秩，也不构成重跑已有smoke的理由。

当前根目录没有可用Git工作仓库信息，不伪造commit/修正分支。若以后明确数学/代码缺陷，先以新独立版本实现一个改动、保留原C0对照、预先保存每验收前checkpoint及每步loss/时间/显存，再按用户授权smoke；本轮只是报告此方案，没有实施更改或新训练。

## 完整性与可追溯性

原保护集合42429个历史普通文件（3dof、6dof、results、configs、ms_se3_deeplie），开始前保存SHA-256/大小/mtime，结束核验见 `/shares2/zhangqun/LiePoseGS/6dof/outputs/replica_6dof_continuation_audit_v1/audit/protection_verification.json`。新结果只允许三个独立命名空间及要求的五份根报告。核心C0 SHA `384c80d228d75f1f3ce00b5cd2a7fea68cf160c3064e25948eeaaf8e6280b9b6`、旧A/B/C权重和metadata来源在inventory/manifest中保存。3dof仅字节保护，没有作为数值/训练数据源。

图表完整来源CSV/PT：全协方差谱、各轴控制响应、每帧Jacobian及FD、全部latent近邻、精确合成与真实trajectory分开。既有数值与本次补充数字来源分别标明，未用测试GT选参或新评价。

最终交付校验见 `/shares2/zhangqun/LiePoseGS/6dof/outputs/replica_6dof_continuation_audit_v1/audit/delivery_verification.json`。交付通过表示审计文件可读且历史受保护，不表示smoke或正式训练通过。
