# Replica-6DOF 数学与表示审计

本报告生成于2026年12月14日（Asia/Singapore）。用户已确认继续使用 `/shares2/zhangqun/LiePoseGS`；原指定 `/data1/users/zhangqun/projects/LiePoseGS` 在当前主机不存在。历史文件的11月日期按文件原值保留，本轮不沿用执行主机日期。只使用 Replica 数值数据，全程CPU、冻结模型，无新训练、数据生成、Gaussian或相机优化。

证据根目录：`/shares2/zhangqun/LiePoseGS/6dof/outputs/replica_6dof_continuation_audit_v1`。本次只读审计的结果与历史实验的结果明确分开。

## 1. 数据确实包含完整SE(3)GT

正式office_0 v2、office_1各300个完整4×4 T_c2w、逆T_w2c，以及capture_roll_pitch_yaw_deg；相邻记录具有x/y/z与roll/pitch/yaw真实变化，并非将[x,z,yaw]扩成6维常数。

本轮train+val捕获角范围（从原metadata读取，不从T随意套Euler约定）：office_0 roll −14.00°至14.00°、pitch −19.00°至19.00°、yaw −159.28°至169.01°；office_1同样roll/pitch有完整变化、yaw −159.28°至167.28°。canonical world +Y up，局部动作应以原矩阵为准。生成源码q=RotY(yaw) RotX(pitch) RotZ(roll)，再做Habitat/GL到CV注册，因此不能把这些捕获角同通用Z-up XYZ Euler或twist的phi_x/phi_y/phi_z逐项强行等同。

GT给出完整刚体变换，不表示各轴均匀独立覆盖：高度变化较小、轨迹分组相关、旋转轴和运动幅度有曝光偏置。完整姿态信息与数据支持覆盖是两件事。

## 2. 约定追踪

| 对象 | 原Replica/2B/4C定义 |
|---|---|
| 点坐标 | 列向量，T_c2w把CV相机坐标映射到canonical world |
| 相机轴 | +x右/+y下/+z前；世界+Y up |
| se(3)次序 | [rho_x,rho_y,rho_z,phi_x,phi_y,phi_z]，米/弧度 |
| Exp | R=Exp(hat(phi)), t=V(phi)rho |
| Log | principal SO3 branch，inverse-V恢复rho，不把rho冒充最终t |
| 更新 | T_new=T_current Exp(xi)，右局部相机扰动 |
| 右相对 | Oij=Ti^-1 Tj，将j相机点映射到i |
| 左相对 | gij=Tj Ti^-1，Tj=gij Ti=Ti Oij |
| 共轭 | gij=Ti Oij Ti^-1 |
| Adjoint | [[R,hat(t)R],[0,R]]，xi_left=Ad_T xi_right |

实际相机接口 `6dof/src/cameras/se3.py` 与表示/损失/训练源码已读取并指纹化。2B损失真实调用 `model.action(relative_left(Ti,Tj),zi)`，只有C把该等变项加入总损失。4B原右候选与左适配分别记录；4C正式C用gobs=Ti Oobs Ti^-1，Oobs由RGB-D独立估计并固定，不能改用当前Tj构造观测而把约束消掉。

MS后期分支使用[omega,v]的事实已单列；它需要显式坐标换序才可比较，当前没有迁移其定义到原C0。

## 3. 原Deep Lie真实结构

P(T)=A T B，A=[I/s,−c/s;0,1]、B=diag(s,s,s,1)。物理A编码vec_c(P(T))为16维；神经B/C输入t3+R9（12维），64→64→16 SiLU MLP后乘正交S。MLP没有欧拉角编码，没有全局Log输入；decoder同形16→64→64→9，输出t3和R前两列，经Gram-Schmidt重建R。

潜空间不是六个语义独立子向量的拼接；不存在可直接切片的“平移三通道/旋转三通道”。因此本轮为各输入自由度给出控制扰动响应的16×16协方差，而不编造latent分区。各自decoder、latent基不同，不可跨模型互换。

S=exp(K−K^T)，K上三角120参数，故该**基变换生成元**反对称、S正交。左动作M(g)=S[I4⊗(A g A^-1)]S^T；正规化平移(u+Rc−c)/s保留平移旋转耦合。右动作R(h)=S[(B^-1 h B)^T⊗I4]S^T，满足反同态R(h1h2)=R(h2)R(h1)。左动作M(g1g2)=M(g1)M(g2)。不同更新次序的非交换性保持，不能交换矩阵顺序。

特别注意：整个SE(3)齐次/潜空间运动生成元**不要求全部反对称**；平移生成元本来不是反对称，center共轭也可使潜空间旋转生成元带仿射项。把所有六生成元都强制反对称，会改变当前表示定义，而非修正本项目bug。

本轮C0检查：gauge生成元反对称误差0、S正交误差约6.66e-16；六生成元的矩阵指数与实际动作最大差约8.89e-16。旧4C-1还逐项验证了36对Lie bracket及左右组合。完整群矩阵不是截断二阶近似。

## 4. 哪些正确，哪些仍不通过

群矩阵准确复合与编码器满足M(g)E(T)=E(gT)是不同条件。前者成立，后者只有近似。欧氏等变项对正交换基S不敏感，不意味着整个带平移M(g)都正交；不能混为一谈。

局部Jacobian J=dE(T Exp(Du))/du使用D=(50mm×3,5°×3)。本轮C0保存100步在两个场景全部510个train/val pose均rank6，最小奇异值全局约0.00201；条件数最差约52.85。旧4C-1的4.34对应训练完成的2B旧教师，不能当成本次早期C0的上限或回归门槛。有限差分多个epsilon通过。

global latent covariance entropy有效秩不等于J的代数秩：rank6表示局部六方向有非零响应；energy集中时，协方差和J的有效秩可低，且不同定义数值不能互代。相应阈值2保持原值。

结论：现有SE3数学接口、全6轴输入和完整R矩阵表示正确；当前C0早期编码的条件数/全局能量集中和等变偏差确实需要诊断。没有证据支持改回3DOF、改欧拉差损失、强制SE3全部反对称或混入别的数据坐标系。
