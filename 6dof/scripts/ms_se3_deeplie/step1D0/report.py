from candidates import *

def main():
    G=read(OUT/'jacobian_complementarity_audit.json');E=read(OUT/'equivariance_audit.json');F=read(OUT/'failure_modes_and_controls.json');S=read(OUT/'supplemental_geometry_audit.json');L=read(OUT/'se3_legality_audit.json');OP=read(OUT/'representation_operator_audit.json')
    summary=G['summary'];cov=read(OUT/'effective_rank_audit.json')['latent_distribution']
    text('existing_geometry_audit.md',r'''# 现有数学结构的源码恢复

2026-11-27，Asia/Singapore。所有历史源码只读；文件 SHA、完整读取行数见 artifact_inventory.json。没有实例化/运行任何历史 Pose Encoder 或 Predictor，没有读取 checkpoint、train/val/test 张量。各阶段完整报告已读取，结论必须与以下实际源码一起理解。

## 1. 坐标和实际代码

根目录是 `/data1/users/zhangqun/projects/LiePoseGS`。根 `src/scripts/outputs` 都链接到 3dof；本轮写入的只有 `6dof/scripts/ms_se3_deeplie/step1D0/` 与 `6dof/outputs/MS_SE3_DeepLie/step1D.0/`。

统一 `xi=[omega_x,omega_y,omega_z,v_x,v_y,v_z]`，旋转 rad，平移 m，列向量，`T=T_c2w=[R,t;0,1]`。t 是相机原点的世界坐标，v 是 twist 平移分量，耦合运动中 `t=V(omega)v`，两者不能互换。所有新计算只导入 `6dof/src/ms_se3_deeplie_v1/se3_ops.py`，没有重写其 Exp/Log 或改变生成元。

该文件使用 Rodrigues、稳定 sinc/小角系列，Log 使用最佳条件四元数分支及半角 V^-1。Log 返回主值，精确 pi 不存在全局唯一平滑旋转向量；Exp 在 2pi 的参数化微分可奇异。正确往返为 `Exp(Log(T))=T`，不能要求非主值 xi 原样恢复。

`compose(a,b)=a@b`，列点右侧矩阵先作用。右相对运动 `h=inv(T1)T2`、`T2=T1h`；左相对运动 `g=T2 inv(T1)`、`T2=gT1`。相机局部更新 `T Exp(delta)` 与选择左群表示没有冲突。

`Ad_T=[[R,0],[hat(t)R,R]]`，`T Exp(xi) inv(T)=Exp(Ad_T xi)`；括号 `[(w,v),(a,b)]=(w×a,w×b-a×v)`。源码 `6dof/src/cameras/se3.py` 的历史相机接口却是 `[rho,phi]=[v,omega]`，`update_pose(T,old)=T Exp_old(old)`。只能在边界显式交换分量，不能将两个 six-vector 原样互传。此为已文档化的接口差异，不是本轮修复历史文件。

## 2. 编码器到底是什么

- 原 3dof `3dof/src/lie/deep_lie.py` 是平面 location 网格和 view 网格查表，默认 6×16=96 维码；运动用反对称块以及二阶近似 `I+aB+a²B²/2`。它不构成已经验证的完整 SE(3) 编码，本轮没有运行它。
- 历史 6dof `6dof/src/se3_deeplie_v1/representation.py`：输入 12 维 `[normalized t3, row-major R9]`，学习分支 MLP12→64→64→16，另有 decoder16→64→64→9 和正交 gauge；物理分支直接 `vec_c(P(T))`。P(T)=ATB 的左右动作分别要求 AgA^-1、B^-1hB。合法的动作矩阵不等于普通 MLP 已经等变。本轮只读源码。
- MS Step1B `analytical.py`：精确 `z(T)=vec_c(T)`16 维，`vec_c(T)=T.transpose(-1,-2).reshape(16)`。左 `I4⊗g` 为同态，右 `h^T⊗I4` 为反同态。`model.py` 的未训练 `NeuralPoseEncoder` 输入实际为 `[t/translation_scale_m, R9]`，MLP12→64→64→16；它不是精确表示。
- 实际 Step1C/1C.2 训练对象是 `ms_se3_deeplie_step1c/model.py` 的 Predictor：四个位姿观测组成 24 维输入 `[Log(O0)/D, Log(inv(O0)O1)/D, ...]`，MLP24→32→32→6，共2054参数，输出 `O0 Exp(D c)`。训练损失聚合在 forward 外；三分支没有独立网络，不进入冻结 Predictor 的推理输入。它不能与16维解析编码混称。

## 3. SPD 的实际实现

Step1B `metrics.py` 的 `PositiveDefiniteMetric` 用 packed 下三角参数；`diag L=softplus(raw)+diag_floor`，`W=LL^T+epsilon I`，whitening 使用真正 `chol(W)^T`。只有正下界，没有上界、trace或condition硬界。

Step1C `losses.py` 中 Aggregation 的 W 只是固定 I6 buffer，实际 `energies()` 直接对归一化残差分块求平方和；不是三套 Cholesky，也没有独立可学习 SPD。beta 和尺度也是 buffer。若将这段代码的 W buffer 单独改成其他矩阵，当前 energies 仍不会读取它；因此不能据类名假设它已支持通用 SPD。Step1C.2 只在 train loss 外增加固定样本权重，没有改这套几何。

## 4. 三个历史尺度与原 D 的真实定义

Step1B 的 S/M/L 是 `(5deg,.05m),(15deg,.20m),(45deg,.80m)`，`u_k=D_k^-1 xi`，二次分支和等效一个 SPD，非线性分支各用 pseudo-Huber。固定满秩六维 whitening 都张成 R6，不产生新输入方向。

Step1B.1 及 Step1C 的 D 改成公共 `D=diag(15deg I3,.20m I3)`，`u=xi/D`，`qR=||uR||²,qT=||uT||²`；(a,b)_R=(1/3,3)，(a,b)_T=(1/4,4)，beta=(1,.5,.25)：

```
gS=a/(q+a), gM=q(b-a)/((q+a)(q+b)), gL=q/(q+b)
FS=a log1p(q/a)
FM=b log1p(q/b)-a log1p(q/a)
FL=q-b log1p(q/b)
Lk=beta_k[ Fk(qR)+Fk(qT) ]; LD=sum_k Lk
LD=sum_modal[ .25q+.5a log1p(q/a)+.25b log1p(q/b) ]
```

实际源码用 excess 的小 q 多项式避免相消，不 detach 门控。`grad_u Lk=2 beta_k (gk(qR)uR, gk(qT)uT)`，所以三个 scalar row 必在 span{(uR,0),(0,uT)}；rank最多2，原点0、纯模态最多1。这是明确的几何方向限制，不表示完整位姿或 Predictor 只有两自由度。

原 D 三条曲线不是常数倍；不同幅度的曲率、模态权衡以及两条 scalar row 的夹角可以不同。Step1C.3 已证明这种有限互补，不能改写为“三项完全一样”。但它没有创造新的空间轴、独立编码或三套学到的度量。

当前单非线性 SPD control：`Q=qR+qT; loss=2Q/(sqrt(1+Q/delta²)+1)`，`delta²=.8960914078850615`。本轮保持原公式，不改历史主基线。

## 5. 历史证据的使用边界

Step1A 验证合法表示/自同构/共享度量；Step1B 证明三二次分支等价单 SPD；Step1B.1 的 D 验证固定响应而非训练收益；Step1C 与 1C.1 没有稳定 D 收益并识别小残差曝光；Step1C.2 固定均衡没有整体任务收益；Step1C.3 指出二维径向共享及最强单尺度训练对照缺失。

本轮候选只由这些源码结构与数学机制提出；不打开 test/OOD 标签，不用旧测试子组排名决定候选。467 原压力探针的 group 是机制标签，不重新标成 ID/OOD。历史报告中的“SPD”“三尺度”“编码器”必须按上面的实际对象区分。未发现需要修改既有约定的冲突；重要的命名/接口歧义已明确列出，源码优先。
''')
    text('candidate_A_mathematics.md',r'''# A：非共线虚拟点轨道，合法方向约束的最小实例

## 定义、群结构及适用范围

令 T∈SE(3)，固定参考点（m）`pS=(.05,0,0), pM=(0,.2,0), pL=(0,0,.8)`；d=.2m，theta=15deg(rad)。定义三块 `fk(T)=(R pk+t-pk)/d`∈R3，联合 fA∈R9。最终只有一个固定 SPD `W=I9`，`loss=PH_delta(||fA||²)`，delta 与历史主基线相同；没有三个独立鲁棒 loss、gate 或可学习参数。

每点齐次码 `yk=T[pk;1]` 的左作用是标准四维表示 `rho(g)=g`；三块直和是合法12维表示，但它们的 rho 相同、轨道种子不同。去掉固定末位并中心化后的3维输出采用**仿射群作用**，不是3维线性完整 SE(3) 表示，也不是将 Lie algebra 按三个坐标投影后的子代数。实际“子表示”假设在这里应改称不同点轨道/方向约束。

左作用：若 q=Rpk+t，则 `q'=Rg q+tg`；中心化码的 offset 一并保留，严格满足 L(g1g2)=L(g1)L(g2)。完整半直积平移 `t12=R1 t2+t1` 未变，不能将R和t当作交换的两个独立群。

单点存在稳定子，因而**没有仅由其3维点码决定的完整右作用**。本轮保存了同一个点码经同一右运动却产生不同输出的反例。三点联合码可解析重建 T：由两条点差构造正交 frame，与参考 frame 相乘得到 R，再得 t。因此联合轨道有精确右作用 `R_h(fA(T))=fA(Th)`，它是轨道上的非线性作用，满足 `R_(h1h2)=R_h2∘R_h1`，不能宣称为9维环境空间线性表示。

## 六自由度与互补性证明

在右体坐标扰动 `T Exp(Du)`、D=diag(theta I3,d I3) 下，

```
Jk = R [ -(theta/d) hat(pk), I3 ]
G_A = sum_k Jk^T Jk
```

每块 rank3；两点联合仍允许绕连接轴转动，rank5；三点非共线，使 `v+omega×pk=0` 对全部k成立只能推出 omega=v=0，故联合rank6。三点点值全局唯一确定保向刚体变换，联合轨道也全局忠实。

这提供不同的观测核空间，超出原 D 的两个径向 scalar 方向；它没有超过一个已有的完整六维 pose code 的信息量，也没有增加外部观测。满秩后联合输入 row space仍为R6，不能宣称三份独立六自由度。

局部G的转平交叉项由实际杠杆臂产生。若所有点居中，交叉项可为0而半直积耦合仍成立。此处偏离原点的参考点会改变运动原点偏好，不是学到了场景尺度。

## 尺度含义、反例和研究价值

半径 .05/.2/.8m 是固定虚拟点的空间支撑长度；方向由三条坐标轴事先定义，无频率缩放、无改生成元。半径和方向在主实例中同时不同，所以另做因子控制：等半径不同轴依旧rank6，同一轴不同半径只有rank5，三个相同点rank3。**半径标签本身不足以产生互补性；非共线几何是关键。** 不能把任意虚拟点直接称作真实场景深度层或已经校准的相机投影约束。

三块的合并精确等于单一 I9 SPD 上的点残差，不能据此要求三个网络 head。更强地，右局部 G_A 与 T 无关，等同一个固定六维 body SPD。与该匹配单 SPD 的局部黎曼几何完全相同；可能差别在有限运动的点位移映射，而非新的局部自由度。本轮没有验证优化/学习收益。

A 为全局光滑嵌入、完整六轴，不保证 loss 全局凸。令 pbar 为点均值，C=sum(pk-pbar)(pk-pbar)^T；绕 C 的任一主轴旋转pi并设 t=(I-R)pbar，可构造非恒等的 loss 驻点，本轮真实梯度/Hessian已保存。空间尺度不均衡还会使谱熵偏低。

复杂度 O(K·3²)，K=3，输出9，零可学习参数；精确右轨道动作需要三点解析 frame 重建，不适用于离开刚体约束的任意9维向量。适合最小固定探针研究，不足以启动网络重设计。
''')
    text('candidate_B_mathematics.md',r'''# B：有界、状态相关的 SPD；作为局部度量/评分审计

## 精确定义与正定性

E为右相对位姿，主值 chart 内 `u=Log(E)/D`∈R6，q=u^Tu；K交换归一化旋转和平移三块，a=Ku，eta=1：

```
c(q)=eta q/(1+q)^2
M(u)=I6+c(q) aa^T
b(q)=c(q)/(sqrt(1+c(q)q)+1)
fB(u)=u+b(q) a(a^Tu)
```

`fB=M(u)^(1/2)u`，其中使用精确对称平方根的稳定 rank-one 公式。M对称，特征值为五个1以及 `1+eta q²/(1+q)²`，故全有限u下 `I<=M<2I`，condition<2。q=0公式也平滑，无硬切换，无本轮学习参数。

a^Tu=2uR·uT，所以评分 `u^T M(u)u=q+4c(q)(uR·uT)^2`；不只是输入幅度权重，还依赖归一化螺旋运动中旋转/平移方向对齐程度。但这是事先固定的几何先验，未得到场景或任务证据，不是新增观测信息。

## 三种不同对象不能混称

1. 主值 chart U 内可以定义右体 coframe 的黎曼度量场：`g_E(delta1,delta2)=(delta1/D)^T M(Log(E)/D)(delta2/D)`。这是光滑SPD场，**仅在 chart 范围内保证**。
2. `s(E)=u^T M(u)u` 是一般的局部非线性评分；不等于测地距离平方，也不是沿流积分得到的距离。
3. fB 是为了有限差分和Jacobian而选定的向量映射，`dfB^T dfB` 包含 dM 项，通常不等于M。测试 M 的正定性不能替代测试 fB 的 Jacobian。

更不能由 SPD 推出 score Hessian 正定、df满秩或全域可逆。明确反例 `M(u)=exp(-2u1²)I>0; f=exp(-u1²)u`，在u1=1/sqrt2、其余0时 df rank5。本轮选定的有界M虽在所有固定探针局部rank6，仍没有证明全局可逆；其实际加性u二次评分 Hessian 已出现负特征值。

## 群与等变性边界

E、Exp、群乘法及Adjoint全部使用统一正确接口；M改变评分，不改变 SE(3) 本身。因此B不是非法输入运动，但**不是群表示或已验证的等变码**。没有提供与 M^(1/2)u 相容的全局逆、全局左右作用或固定 rho；这些检查标 not_run。若将其声称为完整等变表示，应否决该声明，而不是用主值 chart 的局部rank代替同态证明。

在 common-frame 的纯SO(3)共轭下，q和uR·uT有明确旋转对称性；一般SE(3)共轭含平移引起的Ad耦合，不保证线性Ad等变或度量不变。对 `fB(Ad_g xi)` 与 `Ad_g fB(xi)` 的归一化版本已实测缺陷，未用其作为精确关系。小量BCH加法也只作局部近似。

对一对位姿共同世界左变换，E=inv(Tref)T不变，因此该相对评分仍不变；这与对任意Ad保持一个SPD不是一回事。SE(3)中非平凡平移的 Ad 是非平凡 unipotent，无法在SPD内积中成为正交算子；不能要求全SE(3)正定Ad不变内积。

B继承 principal Log 的pi切面。跨cut时的FD误差必须保存，不以单侧autograd rank6宣称全局光滑。复杂度是原Log外再 O(6) 的rank-one场，输出6，零可学习参数。作为局部评分研究可保留；本轮不优先进入下一实验，也不扩大为可学习场或运动幅度过拟合模型。
''')
    text('candidate_C_mathematics.md',r'''# C：二阶矩的对称张量群作用

## 定义

使用与A相同三点均值pk与半径rk；d=.2m。先作合法统一平移尺度映射 `H(T)=[R,t/d;0,1]`，满足H(gT)=H(g)H(T)。对每块构造维度一致的SPD齐次二阶矩：

```
p=pk/d
Sigma=(rk/d)^2 Uk diag(1,2,4) Uk^T
Qraw=[Sigma+p p^T, p; p^T,1]
Qk=Qraw/trace(Qraw)       # 只对固定seed归一化一次
Yk(T)=H(T) Qk H(T)^T
fk(T)=svec(Yk(T)-Qk)     # 每块10维，联合30维，W=I30
```

U_S=I，U_M=Exp_SO3(.3,.4,-.2)，U_L=Exp_SO3(-.2,.5,.7)，单位rad；都是事先定义常数，不按任务标签选择。svec是Sym(4)的Frobenius正交坐标，非对角乘sqrt2。`Qraw`的Schur补为严格正定Sigma，Qk严格SPD。**不得对变换后的Y再次按trace归一化**，否则这里的固定线性表示不再成立。

## 真正的表示与左右作用

在Sym(4)空间，`rho(g):Y -> H(g)YH(g)^T` 是真正10维线性群表示，rho(g1g2)=rho(g1)rho(g2)，生成元 `d rho(X)Y=H_*(X)Y+YH_*(X)^T` 满足相同Lie括号。本轮独立构造10×10 rho、生成元并核对36项。中心化输出fk采用相应仿射作用；三块直和合法。

左动作直接congruence，包含旋转、均值平移和二阶交叉项。右动作在**联合忠实刚体轨道**上解析重建T后计算Th，满足右反同态；不是每块各自的全环境空间线性右表示。矩阵形式不会因pi切面发生跳变。

均值可从 `Y[:3,3]/Y[3,3]` 恢复，乘d即世界点；三块均值正好包含A的非共线点轨道，因此联合全局忠实、局部rank6。每个各向异性矩的局部J也可rank6，但单椭球仍有主轴pi翻转的离散稳定子，**局部rank6不能证明单块全局唯一**。本轮保存该反例；若Sigma各向同性、均值0，则单块直接失去旋转rank，只剩3，本轮另测。

## 增量和限制

该结构确实包含新的二阶形状/方向敏感性，不只是原D scalar的激活函数；但所有形状都是虚拟、固定的，由已知T确定。它不增加任何外部信息，A均值已完整决定T。三块各自row space都是R6，主角度几乎0；top3主要敏感方向的差异只能说明度量偏好，不能说三块各新增六轴。

不同半径和形状会改变力臂和二阶响应，但可引入冗余常数、量级及严重方向不平衡。非紧平移使矩状态增长；trace seed归一化没有全域condition界。Euclidean I30并非该非紧作用的全群不变正定度量，严格等变不能推成loss处处不变或凸。

输出30、零可学习参数，O(K·4³) congruence；实现/权重标定/解释均比A和D复杂。只有未来真实场景带来有定义的各向异性不确定性或二阶几何，才可能抵偿成本。本轮没有这种输入，也没有训练或任务收益证明，因此不优先。
''')
    text('candidate_D_mathematics.md',r'''# D：单SPD上的全矩阵非线性几何，区别于原D积分聚合

本文D是本轮第四候选，旧积分分区称“原D”，两者不可混称。

## 映射与增量

`E=[R,t;0,1]`，theta=15deg(rad)，d=.2m：

```
fD(E)=[ vec_row(R-I)/(sqrt2 theta), t/d ] ∈ R12
W=I12
qD=||fD||²=2(1-cos(angle(R)))/theta²+||t||²/d²
loss=PH_delta(qD)
```

与历史 control 的 `PH(||Log(E)/D||²)`不同：旋转使用全局矩阵弦差，平移使用实际t；保留 `t=V(omega)v`，不单独近似两个可交换更新。这是有限运动几何及chart选择改变，不是仅更换激活函数。它线性读取已有解析16维矩阵码，没有增加已有pose信息。

映射全局光滑且忠实：从12坐标直接恢复R,t。原点满足 `dfD(Exp(Du))/du` 的Gram=I6，与历史control原点Hessian匹配。三个冗余尺度没有必要。

## 精确群作用

令未中心化坐标 x=[vec(R),t]，左更新 `R'=RgR,t'=Rg t+tg`，右更新 `E h` 给出 `R'=R Rh,t'=R th+t`。右平移项依赖完整R；实现按E@h，而非错误的Rh@R。

12维中心化特征是**仿射**作用。附加常数1得到精确13维线性表示：左同态、右反同态，二者交换。本轮独立构造13×13操作矩阵、检验群律及全部36项生成元括号（右为反括号）。不能把12维中心化特征原样称作齐次线性表示。

在右体归一化坐标下 J 满rank6，而且 `J^T J=I6`：旋转增量的R hat(omega) Frobenius长度不变，平移增量R v保长；G交叉块为0不意味着SE(3)解耦，半直积复合及Adjoint仍完整存在。加性xi坐标在2pi同样受Exp本身的微分奇异影响，应与右体rank分开。

## 为什么不直接推荐替代主基线

全局光滑、feature rank6和良好条件数都**不保证目标在每个位姿有有效下降方向**。纯旋转theta_err=pi、t=0时 `sin(theta_err)=0`，qD的全部位姿梯度为0，非零loss处出现驻点/负曲率。本轮确实计算该反例；这不是feature丢轴，而是标量cost在嵌入中的梯度抵消。

光滑函数在紧SO(3)上不能任意宣称单一全局凸盆地；避免Log切面要支付其他全局代价。D的局部body度量与原点匹配SPD相同，有限运动的弦距离差异并没有任务收益证据。它也不会自动修复旧MLP的等变误差。

复杂度 O(12)、输出12、零可学习参数，不做Log，CPU映射开销较低；但速度与谱好看不能掩盖pi驻点。保留为全局chart及单SPD几何对照；当前不替代主基线。
''')
    # One primary candidate for an explicitly unexecuted, minimal forward-only proposal.
    text('step1D1_proposal.md',r'''# Step 1D.1 最小提案：A点轨道的单SPD固定探针

**仅提案，未执行，不自动启动。** 单非线性SPD control继续作主基线。只选本轮通过群律、faithful联合轨道及六轴检查的A；把三点拼成一个9维映射配单SPD，不增加三个head、不训练网络。

## 要回答的单一问题

非共线点的有限运动位移映射，是否在**匹配局部度量**之后，仍给相机相对位姿约束提供可验证、值得后续研究的几何作用？不以更大输出维度、较大梯度、较小自身loss或某张好看的谱为成功。

## 预先固定对照与输入

主对照不变：历史control，W=I6，delta²=.8960914078850615。唯一新候选A：本轮同样三点、同样I9、同样delta；不拟合任何点位置、半径或权重。另设必要的**解释性对照** `control_matched=PH(u^T G_A u)`，G_A取本轮原点右体Gram，排除仅改变固定六维局部SPD的解释。这不是第二个候选，也不修改历史基线源文件。

所有接口使用同一保存467twists，加本轮显式0、tiny、pi-/pi/pi+、2pi边界，以及本轮已经保存的三个A错误驻点；它们是数学压力探针，不标成新ID/OOD，不生成训练大数据。CPU float64、两线程；所有结构、metric和输入在未来实验开始前SHA锁定。不读取test/OOD标签，不据其改点坐标或选结构。

先只做固定输入前向/autograd/FD：

1. 对完整fA、单点、两点逐项验证几何核、六轴谱、J^TWJ、有效秩、动作/闭合误差；等半径异轴、同轴异半径控制沿用本轮定义。
2. 比较A与主control及匹配G_A对照的有限运动梯度方向、六轴响应、非交换复合、pi切面/驻点。分别报告向量码rank、标量cost梯度；所有失败点保留。
3. 对固定相机约束 `E=Oij^-1 Ti^-1 Tj`，Oij固定独立，两个端点只求导不更新；使用本轮interface并核对右扰动Adjoint链式法则。不得用当前估计反过来生成Oij作为“独立观测”。
4. 先以原点Hessian及匹配G_A对照约束解释，再讨论有限运动差异；不得用改变相机坐标原点/虚拟点整体偏置伪装真实场景收益。

## 预算、判断与停止

预算：相同固定输入、0 optimizer steps、0 pose/model updates、0新训练checkpoint、0GPU、0Pose Encoder、0 3DGS。seed不适用（确定性数学输入）；不选checkpoint。实现验收沿用本轮1e-9群误差、rank阈值max(1e-12,1e-8 sigma_max)、FD绝对2e-6加相对2e-4；pi切面另列而不放宽容差。

若只观察到局部SPD重标定或虚拟坐标偏好，停止并维持原control；若出现新群律失败、联合六轴退化或接口方向错误，停止该候选。只有在匹配局部SPD后确认有明确可解释的有限运动机制、如实量化驻点代价，才讨论下一份任务协议；本固定探针不能证明定位误差收益。

本最小提案**不包含训练**，所以训练目标、训练数据生成、训练ID/OOD split、网络初始化、优化seed、训练预算、验证选模、训练消融均为 not_run/not_applicable；这些必须在未来独立指令下预注册后才可能执行，不从本报告获得训练许可。即使探针有利，也不直接接入3DGS或重新设计网络。
''')
    comparisons=[]
    verdicts=dict(A='通过合法联合点轨道审计；优先最小机制探针，合并单SPD；未证明任务优势',B='降级为局部SPD场/评分；不接受完整群表示或全域等变声明',C='合法对称张量作用；额外形状可检验但冗余/谱不均衡，不优先',D='合法光滑矩阵嵌入；pi标量驻点，不替代主基线')
    complement=dict(A='各rank3，pair rank5，joint rank6；非共线杠杆臂互补，等价固定body SPD',B='单6D映射；增加预设螺旋对齐权重，没有分支互补',C='各rank6，row space均R6；仅主要敏感方向及形状响应不同',D='单块无尺度冗余；全6D浸入，已有解析码的线性读取')
    for n in 'ABCD':
        v=summary[n]
        comparisons.append(dict(candidate=n,SE3_legality='local metric, not representation' if n=='B' else ('exact affine13 group action' if n=='D' else 'exact left action; right action only on faithful joint orbit'),six_axis_ranks=v['right_rank_counts'],condition_max=v['right_condition']['max'],energy_entropy_rank_min=v['right_squared_singular_entropy_rank']['min'],geometric_complementarity=complement[n],equivariance='not claimed; natural Ad defect measured' if n=='B' else 'exact analytic action, numerical checks passed',numerical_limits='principal Log pi cut' if n=='B' else ('global cost pi critical points' if n in 'AD' else 'large translation/moment conditioning; single seed ambiguities'),verdict=verdicts[n],trainable_parameters=0))
    csvwrite('candidate_comparison.csv',comparisons)
    table='|对象|输出维度|右局部rank|最大condition|能量谱熵秩范围|平滑区FD最大误差|\n|---|---:|---|---:|---|---:|\n'
    for n in NAMES:
        v=summary[n];table+=f"|{n}|{dict(baseline=6,A=9,B=6,C=30,D=12)[n]}|{v['right_rank_counts']}|{v['right_condition']['max']:.6g}|{v['right_squared_singular_entropy_rank']['min']:.6g}–{v['right_squared_singular_entropy_rank']['max']:.6g}|{v['FD_max_smooth']:.3g}|\n"
    pairsummary={}
    for n in ['A','C']:
        pp=[r for r in G['branch_pairs'] if r['candidate']==n]
        pairsummary[n]=dict(pair_union_ranks=sorted({r['union_rank'] for r in pp}),principal_angle_max=max(a for r in pp for a in r['principal_angles_deg']),top3_sensitivity_angle_max=max(a for r in pp for a in r['top3_sensitivity_angles_deg']))
    write('candidate_selection_rationale.json',dict(primary_baseline_retained=True,recommended_minimal_probe='A point-orbit mapping merged into one fixed SPD9',network_redesign_supported=False,new_task_information=False,comparisons=comparisons,branch_subspace_summary=pairsummary,
      all_claimed_group_actions_passed=E['all_claimed_exact_actions_passed'],training_authorized_or_started=False,Step1D1_executed=False))
    import csv as _csv
    with (OUT/'complexity_comparison.csv').open() as f:rr=list(_csv.DictReader(f))
    cost='|对象|CPU feature batch128 ms|CPU score batch128 ms|进程RSS高水位MiB|\n|---|---:|---:|---:|\n'
    for n in NAMES:
        a=next(r for r in rr if r['candidate']==n and r['mode']=='feature_from_T');b=next(r for r in rr if r['candidate']==n and r['mode']=='score_from_T')
        cost+=f"|{n}|{float(a['mean_batch128_ms']):.6f}|{float(b['mean_batch128_ms']):.6f}|{float(b['max_process_RSS_high_water_MiB']):.2f}|\n"
    report=f'''# MS-SE3-DeepLie Step 1D.0：数学结构重新设计与可行性审计

2026-11-27，Asia/Singapore。状态：数学设计、独立接口实现、CPU float64审计完成；不训练、不执行Pose Encoder、不用GPU、不进入Step1D.1。

**结论：A的非共线点轨道提供了可检验的方向约束互补；但其局部几何等效一个固定SPD，三分支可以合并。B只是局部度量/评分，C合法但冗余且谱不均衡，D全局光滑但loss有pi驻点。保留原单非线性SPD主基线，没有足够依据重设计网络。** 最小下一提案仅选择A，采用单SPD点映射做固定探针，与原control及匹配局部SPD对照；本轮没有执行该提案。

## 1. 源码恢复与保护

已完整读取Step1A、1B、1B.1、1C、1C.1、1C.2、1C.3报告及实际公式、编码、SPD/聚合/预测/诊断源码。artifact_inventory记录逐文件SHA；existing_geometry_audit给出所有11项恢复内容，源码优先。

根outputs/scripts/src仍链接3dof；新代码仅`6dof/scripts/ms_se3_deeplie/step1D0/`，新结果仅本目录。启动前逐条核对Step1C.3保护链和83项交付manifest，扩展保护41,831个既有文件。最终SHA256/size/mtime_ns/symlink完整性见protection_verification.json，不覆盖旧checkpoint、配置、数据、失败结果或主基线源码。没有反序列化历史checkpoint/数据，没有test/OOD结构选择，未下载内容。

## 2. 统一约定及候选定义

T_c2w，列点，xi=[omega(rad),v(m)]；实际t=V(omega)v。T1右局部更新T1 Exp(delta)，左相对运动T2 inv(T1)，右相对运动inv(T1)T2；Ad=[[R,0],[hat(t)R,R]]。相机旧接口[v,omega]只在显式边界换序。

公共无量纲单位D=diag(15deg I3,.2m I3)。所有候选用相同Exp/Log/compose/Ad，**不改生成元，不独立缩放旋转频率**。输入完全复用保存467twists，另附6个明确解析边界，总473；无随机新数据和ID/OOD命名替换。

A：f_k=(R p_k+t-p_k)/d，p_k三点非共线，拼9维配I9；合法仿射点作用，联合忠实轨道有精确右动作。

B：u=Log(T)/D，q=||u||²，a交换u的转/平三块，M=I+q/(1+q)² aa^T；特征M^(1/2)u，用稳定rank-one平方根。它是局部状态度量/评分，非群表示，不声称全域等变。

C：三套固定各向异性齐次二阶矩Q，H(T)=(R,t/d)，Y=H Q H^T，Sym(4)正交坐标每块10，联合30维；真正对称张量表示，中心化码采用仿射作用，联合右动作限于忠实轨道。

D（与旧积分D区别）：单I12上f=[(R-I)/(sqrt2 theta),t/d]。忠实矩阵嵌入，附加常数1是13维精确仿射作用；有限运动用弦差而非主值Log。

四份candidate_*_mathematics.md给出证明、物理单位、限制、失败条件；没有将普通非线性特征误称为线性群表示。

## 3. 群、括号和作用审计

基础SE3单位、逆、结合律、matrix_exp对照、Exp(Log(T))、半直积、Ad共轭/复合、左右relative、左右vec及右反同态全部通过。shared_checks最大误差为 **{max(L['shared_checks'].values()):.3g}**；六生成元36项括号最大误差 **{max(r['max_abs_error'] for r in L['brackets']):.3g}**。非交换和转平耦合有明确非零反例，非法旋转倍频/六轴缩放负对照被拒绝，置零平移虽同态却丢自由度。

A/C/D单步、复合作用、左右闭合、左右交换和joint-orbit重建全部通过同一1e-9门槛；最大的声称精确作用误差为 **{max(v for n in ['A','C','D'] for v in E['candidates'][n]['max_errors'].values()):.3g}**。C独立10维对称张量群同态误差 **{E['candidates']['C']['symmetric_tensor_homomorphism_max_error']:.3g}**；另核验C10维及D13维的全部36项生成元括号，见representation_operator_audit。

B的自然归一化Ad特征等变缺陷最大 **{E['candidates']['B']['Ad_equivariance_defect']['max']:.6g}**；没有提供可检验的全域逆及左右动作，明确not_run，不伪报精确等变。相对位姿评分在共同世界左变换下不变，与任意Ad不变内积不同。非平凡平移的unipotent Ad给出不存在SPD全Ad不变内积的证据。

A单点无闭合右作用、C单个椭球存在离散pi稳定子，均已给具体数值反例；联合非共线均值使A/C全局忠实。不能由每块rank6代替全局唯一性。

## 4. 六轴Jacobian、互补性和有效秩

同时保存加性xi坐标 `d f(Exp(xi+D du))/d du` 与相机右体坐标 `d f(T Exp(D du))/d du`，全部原始Jacobian在jacobians.pt。两者不混用。

{table}
所有数字为真实计算。原单位xi导数可由每列除D恢复；比较轴范数、主角度和条件数使用公共u，避免rad/m混合。

A每块rank3、任意pair union rank{pairsummary['A']['pair_union_ranks']}、joint6，row主角度最大 **{pairsummary['A']['principal_angle_max']:.6g}deg**，存在真实约束核互补。等半径异轴仍rank6、同轴异半径rank5、同点rank3，排除了“只要不同半径就产生互补”的说法。它的body Gram恒定，最大变化 **{S['A_constant_body_metric_max_error']:.3g}**，与一个固定六维SPD局部等价，不能从分块本身推出不可替代的新局部几何。

C每块rank6，完整输入row space均R6（主角度最大 **{pairsummary['C']['principal_angle_max']:.3g}deg**），top3主要敏感方向角可以不同，但不是新增独立六轴。联合30维的能量谱熵秩最低约{summary['C']['right_squared_singular_entropy_rank']['min']:.3f}，清楚显示“满秩而方向很不均衡”的风险。A的熵秩也只有约{summary['A']['right_squared_singular_entropy_rank']['min']:.3f}，不能包装成所有指标优于主基线。

D的右体Gram=I6，condition约1、能量熵秩6来自解析标定，不是学到的新信息。B所有有限probe在所选单侧chart微分下rank6，但无全域可逆证明。

latent covariance/data-matrix谱和Jacobian谱在effective_rank_audit中分开；同一个6DOF码的全分布数据矩阵可有更高rank。单tx轨迹中baseline/A/B/D的数据rank为1，二阶矩C为2（含t与t²）；后者仍只有一个轨迹参数，不能解释成两个独立运动自由度。full-rank row space全为R6时不能把subspace重复当作互补。effective rank>=6、condition<=1000只可能是特定工程目标，不能当普遍定理。

## 5. 数值稳定、SPD和反例

所有声称光滑的feature/score FD均通过统一绝对2e-6+相对2e-4。近零、普通、宽幅、耦合、复合及近pi共同覆盖；A/C/D在精确pi仍矩阵光滑。原Log baseline和B在pi±1e-7/精确pi的FD跨cut，最大feature差分缺陷分别 **{summary['baseline']['FD_max_all']:.6g}/{summary['B']['FD_max_all']:.6g}**，专门标chart_cut，无全局导数通过声明。Log分支上的单侧autograd rank6不能抹掉这些失败。

所有候选在附加2pi输入的**加性Exp参数化**出现rank4，而同一实际姿态的右局部Jacobian均rank6。这是输入chart的Exp微分奇异，不是新表示突然丢自由度；不要求Log恢复非主值xi。该异常保留在逐点记录中。

B实际M特征值范围 **{summary['B']['metric_eigenvalues']['min']:.6g}–{summary['B']['metric_eigenvalues']['max']:.6g}**，严格正定且理论在[1,2)；对称误差 **{summary['B']['metric_symmetry_error']:.3g}**，平方根评分恒等误差 **{summary['B']['sqrt_energy_identity_error']:.3g}**。A/C/D输出SPD就是固定I9/I30/I12。SPD场不等于凸score：B加性u评分Hessian最小特征值实际 **{S['B_score_additive_hessian_min_eigenvalue']['min']:.6g}**。另有严格SPD但feature df rank5的显式反例。

D纯pi旋转的feature rank仍6，但scalar loss梯度范数 **{F['loss_stationary_probes']['pi_pure_x']['D']['gradient_norm']:.3g}**，Hessian最小值 **{F['loss_stationary_probes']['pi_pure_x']['D']['hessian_eigenvalues'][0]:.6g}**。A在点云中心协方差主轴pi转动、配合t=(I-R)pbar的三个非恒等位姿也有约机器精度驻点，梯度范数 **{[round(r['gradient_norm'],18) for r in S['A_pi_critical_points']]}**。因此不以全局光滑/满rank证明全局优化稳定，不把某个pure-pi时A非零平移梯度误当它没有坏驻点。

所有候选都保留完整半直积、V耦合、Ad转换。A的非零Gram交叉块有杠杆臂含义；D右体Gram交叉为0也不表示群解耦。学习式encoder本轮禁止执行，旧MLP等变偏差没有被这次解析模块自动修复。

## 6. 相机约束接口

独立interface.py仅处理矩阵，定义固定观测Oij（j点映到i）与 `E=Oij^-1 Ti^-1 Tj`。两端点右扰动的12列Jacobian及FD已核验；`Jj=Jbody(E)`，`Ji=-Jbody(E) D^-1 Ad_(Ti^-1 Tj)^-1 D`，没有把观测动作、相机更新和表示动作方向混合。没有导入相机对象/图像网络/GS，没有写入位姿或优化器状态。

## 7. CPU复杂度和内存

{cost}
从现成T输入测映射/score，不包含Exp、数据读取、predictor或训练；所有候选零可学习参数。每case20热身、100重复、三个相同128样本窗口，各候选新CPU子进程。最终计时与Python内存trace分开；实际重复样本保留在runtime/*.json。

A为O(K·3²)、C为O(K·4³)，B在Log后O(6)，D为O(12)。本机D/A不做Log因而可能较快，不能推成网络部署或训练速度结论。RSS是含PyTorch和导入的进程高水位，非独立算子native峰值；Python tracemalloc不覆盖Tensor native storage；输出bytes单列，native孤立峰值标not_available。没有GPU测量。

## 8. 候选筛选与12问

1. **当前D为何不足？** 三条scalar只依赖qR/qT，梯度锁在两条模态径向方向；无独立学习几何或观测。scalar stack与位姿码rank不同。
2. **S/M/L差异在哪里？** 非常数倍的导数分区、曲率及转平权衡；两scalar可给第二模态对比方向，但无新空间轴。
3. **哪些合法作用？** A齐次点作用/联合轨道，C对称张量congruence，D矩阵仿射13维表示；原共享16维表示仍合法。
4. **哪些只是局部？** B的principal-chart SPD场、评分及未证明可逆的fB；BCH相加只是近似。单点右作用不能定义，只有联合忠实轨道可定义。
5. **哪个真正增加几何能力？** A明确增加相对旧scalar响应的方向约束核；C有二阶形状敏感性；D避免全局Log作为feature。但它们都不超过既有完整pose码的信息，A局部等价固定SPD，没有已证任务增量。
6. **六自由度完整吗？** A/C/D全局忠实，右体J的473点均rank6；B仅在采样chart单侧导数验证rank6，不承诺全域。
7. **有效秩风险？** 有，A/C有限谱不平衡、虚拟支撑/重复点退化、C大平移及近重复形状、B场的变化均可出问题；latents分布rank与J分开。
8. **等变偏差解决了吗？** 解析层提供精确可检验的新动作；普通旧MLP没有改、没有重跑，不能称其等变误差已解决。
9. **最值得下一轮？** A，合并成单SPD9的最小点约束机制probe；加入匹配G_A的单SPD6解释性对照，先排除局部重标定解释。
10. **主基线仍用单非线性SPD吗？** 是，保留旧control不动。没有本轮训练/任务比较能支持替换。
11. **足够依据重设计网络？** 没有。合法作用和额外输出维度不构成网络/泛化收益，当前不增加head/gate/层数。
12. **最小下一实验？** step1D1_proposal.md：只用固定保存输入前向/导数和两端点约束探针、零参数更新，之后才决定是否需要另立训练协议；本轮未启动。

## 9. 未运行、实现修正与交付

未运行：神经Pose Encoder/历史Predictor、任何训练/pose更新、真实相机任务精度、GPU/3DGS、B全域精确动作/全局逆、native isolated peak memory、Step1D.1。它们不得读成通过。

开发中发现两项派生实现问题：分支rank直方图用list与tuple比较导致计数0，已从未改的原始J修正；首轮timing开启了Python内存trace，最终已将内存测量移到计时外并重复同协议。初版代码、数值、原因都保存在development；没有删除失败/负例，没有改候选公式、输入、阈值或历史结果。artifact inventory后补了原Deep Lie及旧相机接口的实际源码，只扩展证据。

15项必需交付齐全；附加原始Jacobian、473点manifest、逐点FD/等变、生成元、方向向量、退化/驻点反例、相机接口、重复计时。最终独立验证、历史保护和delivery_manifest提供可核对状态。**完成后停止，不自动进入Step1D.1或训练。**
'''
    text('step1D0_report.md',report)
    text('README.md','本目录为 Step1D.0 的独立数学审计结果。入口 step1D0_report.md；源代码在 '+str(CODE)+'。原始数据与历史源码全只读。只允许CPU解析探针，不执行网络或优化更新。详细公式见四份 candidate_*_mathematics.md。\n')
    print('Required mathematical documents and comparison generated',flush=True)

if __name__=='__main__':setup();main()
