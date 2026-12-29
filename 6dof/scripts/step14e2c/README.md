# Step14E-2C · 冻结表示与自适应残差

[结果解读](../../results/step14E2C/diagnosis.md) · [实验预登记](../../results/step14E2C/protocol.md) · [配置清单](../../results/step14E2C/plan.json) · [配对报告](../../results/step14E2C/paired.md) · [图件](../../figures/step14E2C)

父版本为 `143e91f903c9fefb9955256e212bdf64101edf02`。所有计算均为 office_2、种子 401。仅研究第一阶段，未训练高斯模型。运行时进入 6dof，防止仓库根目录的同名 src 发生冲突。历史模型、VGGT 原始缓存和原始数据保存在服务器，Git 只发布校验值、日志和研究产物。环境见 [history.json](../../results/step14E2C/history.json)，设备为 A100 80GB，脚本沿用 Step14D 的 py310。

[三折验收](../../results/step14E2C/pilot_acceptance.md) · [全结果表](../../results/step14E2C/tables.md) · [权重 SHA256](../../results/step14E2C/model_sha256.csv)

主结果是共享 D1 表示的修正头折外验证。D1 在历史预训练和归一化时使用了全部 TRAIN，A2/F1 也使用其尺度常数。N2/N3 采用固定随机表示与单位尺度。所有主配置的 VGGT 联合预测共享 TRAIN RGB。A1、S5 为历史参考，不参与独立验证主张。fold_train 对齐仅用本折训练轨迹。P2_shared 使用全体 TRAIN 的原始相机与 GT 拟合的共享参考变换，仅用于事后历史比较。FULL 是训练内评价。

## 使用冻结模型

在原服务器目录中执行。下面只读缓存中的两个部署输入，不加载监督数组。模型、超参数和初始 D1 基底均在导出的权重内。应用到新的输入时需要遵守相同的单位和帧序。未使用视觉门控的模型可省略 visual 参数。

```bash
cd /data1/users/zhangqun/projects/LiePoseGS-step14e2c/6dof
source scripts/step14d/cuda.sh
CUDA_VISIBLE_DEVICES=0 python - <<'PY'
import json
import numpy as np
from step14e2c.inference import load, refine
with open("results/step14E2C/exports.json") as f:
    item = json.load(f)["models"]["F3"]
model = load(item["path"], item["sha256"])
with np.load("outputs/step14E2C/data.npz") as z:
    x = z["pose"][0].reshape(14,15,4,4)
    features = z["visual"][0].reshape(14,15,8)
pose, twist, gate = refine(model, x, features)
print(pose.shape, twist.shape, gate.shape)
PY
```

FULL 每个配置单独一个文件。pilot、oof、mix 将同配置各折的独立参数沿首维打包。加载非 FULL 文件时向 load 传入具体 fold 索引。文件路径和 SHA256 见 weights_*.json。推理不需要拟合任何 GT 相似变换。输出仍在输入的视觉坐标系。首帧强制不动，门控列为乘上首帧固定掩码之前的值。

## 只读核验

在 6dof 目录执行 `python -m step14e2c.verify` 复核所有历史文件、权重、逐帧指标和图表。它检查服务器私有资产及已发布产物，与无 GT 的部署接口相互独立。

## 独立重跑

保留原项目、历史同级目录及所有外部数据。以下命令只在新建工作树中移动随 Git 发布的本轮结果。不要在原实验目录内重建封存文件。为复现训练过程，数学等价配置只运行一次。已完成的模型通过哈希检查后可以跳过。

```bash
set -euo pipefail
cd /data1/users/zhangqun/projects/LiePoseGS-step14e2c
git worktree add --detach ../LiePoseGS-step14e2c-replay HEAD
cd ../LiePoseGS-step14e2c-replay/6dof
mkdir -p outputs/published
mv results/step14E2C outputs/published/results
mv figures/step14E2C outputs/published/figures
mkdir results/step14E2C
cp outputs/published/results/protocol.md results/step14E2C/
source scripts/step14d/cuda.sh
export CUDA_VISIBLE_DEVICES=1 GPUS="0 1"
python -m step14e2c.audit
python -m step14e2c.plan
python -m step14e2c.data
python -m step14e2c.check
bash scripts/step14e2c/run.sh smoke
python -m step14e2c.collect smoke
bash scripts/step14e2c/run.sh pilot PILOT_D
python -m step14e2c.collect pilotD
python -m step14e2c.pilot_review
```

此处是追加的阶段验收点。检查 pilot_core.csv 的训练与留出差距、半径、其余 202 帧与异常末 8 帧。按 [验收记录](../../results/step14E2C/pilot_acceptance.md) 的十项规则判断，提交并核验新实验的记录后才派发大规模折任务。当前已完成实验的验收是在 H 后追加的，没有再次训练。

```bash
bash scripts/step14e2c/run.sh pilot PILOT_E
python -m step14e2c.collect pilotE
python -m step14e2c.isolation
bash scripts/step14e2c/run.sh oof
python -m step14e2c.collect oof
python -m step14e2c.predict outer
bash scripts/step14e2c/run.sh mix
python -m step14e2c.collect mix
python -m step14e2c.predict mix
bash scripts/step14e2c/run.sh full
python -m step14e2c.collect full
python -m step14e2c.predict full
python -m step14e2c.structure
python -m step14e2c.stability
python -m step14e2c.metrics
python -m step14e2c.diagnose
python -m step14e2c.pairs
python -m step14e2c.plots
python -m step14e2c.summary_tables
python -m step14e2c.verify --publish
```

表格预览可在 results/step14E2C 目录下用带 IEEEtran 的 pdflatex 两次编译 tables_ieee.tex。独立副本的该模板可从 outputs/published/results 复制。复核命令带 --publish 时会生成新副本的 model_sha256.csv 和 verification.json，计算耗时和物理路径随机器变化。

## 输入和监督

三个域依次为 E5a 高分辨率联合预测、E2 低分辨率联合预测、历史 15 帧独立预测。前两个域使用既有缩放的相机和深度，第三个域按每个独立预测体积的正深度中位数归一化，放回高分辨率预测的轨迹起点。相机矩阵均为 OpenCV C2W。三个域按照完全相同的轨迹编号分折，混合组每步等权使用该折所有域的全部训练轨迹。混合组更新次数相同，每次输入的样本更多。

令 X = inv(T0) T。监督 Y 采用首帧相对真实位姿，经一套训练折全局 Sim(3) 逆变换后以预测首帧为锚。绝对旋转和平移原点在相对化时抵消，全局尺度决定监督平移单位。网络估计 [rho, phi] 在 X 右侧指数更新，部署时直接 T Exp(delta)。X3 按各路径自身 RMS 半径分别无量纲化标签及修正结果，训练时不需要 GT 到视觉单位的尺度拟合。训练流程从不把目标、权重、相机 ID 或分组编码喂给网络。

## 表示、门控与控制变量

D1 历史表示将 12 维归一化位置和旋转矩阵输入 64、64、16 的 SiLU 编码器。冻结正交基 S，保留原有列向量左作用 M(g) = S [I4 ⊗ (A g A⁻¹)] Sᵀ。把局部相机改写为 Q = Trans(c) X 消去 D1 中心偏置。相对左运动为 Qj inv(Qi)，对应的局部平移再除以 D1 尺度。相对运动误差使用另一侧的 inv(Xi) Xj，二者具有不同用途。实现与旧模型的 action 做了逐元素对照。固定正交基保存在 buffer 内，未用的 decoder 不导出。

位姿 12 维、编码 16 维，前后各 6 个跨度，每个方向含 6 维体坐标运动、16 维隐空间差及 1 位有效标志。越界位置补零。DeepLie 使用 M(g)zi−zj，普通 MLP 使用 zi−zj，匹配输入信息、可训练参数和头部初值。移除群作用即 F4=F2。Geometry 只保留物理量和有效位共 96 维。标准潜变量主头为 304→64→64→6。Geometry 隐层宽度 112，有视觉门控时 131。D3/D4 两个独立头分别为 304→35→35→3。所有末层权重和偏置均为零，单独门控以非零 sigmoid 初始化。X4 仅额外微调编码器。N2/N3 以固定随机编码器、零中心和单位尺度代替 D1，不含它的历史监督。

门控输入追加 4 个运动量，包括平移步长、转角、速度差模和方向余弦。视觉组再追加轨迹内两个相对焦距、两个绝对焦距、深度中位数、两个平均置信度的对数特征和可用性位。历史局部缓存缺失置信度，后 3 维置零。门控为 32 隐单元 SiLU 加 sigmoid。G1 共享，G2/G3 分别控制平移和旋转。无直接门控监督。原始分量单位为 0.1 视觉单位与 5°，按两个三维向量的模分别应用 tanh 限制。默认上限 0.8 和 60°，X1 取消上限，X2 为折内预测相邻运动模的 P95 乘 6，下限 0.01。最后乘门控和首帧掩码。

## 损失和计时

对每条轨迹单独求平均，每折独立反传。pose 是相对首帧的中心误差与旋转对数误差。motion 使用 Log(inv(ΔY) ΔX')，每个跨度只配对同一轨迹内部相机。稳健代价为 2(√(1+‖e‖²)−1)。先将位置和角度分块标准化，再各自计算代价。H4/H5 在各跨度用训练标签运动的分块 RMS 与 0.1 / 5° 取大值作分母。H1 至 H3 固定使用 0.1 / 5°。Identity 以 1/(1+‖e0‖²) 对两块标准化修正平方量分别加权，U1 改为常数 1。corr 是直接修正惩罚，scale 为轨迹半径比的对数除以 0.1 后平方，shape 保护单位半径路径及相邻方向，并按初始平移可靠度加权。系数依次为 1、0.35、0.60、0.025、0.30、0.15，按 registry.csv 分项启用。

CUDA Graph 捕获前 4 个 Adam 更新以普通执行进行，随后逐步重放，并验证 Adam 实际步数。没有折间共享可训练参数、梯度裁剪或 BatchNorm。三折 Pilot 长度不足的批使用本折训练轨迹补齐并将其权重置零。每步训练曲线保存在服务器 curve.npy。Git 记录完整 Smoke 与 FULL 曲线，分折组记录第一步及每 20 步，训练耗时是同配置所有并行折的用时，含图捕获，排除写盘和额外梯度检查。预测耗时按冻结接口计，额外视觉量只计 CPU 特征计算。模型以整条轨迹为输入，单帧耗时按 210 帧调用摊销，无法对孤立帧直接推理。
