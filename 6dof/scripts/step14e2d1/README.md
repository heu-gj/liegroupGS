# Step14E-2D-1 · 仅位姿输入的直接修正

[锁定协议](../../results/step14E2D1/protocol.md) · [结论](../../results/step14E2D1/diagnosis.md) · [训练曲线](../../results/step14E2D1/trend.csv) · [封存清单](../../results/step14E2D1/frozen.json) · [独立评价](../../results/step14E2D1/pose_summary.csv) · [图集](../../figures/step14E2D1)

## 推理接口

模型只接收同一批次的原始 VGGT 相机，按完整轨迹分组。OpenCV C2W，形状为轨迹数 × 15 × 4 × 4。先从整个批次计算输入相机中心的 RMS 离散度 a，所有方法使用相同的 a。因此应当将一次全局 VGGT 推理的所有轨迹放在同一次调用中。按相机中心进行数值归一化不恢复绝对尺度。输出中的平移和原始相机处于同一视觉单位。

在 6dof 目录中激活环境。以下示例只读取 A 的预测相机和冻结权重，不需要 GT。

```bash
source scripts/step14d/cuda.sh
python - <<'PY'
import json, numpy as np, torch
from pathlib import Path
from step14e2d1.model import load
r = Path("results/step14E2D1")
ck = json.loads((r/"frozen.json").read_text())["models"]["R4"][-1]
net = load(ck["path"], ck["sha256"])
p = json.loads((r/"sources.json").read_text())["sources"]["A"]["poses"]["path"]
with np.load(p) as z, torch.no_grad():
    c = torch.tensor(z["c2w"], device="cuda").reshape(-1,15,4,4)
    refined, normalized_twist = net(c)
    print(refined.shape, normalized_twist.shape)
PY
```

## 模型

记 T 为相机到世界的变换，X 为相对各轨首帧的姿态，平移除以 a。监督 Y 来自自身首帧相对 GT，平移除以该域一步固定全局相似变换的比例 s 与 a 的乘积。实际部署不访问 s。真实残差 Log(inv(X)Y)。输出 T Exp([aρ, φ]) 等价于把 X Exp([ρ, φ]) 的位置乘回 a 并恢复全局锚点。锚点的初始位置与朝向误差无法通过相对修正恢复。

正式 D1 的位置中心为 c，尺度常数为 b，正交变换为 S。按照 Q = Trans(c) X 对接旧编码器，归一化的 12 维向量为位置除以 b 和旋转矩阵展平。冻结 12→64→64→16 的 SiLU 编码器与 D1 基底。D1 原始定义 M(g)=S [I₄ ⊗ (A g A⁻¹)] Sᵀ，A 把位置变成 (p−c)/b。对 g=Qj inv(Qi)，共轭恰好抵消 c，只需将 Xj inv(Xi) 的平移除以 b。model.py 的 transport 实现此式，check.py 与正式 D1 的 encode、action 逐元素核验。

两种头都得到当前位姿 12 维、编码 16 维、12 条有向边各 23 维。每边包含 Log(inv(Xi)Xj) 的 6 个分量、16 维隐空间差、1 个有效位。边的平移分量也除以 b。超出当前轨迹的边补零。MLP 用 zi−zj，DeepLie 用 M(g)zi−zj。采用 304→64→64→6 预测头，无门控，24,070 可训练参数、6,032 冻结编码权重，固定正交基以缓冲区保存。末层全零，输出分别用 0.1 和 5° 定标，平移和旋转的向量模分别用 tanh 平滑限幅。归一化轨迹、运动边和冻结编码可缓存，缓存全程不含 GT 特征。

## 独立复现顺序

必须在新工作树中运行以保护封存文件。需要与原服务器相同的历史同级目录、E1 缓存、Step9 环境及 Replica 资源。Git 不包含上述大文件。GPU 编号按机器空闲情况指定。原始操作使用了与 E1 哈希一致的本地场景副本加速读取。默认路径同样核验原件。不同硬件、模拟器或环境的像素差异应报告。

```bash
set -euo pipefail
cd /data1/users/zhangqun/projects/LiePoseGS-step14e2d1
git worktree add --detach ../LiePoseGS-step14e2d1-replay HEAD
cd ../LiePoseGS-step14e2d1-replay/6dof
mkdir -p outputs/published
mv results/step14E2D1 outputs/published/results
mv figures/step14E2D1 outputs/published/figures
mkdir results/step14E2D1
cp outputs/published/results/protocol.md results/step14E2D1/
source scripts/step14d/cuda.sh
export CUDA_VISIBLE_DEVICES=2
python -m step14e2d1.audit
env -u CUDA_VISIBLE_DEVICES MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$HOME/conda-envs/step9-habitat39/bin/python" -Bu scripts/step14e2d1/routes.py --gpu 2
python -m step14e2d1.cameras B Dev C
python -m step14e2d1.dataset
python -m step14e2d1.check
python -m step14e2d1.train smoke
```

先核对 numerical.json、smoke.json 和 smoke_trend.csv。程序会对初始恒等、真实残差回代、有限梯度和半径膨胀等检查生效。人工核对完成后再继续以下固定流程。

```bash
python -m step14e2d1.train pilot
python -m step14e2d1.freeze freeze
python -m step14e2d1.freeze predict
python -m step14e2d1.freeze score
python -m step14e2d1.plots
python -m step14e2d1.verify
```

freeze 首先锁定全部 28 个正式检查点和评分依赖。predict 只读取位姿输入，写入 116 个相机数组。score 校验封存记录后首次对 C 读取真值评分。C 的唯一映射写入 pose_alignment.json，重复核验不能改动基准。曲线文件 curves.csv 保存每次更新前的训练批损失，trend.csv 为各检查点更新完成后在整个训练集和 Dev 上的评价。C 曲线只在全部冻结后生成。训练计时包含检查点记录与重放。复核已发布结果可在原树单独运行 verify 命令，无需重新执行任何训练。
