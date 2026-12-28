# Step14A-S · 冻结 VGGT 的尺度预测与 DeepLie 位姿修正

历史起点为 [Step14A 的 A100 结果](https://github.com/heu-gj/liegroupGS/commit/7d05c15ec653344feb3302d4fdb0b6a8677e1f91)。Step14A 的程序、正式权重和统计只读。本轮先在 `office_2 / seed401` 运行。报告仅限 Replica VAL，未设置独立 TEST。VGGT 训练数据包含 Replica，具体重叠未知。

**已有实测统计复算**  [单特征半径消融](../../results/step14AS_vggt_scale_deeplie_v1/radius_ablation/diagnosis.md) 的 TRAIN 折外平移 RMSE 为 327.68 mm，VAL 为 220.03 mm。此阶段只估计尺度。主实验另用八个特征并独立决定修正模式。半径结果不参与放行或选择。

## A100 执行入口

沿用 Step14A 的 Python 环境和 GPU 分配。使用独立工作目录，保留原目录中的缓存。服务器上的 Git 凭据需可推送到指定仓库。首次运行如下。

```bash
cd /data1/users/zhangqun/projects
git clone --single-branch --branch exp/step14as-vggt-scale-deeplie \
  https://github.com/heu-gj/liegroupGS.git LiePoseGS-step14as
cd LiePoseGS-step14as
bash 6dof/scripts/step14as/run.sh --sync
```

已有目录时先核查分支和工作树，干净状态可执行 `git pull --ff-only`。默认使用调度器暴露的 `cuda:0`，可传 `--device cuda:1` 或设置 `PYTHON` 指向 Step14A 解释器。无需下载 VGGT 或重跑 RGB 推理。计算使用 NumPy、PyTorch 和 matplotlib。

| 参数 | 默认资产 |
| --- | --- |
| `--cache` | `../LiePoseGS-step14a/6dof/outputs/step14A_vggt_deeplie_pose_refinement_v1/vggt`，其下为 office_2/train 或 val、轨迹名、predictions.npz 和 manifest.json |
| `--capture` | Step9 冻结清单的 office_2 根目录，需要同一份 transforms.json |
| `--d1` | `../LiePoseGS-step12a/6dof/outputs/step12A_deeplie_long_horizon_refinement_v1/formal/office_2/seed401/D1_step8000.pt` |

若原 Step14A 使用自定义缓存路径，以 `--cache` 指向包含 office_2 的那一级。若只需要八特征尺度验证，可运行 `bash 6dof/scripts/step14as/run.sh --stage scale --sync`，不加载 D1。默认 `--stage pilot` 从同一套尺度验证开始，包含完整 Smoke 与 Pilot。两者写入独立子目录，重复运行不会覆盖已有结果。

## 预先固定的比较方法

| 方法 | 输入与作用 |
| --- | --- |
| B0 | VGGT 原始平移单位。以一单位当作一米的值只作诊断。 |
| B0-S | TRAIN 投影倍率中位数，不进行位姿修正。 |
| B0-R | 单独的半径消融。服务器逐帧复核此前由真实统计量复算的数值，禁止用 VAL 选择输入。 |
| B0-L | 冻结 VGGT 的八维统计量预测逐轨迹正倍率，无修正头。 |
| B1 | D1 编码器初始正交基折入末层，普通 MLP 运动预测。 |
| B2 | 显式群作用，运动与隐空间损失只监督 k=1。 |
| B3 | 相同结构，均衡监督 k=1、2、3、5、8、10。 |

1. **固定输入。** 校验 Step14A 两个推理清单及逐轨迹缓存与文件哈希，校验 15 帧顺序和 C2W 转换。Step9 只取同一划分的位姿标签。预测特征包括 log(fx/W)、log(fy/H) 的帧中位数、预测深度的三个四分位数和相邻中心距离的三个四分位数。后六个值取自然对数，零值下限为 1e-8。禁止使用真实内参、深度、起点位置或轨迹编号。
2. **严格折外学习。** 分别固定首帧。目标为 TRAIN 平移向量的最小二乘投影倍率的自然对数。外层 14 折留出完整轨迹，内层每次再留一条，折内重算标准化和截距。岭回归惩罚为 0.1、1、10 或 100，按内折汇总位置 RMSE 选取。B0-S 同样严格折外。仅截距几何均值另报于 train_scale_gate.json。VAL 使用全 TRAIN 重新标定并冻结的模型。
3. **在读取 VAL 特征之前决定分支。** 只有 B0-L 同时降低相对 B0-S 的 TRAIN 折外汇总 RMSE 和轨迹中位 RMSE 时，才让三组模型共用 B0-L 输入，训练估计尺度下的六自由度右局部修正。该门槛代表相对改善，无法保证米制可观测性。若未通过，全部模型使用原始 B0，保持相机中心不动，在尺度归一化的位置上下文中预测右局部 SO(3) 增量，单列无量纲形状误差。B0-R 的表现不会改变分支。
4. **修正训练。** 严格重载 D1，核验模型、归一化、RMS、优化器与群结构。三组共享训练样本顺序、预算与配对的修正头初始化。每组 100 步 Smoke 全通过后从相同初始状态重新运行 1,000 步 Pilot。沿用 Step14A 的 TRAIN 梯度标定、稳定性和防坍缩检查。旋转路径另测固定平移与尺度不变性。
5. **冻结并评分。** 所有预测先落盘，再读取 VAL 标签。以原始逐帧误差核对 B0、B0-S 和 B0-R 历史统计复算结果。输出分轨迹 RMSE、六跨度 RPE、稳定性、配对差值、等变检查和 300 DPI PNG/PDF。六自由度只把相对 B0-L 的变化归入修正阶段，旋转模式以 B0 为对照。B1 共享 D1 初值，结论限于修正阶段。停止于 Pilot，禁止自动扩展九组或启动 3DGS。

## 同步和复核

`--sync` 只允许在本分支向 heu-gj/liegroupGS 推送。脚本检查远端 HEAD，按当次产物清单提交报告和图表，再核对远端 SHA。训练缓存、预测序列和权重留在本机的 `6dof/outputs/step14AS_vggt_scale_deeplie_v1/runs/`。正式结果位于 `6dof/results/step14AS_vggt_scale_deeplie_v1/pilot/`，图在对应 figures 目录。若程序异常，查看它打印的私有运行目录。未结束的运行不发布结果，不强推。

在独立的复现目录可重算半径消融并执行 CPU 测试。合成测试不会写入真实实验报告。

```bash
export PYTHONPATH="$PWD/6dof:$PWD/6dof/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m step14as.archived
python -m step14as.figure
python -m unittest discover -s 6dof/scripts/step14as -t 6dof/scripts -v
STEP14AS_FULL_CHECK=1 python -m unittest -v step14as.test_correction
```
