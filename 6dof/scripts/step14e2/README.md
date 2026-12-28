# Step14E-2A / 2B 复现指南

[中文诊断](../../results/step14E2/diagnosis.md) · [预登记协议](../../results/step14E2/protocol.md) · [全部终点](../../results/step14E2/tables.md) · [配对](../../results/step14E2/paired.md) · [论文图](../../figures/step14E2)

对应 E1 的 `b032b87b5680bd8d3b06d10f58508a0f7ced3391`。office_2，种子 401。根目录有另一个 src，务必在 6dof 中设置环境和执行模块。环境版本见 [environment.json](../../results/step14E2/environment.json)。需要服务器原有的 py310、gsplat CUDA 扩展、VGG/LPIPS 权重和 Step9 数据。保持 LiePoseGS-step14d、LiePoseGS-step14e1 等历史目录在原处。脚本读取输入与绝对路径清单并验证 SHA256，GitHub 不含数据、缓存和模型二进制。

## 已有实验的只读核验

以下命令用于服务器上保存了所有大文件的原实验目录。检查项包括 10 份预测、104 个已采纳检查点、逐帧重算、公共对齐、表格和成对图件。训练模块在总封存后拒绝继续训练。

```bash
cd /data1/users/zhangqun/projects/LiePoseGS-step14e2/6dof
source scripts/step14d/cuda.sh
python -m step14e2.verify
```

## 在全新 worktree 中独立复现

从本分支最终提交创建新的同级工作树。以下准备操作只在新建成功的复现副本中进行。将随版本发布的结果移动到副本的 outputs 目录，保留预登记文件，避免污染历史工作树。正式复现需要有权使用这些训练数据、模型及 A100 GPU。

```bash
set -euo pipefail
cd /data1/users/zhangqun/projects/LiePoseGS-step14e2
git worktree add --detach ../LiePoseGS-step14e2-reproduction HEAD
cd ../LiePoseGS-step14e2-reproduction/6dof
mkdir -p outputs/published
mv results/step14E2 outputs/published/results
mv figures/step14E2 outputs/published/figures
mkdir results/step14E2
cp outputs/published/results/protocol.md results/step14E2/
source scripts/step14d/cuda.sh
export CUDA_VISIBLE_DEVICES=1
python -m step14e2.audit
python -m step14e2.transfer
python -m step14e2.pose
python -m step14e2.pose_plots
python -m step14e2.fit replay-F
python -m step14e2.collect replay
python -m step14e2.initialize
python -m step14e2.init_plots
python -m step14e2.fit smoke boundary
python -m step14e2.collect preflight
DEVICE_A=1 DEVICE_B=0 bash scripts/step14e2/batch.sh F
DEVICE_A=1 DEVICE_B=0 bash scripts/step14e2/batch.sh J
CUDA_VISIBLE_DEVICES=0 python -m step14e2.score S1-F S3-F S5-F S1-J S3-J S5-J replay-F &
worker=$!
CUDA_VISIBLE_DEVICES=1 python -m step14e2.score S0-F S2-F S4-F S0-J S2-J S4-J
wait "$worker"
python -m step14e2.summarize
python -m step14e2.initial_loss
python -m step14e2.region
python -m step14e2.paired
python -m step14e2.plots
python -m step14e2.tables
python -m step14e2.verify
```

原始执行中 replay-F 在评分首批分到 GPU 1，评分会话中断后余下的 replay-F 分到 GPU 0。两个设备均为 A100 80GB。score 逐检查点原子落盘，重启时检查脚本、输入和已封存模型哈希。若任务被中断，先确认进程已退出再重新调用相同的评分命令。已完成的评分不会重复累计。训练从全新 Adam 状态开始，禁止将未完成训练与重跑记录拼接。原始 S5-J 的中断及重启见 [restart.json](../../results/step14E2/restart.json)。人工撰写的研究报告、Git 记录和中断元数据仅描述本次运行。

## 评价边界与文件

- audit 和 transfer 复核历史推理一致性、训练使用过的模型和输入单位。预测接口只使用视觉位姿及帧身份。首帧固定，统一使用 C1 建图。pose 在十组预测封存后读取 TRAIN 参考。已知异常分组只作事后诊断。
- initialize 复用精确的 E5a 像素索引和颜色。visual 在 E5a 上新求解 S5。独立的关联按图像对留出。fit 和 collect 读取训练数据、模型及配置，不读取 VAL 参考。E5a-F 历史 TRAIN 复现检查在主训练前完成，VAL 对照延至检查点全部锁定后。
- score 使用 Step14E-1 的单视角渲染与 LPIPS-VGG。全 45 张 VAL 逐图计算再求均值。PSNR 为每幅图的 RGB 均方误差取负十倍常用对数，分母下限 1e-8。两种分辨率为独立渲染和独立参考，禁止用放大图代替。TRAIN PSNR 批量渲染，initial_loss 在主分辨率对 12 个终点逐张核对。S0 和 S4 的第零步 P2_shared VAL 应完全一致。这个事后检查没有参与选择终点。
- summary / per_view / per_trajectory 是 12 组主终点。convergence 包含所有主检查点。other_views 和 other_trajectories 包含非终点以及完整复现组，replay 单列独立基线。train_views 含全部检查点的 TRAIN PSNR。final_pose_frames 与 final_pose_trajectories 保留终点位姿明细。train_support 和 train_exceptions 拆解空白图和零梯度原因。数值差异按候选减参考计算，LPIPS 下降为优。
- region 仅以冻结后的 TRAIN 参考深度和相机、已知 VAL 相机建可见性代理掩码。没有读取 VAL 深度，也不借掩码训练、标定或挑选。plots 只使用统一色域的真实渲染及已登记的帧选择规则。图 24 和 25 展示每轨迹最大和最小差值，保留负的最大值。
- 生成文件位于 6dof/results/step14E2、6dof/figures/step14E2 和服务器 6dof/outputs/step14E2。tables.tex 使用标准 LaTeX 双栏浮动表格。训练和推理时间受共享设备负载影响。计时、浮点约简顺序、序列化及文件路径可能使独立重跑的 SHA 或小数末位发生变化。
