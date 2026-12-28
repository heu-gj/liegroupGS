# Step14E-1 复现指南

本实验使用 Replica `office_2`，训练种子 401，采集种子 9202。Step9 固定划分包含 14 条 TRAIN 轨迹（210 帧）和 3 条 VAL 轨迹（45 帧）。该场景的 VAL 已被多次使用，结果属于探索性 Pilot。训练、视觉匹配和 VGGT 推理均不使用 VAL。终点和中间步在冻结后离线评价，禁止依据 VAL 选模型或调参。

## 主机和只读输入

本指南适用于存有归档资产的 A100 服务器。仅克隆 Git 仓库不足以重建全部实验。脚本根据源码位置和归档清单中的绝对路径取数，详见 [paths.py](paths.py)、[审计记录](../../results/step14E1/audit.json)和已发布的 `results/step14E1/protocol.md`。

- 只读历史工作区为 `~/projects/LiePoseGS-step14d/6dof`。保留其 `outputs/step14D_vggt_deeplie_3dgs_v1` 下的原始场景、预测、匹配、点云、16 个终点及日志。新工作区还需保留 Git 跟踪的历史 `results/`，以及清单指向的 Step9 采集、Step14A 缓存和其他历史资产。
- `audit.py` 检查历史工作区 HEAD 和远端 `origin` 的 `exp/step14d-vggt-deeplie-3dgs-pilot` 分支，二者均须为 `f9d590519aa111a907edb7b4df510d5598fc40f9`。检查需要能执行 `git ls-remote origin`。当前 Step14E-1 工作区可用 detached HEAD。检查失败时保留现场，核对资产、远端和权限，避免重置历史分支或改写校验值。
- 官方 VGGT 源码位于 `~/projects/vggt-step14a`，固定提交 `a288dd0f14786c93483e45524328726ab7b1b4ce`。本地权重为 `~/.cache/vggt/model.pt` 和 `~/.cache/torch/hub/checkpoints/vgg16-397923af.pth`，LPIPS 权重也要与 Step14D 一致。原生重采集依赖获授权的 `~/datasets/replica_dataset/office_2`、Ptex 纹理和 Step9 采集配置。
- 主环境为 `~/conda-envs/py310`，已验证 Python 3.10.20、PyTorch 2.2.2+cu121、gsplat 1.4.0、LPIPS 0.1.4。图表核验使用 PyMuPDF（`fitz`）。采集单独使用 `~/conda-envs/step9-habitat39` 中的 Habitat-Sim 0.3.3 和 EGL。不要用 `python -O`，部分检查依赖 Python 断言。
- 本次两次全局前向各自的显存峰值约为 18.7 GiB 已分配、22.8 GiB 已预留，另需驱动和其他进程的余量。原运行的 `outputs/step14E1` 约 7.8 GiB。先检查磁盘和空闲显存。以下按原实验的训练用卡串行列出，物理卡号可按实际分配调整。仅用一张 A100 时将三个变量设为同一卡号。

## 1. 隔离已发布的结果

从已包含全部脚本的 `exp/step14e1-vggt-global-reconstruction` 版本的 **`6dof/`** 开始。各段按顺序在同一个 Bash 会话执行。下段用当前提交创建独立的同级工作区，原工作区保持不变。只移动新副本内已发布的 Step14E-1 表格和图，放在新副本的 `published/` 下供比较。历史结果、缓存及已发布的原件均不动。

```bash
set -euo pipefail
project=$(git rev-parse --show-toplevel)
revision=$(git rev-parse HEAD)
git cat-file -e "$revision:6dof/scripts/step14e1/verify.py"
replay=$(mktemp -d "$(dirname "$project")/LiePoseGS-step14e1-replay.XXXXXXXX")
git worktree add --detach "$replay" "$revision"
cd "$replay/6dof"
[[ "$(git rev-parse --show-toplevel)" == "$replay" ]]
[[ ! -e outputs/step14E1 && ! -L outputs/step14E1 ]]
mkdir ../published
for tree in results figures; do
    [[ -d "$tree/step14E1" && ! -L "$tree/step14E1" ]]
    mv -- "$tree/step14E1" "../published/$tree"
done
mkdir -p outputs/step14E1 results/step14E1 figures/step14E1
printf 'Replay %s in %s\n' "$revision" "$PWD"

nvidia-smi
df -h .
GPU0=0
GPU1=1
GPU2=2
export CUDA_VISIBLE_DEVICES="$GPU0"
source scripts/step14d/cuda.sh
```

后续命令始终从新副本的 `6dof/` 执行。环境脚本设置 Python、模块查找路径、线程数和 cuBLAS 工作区。不要在原实验目录试跑。训练、采集、全局推理和若干表格会拒绝覆盖，部分绘图和 JSON 写入会替换同名文件。完整重跑请再次建立新副本。保留失败目录及日志，避免把不同运行的结果混合起来。

## 2. 审计、回归测试及历史重评

```bash
python -m step14e1.audit
python -m step14e1.history_test
python -m step14e1.history_audit
CUDA_VISIBLE_DEVICES='' python -m step14e1.vggt_audit

CUDA_VISIBLE_DEVICES="$GPU1" python -m step14e1.history
python -m step14e1.history_figure
```

核对 `history_replay.json` 的逐帧差异和 `all_finite`。16 个历史终点各有 210 个 TRAIN 视角和 4 × 45 个 VAL 视角，共 6240 行。历史 TRAIN、P0、P1 与归档中可比指标的最大绝对差要求小于 `1e-4`。相似变换测试还检查投影不变性、查询相机逆变换以及 RPE 不跨轨迹配对。

## 3. 相机参考和全局推理

```bash
python -m step14e1.prepare E0 Oracle E1n
CUDA_VISIBLE_DEVICES="$GPU2" python -m step14e1.fit E0-F Oracle-F E1n-F E1n-J
CUDA_VISIBLE_DEVICES="$GPU1" python -m step14e1.score E0-F Oracle-F E1n-F E1n-J
CUDA_VISIBLE_DEVICES="$GPU1" python -m step14e1.steps --smoke

CUDA_VISIBLE_DEVICES="$GPU0" python -m step14e1.replay_vggt
CUDA_VISIBLE_DEVICES="$GPU0" python -m step14e1.global_vggt low
python -m step14e1.vggt_views
```

E0 使用真实 TRAIN 相机和 K，深度来自 B0 的预测。Oracle 另用真实 TRAIN 深度。E1n 仅统一 A0 的数值尺度。`--smoke` 复评 E0-F 的 600、1500 步并读取 3000 步终点，写入独立的 `steps_smoke_*` 文件。

`replay_vggt` 仅用于计时与缓存核对。新适配器逐轨执行 14 次 TRAIN 前向，每次 15 帧，记录耗时、显存以及相对归档的最大绝对差，结果写入 `vggt_split_replay.json`，不修改训练输入。全局推理一次传入 210 帧，检查 `vggt_low.json` 中的 `scene_forwards`、输入帧号和每层注意力范围。`vggt_views` 直接输出 VGGT 点云、轨迹、深度和置信度图。

## 4. 原生图像和低分辨率对照

E2-F 同时评价 160×120 和 640×480，因此须在它的评分前完成原生重采集。EGL 使用物理卡号，下面的环境调整仅对采集进程生效。重放归档视角所得的两个 NPZ 分开保存 TRAIN 和 VAL，各自仅含帧号、RGB 和 K。

```bash
env -u CUDA_VISIBLE_DEVICES MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  "$HOME/conda-envs/step9-habitat39/bin/python" -Bu scripts/step14e1/highres_capture.py --gpu "$GPU1"
CUDA_VISIBLE_DEVICES="$GPU1" python -m step14e1.adaptive_test --cuda

python -m step14e1.prepare E2 E3b E3c
CUDA_VISIBLE_DEVICES="$GPU1" python -m step14e1.fit E2-F E2-J E3b-F E3b-J E3c-F E3c-J
CUDA_VISIBLE_DEVICES="$GPU1" python -m step14e1.score E2-F E2-J E3b-F E3b-J E3c-F E3c-J
python -m step14e1.vggt_compare
```

E2 即 E3-a，使用逐帧预测内参。E3b 使用各分量在 TRAIN 上的中位数，E3c 使用已知传感器 K。F 固定相机，J 从第 601 步联合更新位姿，首相机保持固定。`vggt_compare` 要求 E2-F 已冻结。自适应测试的 `--cuda` 同时覆盖高分辨率文件、CPU 增密与剪枝、GPU 渲染和球谐函数梯度。

## 5. 几何优化和高分辨率消融

```bash
python -m step14e1.matches
python -m step14e1.matches_test
CUDA_VISIBLE_DEVICES="$GPU0" python -m step14e1.refine E4 E4b E4K
CUDA_VISIBLE_DEVICES="$GPU0" python -m step14e1.fit E4-F E4-J E4b-F
CUDA_VISIBLE_DEVICES="$GPU1" python -m step14e1.fit E4K-F E4K-J
CUDA_VISIBLE_DEVICES="$GPU1" python -m step14e1.score E4-F E4-J E4b-F E4K-F E4K-J

CUDA_VISIBLE_DEVICES="$GPU0" python -m step14e1.global_vggt high
python -m step14e1.prepare E5a E5b
CUDA_VISIBLE_DEVICES="$GPU2" python -m step14e1.fit E5a-F E5b-F E5c-F
CUDA_VISIBLE_DEVICES="$GPU0" python -m step14e1.fit E5d-F
CUDA_VISIBLE_DEVICES="$GPU1" python -m step14e1.score E5a-F E5b-F E5c-F E5d-F E5e-F
```

- `matches_test` 在临时目录重建匹配，检查结果一致及拟合边与预留边互斥。预留只针对 E4 的几何目标，图像均来自 TRAIN。E4 优化共享焦距，E4b 固定 E3b 的共享内参，E4K 固定已知内参。三者均重新构建高斯。
- E5a 提高源图分辨率，VGGT 预处理仍为 518×392。E5b 复制 E5a 的初始高斯并使用原生图训练。E5c 增加增密和剪枝，E5d 逐步启用 SH 至 3 阶。**仅调用一次 `fit E5d-F`**，同一进程在 3000 步保存 E5d-F、10000 步保存 E5e-F。直接调用 `fit E5e-F` 会触发断言。

## 6. 几何诊断、绘图、汇总和核验

```bash
python -m step14e1.geometry base E0-F Oracle-F E1n-F E1n-J E2-F E2-J E3b-F E3b-J E3c-F E3c-J {F,J}-{A,B}{0,1,2,3}
python -m step14e1.geometry refined E4-F E4-J E4b-F E4K-F E4K-J
python -m step14e1.geometry high E5a-F E5b-F E5c-F E5d-F E5e-F

CUDA_VISIBLE_DEVICES="$GPU1" python -m step14e1.steps
python -m step14e1.charts
python -m step14e1.panels
python -m step14e1.vggt_depth_eval
python -m step14e1.vggt_local
python -m step14e1.report
python -m step14e1.verify
```

`geometry` 读取冻结相机，按统一 160×120 网格统计双向重投影、深度和闭环误差。三个组名分别生成独立的 CSV 和误差数组。`steps` 在 P2 下评价全部新训练的 600、1500 步以及长训练的 5000 步，共 39 个中间状态，每个状态保留 45 帧。已完成评分后可用 `python -m step14e1.steps --plot-only` 重绘图 15。深度和局部轨迹检查只在冻结后运行，局部诊断依赖前一步的逐帧深度表。

| 目录 | 核对内容 |
| --- | --- |
| `outputs/step14E1/` | 原生 RGB、VGGT 预测、训练场景、高斯、检查点、真实渲染及误差数组。仅保留在服务器。 |
| `results/step14E1/` | 审计、训练记录、终点与中间步、逐帧和逐轨结果、几何诊断及汇总表。 |
| `figures/step14E1/` | PNG 与 PDF。图 01–07 由 VGGT 相关脚本生成，08 为历史重评，09 由 `report` 生成，10–14 和 20 来自 `charts`，15 来自 `steps`，16–19 来自 `panels`。 |

`report` 汇总 16 个历史终点及 20 个新终点。核对 `summary.csv` 的 156 行协议记录和 `ablation.csv` 的 42 行 P2 结果。逐帧配对差值见 `comparisons.csv`，可读表格见 `tables.md`，论文排版可引用 `paper_tables.tex` 并加载 `booktabs`。

统一网格使用原始 160×120 参考图，另列 E2-F 与 5 个 E5 终点的原生 640×480 结果。两种网格分别渲染和统计。P0 沿用历史首相机规范，P1 按初始家族首轨 RMS 校正尺度。P2 对全部 210 个冻结 TRAIN 中心拟合一次从预测到真实的 Sim(3)，逆变换 VAL 相机中心和旋转。P2_shared 在同族中复用基线变换。所有 VAL 帧均保留，包括空白和低覆盖帧。最大 Alpha 为零表示空白，平均 Alpha 低于 0.1 表示低覆盖。汇总表中帧覆盖率统计平均 Alpha 至少为 0.1 的帧占比，图 14 和 20 中像素覆盖率统计 Alpha 大于 0.5 的像素占比。

`verify` 放在所有表格和图生成之后。复现时无需复制已发布的中文诊断报告，检查结果见 `verification.json`，服务器文件清单见 `SERVER_SHA256SUMS`。只有具备诊断文档时才生成发布用 `SHA256SUMS`。备份中的指标可用于比对。运行时长、显存、路径和图文件元数据可能随主机负载和目录变化。
