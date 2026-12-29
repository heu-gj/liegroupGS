# Step14E-2D-2 · 用修正后的点云初始化 3DGS

要回答的问题是，固定新版 R4 的相机后，改用修正后的点云会不会提高新视角画质？先比较 G2 和 G1，再看 G3 和 G2，最后与原始 VGGT 比较。

本分支基于 Step14E-2D-1 的 `3495d7ffd2c538b3f5c7d2d055542952e2c35c9f`。目前仓库中有[历史逐帧复核](../../results/step14E2D2/history.csv)和[合成流程检查](../../results/step14E2D2/synthetic.json)。真实 R4 重建需在有归档的 A100 上运行。验收标志为 `results/step14E2D2/gpu/complete.json` 及其核验过的表格。

## 原服务器运行

在已分配一张 A100 的 shell 中，沿用原来配置的 CUDA_VISIBLE_DEVICES。首次使用独立工作区，保持历史工作区原样。

```bash
set -euo pipefail
cd /data1/users/zhangqun/projects/LiePoseGS-step14e2d1
branch=exp/step14e2d2-corrected-cloud-init
git fetch origin "$branch"
git worktree add -b "$branch" ../LiePoseGS-step14e2d2 FETCH_HEAD
cd ../LiePoseGS-step14e2d2/6dof
bash scripts/step14e2d2/run.sh --publish
```

`--publish` 在全流程验收后向上述独立分支提交本轮轻量 CSV 和 JSON，核验远端 HEAD。去掉该选项只做本地实验。若从其他位置部署，可用 E5A_DIR 指向 E5a 目录、D1_PREDICTIONS 指向封存预测文件。必须与原 SHA256 一致。

依赖 Step14E-1 的 py310、PyTorch、gsplat、VGG16 和 LPIPS 环境。归档文件包括 E5a.npz、E5a_init.pt、Step14E2D1/predictions.npz 和原 Step9 固定划分的相机元数据与 RGB。预测文件仅按键读取 A_R0_0 和 A_R4_1000。训练结束前不打开 VAL 图像或参考相机。保留仓库中历史协议和清单。

- 初始化前运行 CPU 测试并核对资产、相机锚点、坐标单位、采样顺序和基准高斯。全部组先跑 210 个 TRAIN 视角的初始渲染和 10 步临时优化。数值或接口失败时停止，不使用临时优化的权重。
- 正式训练复用 Step14E-1 的 fit.train，固定相机，五组各 3000 步。所有组封存后才导入评价程序。训练与评分使用独立进程。
- 完成预检后若中断，可在同一新工作区再次执行最后一行。完整训练终点先核验再复用，未完成组从原始初始化开始。评分中断时整批重新评分。中断文件保留在 outputs/step14E2D2/interrupted。若预检本身在写入后中断，先将两个新目录 outputs/step14E2D2 和 results/step14E2D2/gpu 移到独立归档位置再重跑。散列不符时排查输入和代码，不改校验值。
- 如果结果已提交但推送因网络中断，确认只含预期文件后，在该独立分支执行 `git push origin HEAD:refs/heads/exp/step14e2d2-corrected-cloud-init` 并核验远端 SHA。不强推。

## 对照设计

| 编号 | 固定相机 | 初始高斯中心 |
|---|---|---|
| G0 | VGGT | 原始 E5a 点云 |
| G1 | R4 | 原始 E5a 点云 |
| G2 | R4 | 用 R4 位姿、预测内参和原始预测深度重新反投影 |
| G3 | R4 | 用 R4 位姿做邻帧深度融合后重新反投影 |
| G4 | VGGT | 用 VGGT 位姿做相同的邻帧深度融合后重新反投影 |

R4 在 Dataset-A 和 B 上有监督地训练过。本次使用 A 的 210 帧建图，原有 45 帧验证图像只用于离线评价。它检验训练轨迹上建图后留出视角的画质。无法据此判断独立轨迹泛化或显式群作用相对于 MLP 的贡献。此前独立 C 集的位姿误差也不会因点云更新改变。

五组共用原生 640×480 全局 VGGT 缓存对应的 E5a 网格、预测内参、160×120 RGB、24000 个来源像素、初始颜色、半径、四元数、不透明度与 seed 401 训练顺序。全场景用同一个原始首相机逆变换，将 R4 相机中心按 E5a 的视觉单位换算一次。已经换算的深度保持原单位。原始相机必须复现 E5a，原始点云必须复现高斯中心。没有重新训练 VGGT、DeepLie，没有新增米制尺度网络，也没有对 GT 进行训练时配准。

G2 等价于按各点的来源相机，把相机局部坐标放回修正后的世界坐标。本试验处理 E5a 由预测深度得到的稀疏初始化点，保留所有来源像素。G3 和 G4 各自额外进行一次融合。把点投影到同轨前后各 3 帧，双线性采样对应深度，过滤越界、深度跳变超过 8%、前后深度差超过 8% 或回投偏差超过 2 像素的观测。至少有两个邻帧支持时，取邻帧回到来源相机的深度和原深度的中位数，否则保持原值。沿原像素射线更新位置。这些参数是本轮探索设定。偏移 4 至 6 帧的共同可见点仅用于深度差诊断，和融合输入共享 VGGT 预测，不能视为独立真值。

## 如何看结果

优先查看 `results/step14E2D2/gpu/summary.csv` 和 `paired.csv`，预先选定 P2_shared（由 G0 的 TRAIN 相机中心和 TRAIN GT 拟合一次 Sim(3)，所有组共享）。P2 用每组各自的 TRAIN 相机另拟合，仅作敏感性分析。两者都是离线对齐评分。全部 45 帧计入均值并分别报告三条轨迹、空白视角和胜帧数，失败不删。只报第 3000 步，不按验证结果选模型。

- G2 减 G1 衡量点云是否应跟着相机移动。G3 减 G2 衡量多视角深度校正的附加影响。
- G3 减 G0 衡量完整流程相对原始 VGGT 的变化。G3 减 G4 在相同融合规则下比较有无 R4。
- PSNR、SSIM 上升且 LPIPS 下降，方向一致才称三项同时改善。呈现各轨差异和不利结果。
- 服务器 `outputs/step14E2D2/clouds.npz` 保留五组真实初始 XYZ、来源、颜色、融合深度和邻帧支持数。`preview.png` 按 GT、G0 至 G4 排列，固定展示每条验证轨迹的首、中、末帧。图像、缓存和权重留在原服务器。

## 已有证据和本地复核

旧版 [Step14E-2](../../results/step14E2/diagnosis.md) 的 S3 与 S4 使用相同初始相机。按主协议重新核对 45 帧，Fixed 下 S3 相对 S4 的 PSNR 为 −0.7509 dB，只有 1 帧改善。Joint 为 −0.7036 dB，有 4 帧改善。改用 P2 后为 +0.1394 和 +0.2298 dB，两种模式的 LPIPS 均恶化。旧版修正器与本次 R4 不同。合成测试只用于检验点云更新数学和小规模投影，使用完全正确的目标相机及单个斜平面，未运行真实 3DGS。

在 6dof 目录执行以下 CPU 核查。重算历史配对时仅读取封存的评分 CSV。

```bash
export PYTHONPATH="$PWD/scripts"
python -m unittest -v step14e2d2.test_cloud step14e2d2.test_design
python -m step14e2d2.history
python -m step14e2d2.synthetic
```
