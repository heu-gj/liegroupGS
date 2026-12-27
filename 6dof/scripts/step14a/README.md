# Step14A · VGGT 初始化的 DeepLie 相机位姿修正

本轮只运行 Replica 的 `office_2 / seed401`。先用真实 RGB 获得冻结 VGGT 的原始误差，再检验右局部位姿修正能否降低 VAL 误差。程序在尺度异常、Smoke 失败或 Pilot 完成时停止。不会启动九组正式实验或改动渲染代码。

## 在实验服务器运行

请使用可访问历史 Step9 采集目录和 Step12A 权重的 A100 会话。下面的路径与存档一致。新建独立工作目录时执行以下命令。已有同名目录时先检查其分支与工作树，避免覆盖已有结果。

```bash
cd /data1/users/zhangqun/projects
git clone --single-branch --branch exp/step14a-vggt-deeplie-pose-refinement \
  https://github.com/heu-gj/liegroupGS.git LiePoseGS-step14a
cd LiePoseGS-step14a
bash 6dof/scripts/step14a/run.sh --prepare --sync
```

- 运行前激活含 CUDA PyTorch、torchvision、NumPy、Pillow、huggingface_hub、einops、safetensors 和 matplotlib 的 Python 环境。已有环境可以设置 `PYTHON` 为解释器路径。若需要新环境，Python 3.11 且驱动支持 CUDA 12.1 时可先运行 `bash 6dof/scripts/step14a/setup_env.sh`，再执行 `export PYTHON="$HOME/.venvs/lieposegs-step14a/bin/python"`。该脚本只向新建的虚拟环境安装软件。
- 默认使用当前会话可见的 `cuda:0`，遵循调度器的 `CUDA_VISIBLE_DEVICES`。需要指定其他可见卡时使用 `--device cuda:1` 等。
- `--prepare` 在工作树之外准备固定版本的官方 VGGT 和公开权重，约需 5 GB 下载空间。支持预先设置 `VGGT_REPO` 和 `VGGT_WEIGHTS`。代码、哈希、坐标与数据重叠来源见 [VGGT.md](VGGT.md)。
- `--sync` 核对分支、推送目的地和远端 HEAD，仅提交本次生成的统计、清单、诊断、论文图。要求服务器已有 GitHub 写入凭据。不会强推。实际 Pilot 成功或因尺度暂停时都核对远端 SHA。环境错误的日志只留在服务器，修复后可重试。
- 只核验环境和权重时使用 `bash 6dof/scripts/step14a/run.sh --prepare --preflight-only`。不附加 `--sync` 时仅保存本地结果。若要保留同步能力，预检可单独加 `--sync`，或直接运行带同步的完整命令。

### 历史资产

| 资产 | 默认位置或检查规则 |
| --- | --- |
| 原始 Replica | `/data1/users/zhangqun/datasets/replica_dataset` 是渲染源。直接复用已锁定的 Step9 RGB 轨迹，避免重采样导致帧变化。 |
| Step9 采集 | [已冻结划分](../../results/step9_preflight_replica_recovery_v1/train_val_split_manifest.json) 中的 `scenes.office_2.root`，支持 `--capture` 指向包含同一份 transforms.json 和 rgb 目录的副本 |
| D1 | `../LiePoseGS-step12a/6dof/outputs/step12A_deeplie_long_horizon_refinement_v1/formal/office_2/seed401/D1_step8000.pt`，支持 `--d1` 指向同文件 |
| D1 SHA-256 | `88820bfcc387a8aecbfecb4c151b0f70a8f7c425357101068687bfd1d1fc2f82` |

程序交叉检查 [Step12A](https://github.com/heu-gj/liegroupGS/commit/6aeae08118240e8fbd5d00ee3f2cad1d837e9e53) 和 [Step13B](https://github.com/heu-gj/liegroupGS/commit/c96854607f2ef3b5ef32ff527977282034f5a1d7) 中九个历史单元的记录。实际加载仅限本次 D1，严格核对文件、参数、训练归一化、隐空间 RMS、正交基、群作用及 Adam 状态。新目标从配对的新优化器开始，历史权重只读。

## 判定顺序

1. 校验 14 条 TRAIN 轨迹和 3 条 VAL 轨迹，每条 15 帧。先运行 `traj_000` 和 `traj_006` 的 RGB 推理检查，再完成其余 15 条。每个序列仅推理一次。模型仅收到 RGB。相机、深度、点图和内参缓存在服务器，跨 seed 共用。缓存元数据与文件哈希不符时停止，可用 `--cache` 指向新目录。
2. VGGT 和 GT 分别以自己的第一帧作为原点。原尺度比较暂按一单位等于一米。TRAIN 的每条 Sim(3) 倍率和轨迹半径比须在 [0.8, 1.25]，中位倍率须在 [1/1.1, 1.1]，四分位比不超过 1.1。静止或尺度不可辨识时停训。这些是运行前选定的工程阈值，不能证明米制可辨识性。
3. 若尺度异常，保留冻结 B0 的最终评分及对齐诊断。另在 TRAIN 内用其余 13 条轨迹的投影倍率中位数预测留出轨迹的尺度，评估单一倍率是否有希望。此步骤不修改预测，不向 VAL 传递倍率，不启动修正训练。
4. 尺度通过后，B1、B2、B3 分别运行 100 步 Smoke。检查非零梯度、修正头更新、群作用复合、210 个位姿上的编码器右局部雅可比、隐空间方差和有效秩、修正幅度、全局刚体变换等变性。全部通过才重新从配对初始化运行各 1,000 步 Pilot。固定最后一步，无 VAL 选择。
5. 严格重载各 Pilot 权重，冻结后复用相同 RGB 的 VGGT 输出。写出修正预测后才提取 VAL 位姿评分。若前面因尺度暂停，只有 B0 可供评分。SE(3) 和 Sim(3) 对齐仅用于诊断。原尺度的 ATE 与平移 RMSE 只差单位。多跨度 RPE 按轨迹计算有效帧对。
6. 结果只代表 Replica VAL。VGGT 论文列出 Replica 训练来源，具体帧重叠未知。没有 TEST。检查完整报告后再决定后续实验。

## 对照和实现选择

| 组别 | 运动预测 | 训练跨度 | 训练参数 / 推理活跃参数 |
| --- | --- | --- | --- |
| B0 | 原始 VGGT | 无 | 无修正参数 |
| B1 | 普通残差 MLP | 1、2、3、5、8、10 | 36,575 / 30,742 |
| B2 | D1 显式群作用 | 仅 1 | 36,055 / 30,222 |
| B3 | D1 显式群作用 | 1、2、3、5、8、10 | 36,055 / 30,222 |

三个修正模型使用相同的双向多跨度输入、初始化的修正头、训练顺序和步数。B1 将 D1 的初始正交基合并到编码器末层，在修正阶段无显式群作用。B1 对照可检验修正阶段的贡献，无法隔离历史 D1 预训练的影响。B2 只改变运动与隐空间监督的跨度。所有修正均采用相机坐标系的右局部更新，首帧修正固定为零。用先验的 TRAIN 中心平移首帧规范化后的坐标，以复用原归一化器。共同左乘全局刚体变换时，修正头输入不变。

平移和旋转单位分别选 0.05 m、5°，修正量每一维使用平滑饱和函数限制为相应单位的四倍。各损失系数仅在初始模型上用全部 TRAIN 的梯度范数标定。未激活的防坍缩项沿用度量项系数。采用 Adam，学习率 0.0003，每批 4 条轨迹，梯度范数裁剪为 1。检查代码与数值选择见运行输出的 training_protocol.json、loss_definition.json 和 correction_model_architecture.json。

## 产物与退出码

- `6dof/results/step14A_vggt_deeplie_pose_refinement_v1/` 包含本轮的 decision.json、diagnosis.md、审计与按方法和轨迹拆分的 CSV。子目录 [checks_cpu](../../results/step14A_vggt_deeplie_pose_refinement_v1/checks_cpu/diagnosis.md) 单独记录无 GPU 环境的工程检查。
- `6dof/figures/step14A_vggt_deeplie_pose_refinement_v1/` 在真实 Pilot 成功后输出 7 类 300 DPI PNG 和 PDF，场景比较图只显示本轮测得的 office_2。
- `6dof/outputs/step14A_vggt_deeplie_pose_refinement_v1/` 只留在实验服务器。每次执行使用独立 runs 目录。不要上传模型、RGB、深度、点图、私有缓存或权重。
- 退出码 0 表示所请求阶段完成，2 表示预检未通过或命令行参数错误，3 表示尺度暂停。程序异常或同步失败时查看日志。已完成的 Pilot 不会被覆盖。

### CPU 软件回归

```bash
export PYTHONPATH="$PWD/6dof:$PWD/6dof/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest discover -s 6dof/scripts/step14a -t 6dof/scripts -v
python -m step14a.check_pipeline
```

测试使用临时合成数据和随机权重。最后一个命令覆盖三组的完整迭代次数，退出后清理测试权重和指标。测试不能给出 VGGT 在 Replica 上的误差。
