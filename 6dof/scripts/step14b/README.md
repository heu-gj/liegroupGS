# Step14B · 相同尺度、相同监督跨度下的位姿修正对照

[Step14A-S 科研复核](../../results/step14B_matched_pose_correction_v1/review/diagnosis.md) 已完成，使用 [2d11daa](https://github.com/heu-gj/liegroupGS/commit/2d11daac6731a8227c893be8f98bb4e3f3b4b9cd) 的存档。本次提交准备了下一轮单场景 Pilot，未运行新的真实训练。后续完成标志为新的 results 目录内的 pilot/decision.json。当前 review 子目录只含对上一轮的复核。

## 两个主要问题

1. 单跨度监督下，显式群作用能否超过 MLP？在同一个尺度输入中比较 D1 和 M1。另用 D6 对 M6 检查六跨度下的结果是否一致。
2. 半径尺度 B0-R 配合单跨度 DeepLie 后，能否超过原来的 B0-R？比较 R 下的 D1 和 base。用 L 下的同一对照判断修正收益对输入的依赖。跨输入结果同时反映尺度与重新训练的变化。

| 修正方法 | 运动与隐空间监督 | L 输入，原 B0-L | R 输入，原 B0-R |
| --- | --- | --- | --- |
| base | 无 | 复用冻结输入 | 复用冻结倍率 |
| M1 · MLP | k=1 | 新训练 | 新训练 |
| M6 · MLP | 六跨度 | 重放 B1 | 新训练 |
| D1 · DeepLie | k=1 | 重放 B2 | 新训练 |
| D6 · DeepLie | 六跨度 | 重放 B3 | 新训练 |

D1 在表中指单跨度 DeepLie 修正组。所有修正组都从同一份 Step12A 的 D1 历史权重初始化。所有组的前向输入均使用双向跨度 1、2、3、5、8、10。沿用 Step14A-S 的每组初始梯度标定规则，MLP 36575 个参数、显式群作用 36055 个参数。固定监督跨度可消除跨度差异，参数化和随之变化的损失权重仍属于方法差异。

预先记录平移 RMSE、旋转 RMSE、归一化形状误差、六跨度 RPE、各轨迹胜负和每次去掉一条轨迹后的结果。配对差值统一采用候选减参照，负值代表误差下降。若平移和旋转结果方向不同，分开报告。ATE 与平移 RMSE 在这里仅单位不同。逐轨迹的事后尺度投影只解释冻结后的误差构成。已观察过此 VAL，结论限于探索性研究，后续需独立场景验证。

## 只复算已有结果

从仓库根目录执行。第一条 Python 命令只读取历史归档并再生复核表。测试使用临时合成轨迹和历史文件校验，不要求私有缓存或 GPU。

```bash
export PYTHONPATH="$PWD/6dof:$PWD/6dof/scripts${PYTHONPATH:+:$PYTHONPATH}"
python -m step14b.review
python -m unittest discover -s 6dof/scripts/step14b -t 6dof/scripts -v
```

## A100 上先核验输入

使用 Step14A-S 的环境和授权 GPU，保留旧工作目录。默认在同级目录寻找实际训练生成的导出文件。单独克隆 GitHub 历史分支不会包含这些私有文件。

```bash
cd /data1/users/zhangqun/projects
git clone --single-branch --branch exp/step14b-matched-pose-correction \
  https://github.com/heu-gj/liegroupGS.git LiePoseGS-step14b
cd LiePoseGS-step14b
bash 6dof/scripts/step14b/run.sh --check-only
```

- `--previous-run` 可指定原始 pilot_* 目录。默认查找 `../LiePoseGS-step14as/6dof/outputs/step14AS_vggt_scale_deeplie_v1/runs/pilot_*`，要求全部 12 个 NPZ 与历史 SHA-256 一致。
- `--capture` 默认读取 Step9 清单中 office_2 的 transforms.json。`--d1` 默认使用 `../LiePoseGS-step12a/6dof/outputs/step12A_deeplie_long_horizon_refinement_v1/formal/office_2/seed401/D1_step8000.pt`。
- `--device` 默认为 cuda:0，可设置 PYTHON 指向原解释器。历史软件版本为 PyTorch 2.2.2+cu121 和 NumPy 1.26.4。报告记录本轮环境与历史环境。
- `--check-only` 校验旧文件、TRAIN 输入及 D1 权重后退出。使用自定义路径时，训练命令要传入相同的路径参数。

## 仅在决定开展配对 Pilot 后运行

```bash
bash 6dof/scripts/step14b/run.sh --sync
```

仅运行 office_2 / seed401 的 5 个新增修正组。每组先做 100 步 Smoke，门槛通过后从相同起点重新开始 1000 步 Pilot。同一份 TRAIN 折外尺度或已冻结的 TRAIN 拟合倍率进入对应分支。校验 D1、训练顺序、步数、参数量和修正头初始化。L 的原始训练张量还需复现上一轮的哈希。两套修正器均冻结后才对 VAL 预测，保存全部 20 份预测和哈希后才提取 VAL 真值评分。仅在重放的 B0-L、B1、B2、B3 及逐轨迹 B0-R 误差与历史结果一致时发布。

L 和 R 各自记录新增组的 initial_gradients.csv。L 的 replayed_initial_gradients.csv 在初始化副本上使用历史三组的标定系数，计算新的梯度诊断，不更新历史模型。逐跨度记录的是合并及裁剪前的梯度，非激活项的系数为零。k=1 的梯度方向作为同一损失的参照。

模型、姿态和批次安排保存在本机 6dof/outputs。同步入口只提交本次生成的 CSV、JSON、Markdown、PNG 和 PDF，限定推送至本仓库的实验分支并验证远端提交。已有结果禁止覆盖。不会自动启动九组正式训练或 3DGS。
