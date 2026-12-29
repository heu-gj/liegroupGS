# V5 ｜用隐空间中的李群运动修正 VGGT-Ω 外参

研究问题是，在完全保留 VGGT-Ω 每帧内参和深度的情况下，只修正外参，能否改善几何重建和新视角渲染？进一步要检验，提升有多少来自李群伴随传递。

**目前只完成合成 RGB-D 数据上的 CPU 对照。真实 VGGT-Ω 推理、Replica 评估和 CUDA 渲染仍待验证。** 当前实现是分阶段训练的原型，没有加载旧版 16 维 MLP 权重，也未通过最后三轮几何求解反向传播。

## 实验步骤

| 步骤 | 方法 | 输出 |
| --- | --- | --- |
| V5.0 | 用 cache.py 运行冻结的 VGGT-Ω，或读取已有原始预测 | RGB、深度、逐帧 K、相机到世界变换、相机 token 和可选置信度 |
| V5.1 | 在邻帧和有重叠的跨帧图像上搜索局部匹配，做深度检查和双向检查 | 固定的图像对应、置信权重和重投影雅可比 |
| V5.2 | 在各帧局部坐标中估计四组运动，跨帧传递，训练共享门控网络后右乘更新 | 修正后的外参，以及三个等参数量模型 |
| V5.3 | 每支使用相同 K 和深度反投影，评估源帧及点云 | summary.csv、windows.csv、各窗口的 poses.npz 和 direct.ply、lie.ply |
| V5.4 | 共用原始点云初始化，分别固定各支相机训练 3DGS | 新视角 PSNR、SSIM、LPIPS-Squeeze、逐帧指标、胜出窗口数和对照图 |

### V5.2 的李群表示

每个相机的四个通道分别偏重近点、远点、短跨度和长跨度观测。每个通道由加权局部最小二乘估算一个六维运动修正量，按平移、旋转排列。平移用窗口深度中位数归一化。拼成的 24 维隐状态表示四组候选修正，相机本身仍有六个自由度。这个通道数是设计选择，尚未验证最优性。

设相机到世界矩阵为 $T_i$，相邻相机的候选修正为 $z_j$。使用同一相对位姿的伴随表示，将四组运动从相机 $j$ 的坐标系转换到相机 $i$ 的坐标系。

$$
z_{j\to i} = (I_4 \otimes \mathrm{Ad}_{T_i^{-1}T_j}) z_j, \qquad
T_i' = T_i \exp(\widehat{\delta\xi_i}).
$$

相机 token 余弦相似度、匹配质量和帧间距用于邻居加权。每帧从四个自身候选、四个与邻居的半差候选、一个零更新中学习组合权重。门控是 13→12→9 的网络，含 285 个参数。训练使用原始预测及两次随机位姿扰动，由训练场景真值监督李代数增量。验证时只用预测与图像估计修正量。精确群作用只适用于传递算子，整套网络的等变性还需要单独检验。

| 分支 | 处理 |
| --- | --- |
| direct | 原样使用初始相机。只有在真实缓存运行中才代表直接 VGGT-Ω |
| solver | 只做三轮鲁棒 Gauss–Newton |
| one | 单组几何提议复制成四通道，使用伴随传递和门控，再做三轮求解 |
| plain | 四通道，邻居直接聚合，使用门控和三轮求解 |
| lie | 完整 V5，四通道、伴随传递、门控和三轮求解 |

主比较为 lie 与 direct。lie 与 plain 用于检查伴随传递的增益。lie 与 solver 用于判断引入整个可学习模块的价值。one 与 lie 对照通道划分。各学习分支采用相同训练样本、初始化种子和优化预算，分别拟合。

## CPU 复现

在 V5 目录中运行。已验证的环境使用 Python 3.12、NumPy 2.3.5、SciPy 1.17.0、Pillow 13.0.0。

```bash
python -m pip install numpy scipy 'pillow>=9.1'
python -m unittest -v
for seed in 42 43 44
do
    python run.py --synthetic --seed "$seed" --out "runs/synthetic_$seed"
done
```

### V5.3 合成结果

程序生成三层纹理平面、相机轨迹和带噪声的输入，用图像分块亮度模拟 token。4 个训练窗口与 4 个验证窗口分开，每个窗口 32 帧。三次运行共用同一组窗口，只改变训练随机种子。表中是三次运行的窗口均值。见 [逐种子结果](results/synthetic/summary.csv) 和 [逐窗口结果](results/synthetic/windows.csv)。

| 分支 | ATE ↓ mm | 相邻旋转误差 ↓ 度 | 对应点误差 ↓ cm | 5 cm 内比例 ↑ |
| --- | ---: | ---: | ---: | ---: |
| direct | 21.665 | 0.46713 | 20.986 | 1.73% |
| solver | 5.326 | 0.04036 | 10.058 | 14.15% |
| one | 5.312 | 0.03963 | 10.185 | 13.09% |
| plain | 5.303 | 0.03974 | 10.130 | 14.24% |
| lie | 5.296 | 0.03955 | 10.124 | 13.96% |

合成数据上，几何求解已解释大部分改善。lie 的对应点误差在三次中有两次小于 plain，平均仍高于 solver。短轨迹的中心对齐容易放大整体朝向误差，影响远点位置。不能据此判断真实 VGGT-Ω 重建会提升，也不能认定伴随传递具有稳定优势。

## A100 上的真实对照

进入 V5 目录，使用已安装 CUDA 版 PyTorch、gsplat、lpips、scikit-image 和上述 CPU 依赖的环境。需准备 LPIPS 的 SqueezeNet 权重。若从图像开始，还需安装 [VGGT-Ω](https://github.com/facebookresearch/vggt-omega)，并使用获授权的 512 模型权重。

ROOT 指向实验数据根目录。已有缓存可以直接读取，无须移动数据。每个输出目录必须是新的。新建缓存时可在单独的 ROOT 下把 data/Replica 链接到已有数据，cache.py 跳过已有文件。

```text
$ROOT/data/Replica/<scene>/traj.txt
$ROOT/data/Replica/<scene>/results/frame000000.jpg
$ROOT/data/Replica/<scene>/results/depth000000.png
$ROOT/outputs/camera_cache/<scene>/<start>_native.npz
```

缓存使用可验证的原始 VGGT-Ω 输出。字段为 frame_ids [32]、c2w [32,4,4]、K [32,3,3]、depth [32,288,512]、rgb [32,288,512,3] 的 uint8 图像、tokens [32,D] 或 [32,M,D]、可选 confidence。使用 OpenCV 轴和光轴深度。兼容 outputs/windows/&lt;scene&gt;/&lt;start&gt;.npz，缺少 tokens 时读取 outputs/v2_tokens/&lt;scene&gt;/&lt;start&gt;.npy。程序核验帧号、数组形状和输入摘要，缓存来源与预处理仍需由实验者确认。

```bash
export ROOT=/path/to/experiment_root
# 已有缓存可跳过下一行
export CHECKPOINT=/path/to/vggt_omega_1b_512.pt
bash a100.sh pilot
# 小规模验证通过后再运行全量
bash a100.sh full
```

也可分开运行。已有缓存时从 run.py 开始。默认不带 --pilot 代表全量。

```bash
python cache.py --root "$ROOT" --checkpoint "$CHECKPOINT" --pilot
python run.py --root "$ROOT" --pilot --out runs/pilot
python render.py --root "$ROOT" --run runs/pilot --controls --steps 1000
```

- 训练场景为 room0、room1、office0、office1，验证场景为 room2 和 office3。office2 和 office4 保留。小规模每场景取起点 0，全量取 0、320、640、960、1280、1600，每个窗口 32 帧、步长 10。
- V5.3 利用源帧中心拟合各自的 Sim(3) 做评估。ATE 为平移均方根误差，rotation_deg 是对齐后绝对旋转误差，rpe_deg 是相邻源帧相对旋转误差。点云在像素网格上每隔 8 像素采样，按同一像素对应的真值点计算平均欧氏距离。真值深度仅用于评估。此指标与表面 Chamfer 距离、F-score 含义不同。
- V5.4 从 direct 的原始预测每隔 8 像素初始化高斯，所有分支使用相同的初值、逐帧 K、图像和顺序。只优化高斯，L1 图像损失，默认 1000 步，不做增密。每个窗口另取偏移 15、55、95、135、155、195、235、275、305 的图像用于评估。使用源帧对齐变换将测试相机映射到预测坐标系。测试图像和真值内参仅用于评估。
- 运行结束后查看 gs_1000_5arms/complete.json 和 summary.csv。差值为当前支减 direct，PSNR 和 SSIM 越大越好，LPIPS 越小越好。示例图从左至右为真值、direct、lie，启用 --controls 时再附 solver、one、plain。CUDA 算子可能存在非确定性。未生成 complete.json 的结果只代表中途进度。
