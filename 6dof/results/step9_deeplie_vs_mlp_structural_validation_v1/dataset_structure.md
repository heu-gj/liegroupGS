# Step9 · Replica 数据准备

原始 16 个候选中，**0 个**自带可直接使用的 6DoF RGB-D TRAIN/VAL 数据，**16 个**需要从网格生成。Ptex 是供网格渲染使用的纹理。16 个场景的网格、导航网格、场景配置及 Ptex 资产均存在，导航网格均经 Habitat-Sim 实际加载。源目录同时包含 office_0 和 office_1，按协议排除。原始 Replica 数据未改动，也未重新下载。

在渲染或训练前选定 **office_2、office_3、office_4**。它们是剩余三个 office 场景，与 Step7 的场景类别一致，导航面积为 12.5–22.9 m²。以下三组均已通过捕获和质量核验。其他 13 个候选留作网格资产，未评估整组渲染质量。

| 场景 | TRAIN / VAL 帧 | 有效 TRAIN 边 / 546 | 相邻有效边 / 196 | 有边相机 / 210 | 全连通 TRAIN 轨迹 / 14 | TRAIN 相邻位移 / 旋转中位数 |
|---|---:|---:|---:|---:|---:|---:|
| office_2 | 210 / 45 | 295 | 145 | 161 | 6 | 0.136 m / 2.58° |
| office_3 | 210 / 45 | 319 | 144 | 160 | 7 | 0.142 m / 2.66° |
| office_4 | 210 / 45 | 269 | 131 | 148 | 6 | 0.131 m / 2.58° |

逐帧验证了 RGB、米制前向深度、内参、SE(3) 矩阵与 OpenGL 到 OpenCV 转换。三个场景在 TRAIN 和 VAL 的相邻视图深度重投影覆盖均达到检查要求，TRAIN 覆盖率的第 10 百分位为 0.741–0.832。训练深度可供 24,000 Gaussian 的现有初始化使用。TRAIN / VAL 按完整轨迹划分，跨划分没有同时在 5 cm、5° 范围内的近重复相机。

观测边基于原 Step5A 的 ORB 和 PnP 门槛，复用 Step6B 的全匹配实现，从 TRAIN 图像和深度构建。未用真值位姿生成或修补边。图连通性和覆盖低于 Step7，office_4 有两条 TRAIN 轨迹未获得有效边。三组下游方法应共享各场景的真实边集合，任何缺边都按原样记录。

## 生成协议和路径

使用独立 Habitat-Sim 0.3.3 headless 环境和项目现有 Replica 捕获管线。分辨率为 160×120，水平 FOV 80°。每场景 17 条轨迹，每条 15 帧，分为 14 条 TRAIN 和 3 条 VAL。沿导航网格的单层路径采样，保留相机高度、滚转、俯仰和偏航变化，使用六方向渲染深度筛选相机净空。采集种子分别为 9202、9203、9204。它们独立于后续 3DGS 初始化种子。

完整数据保存在本工作区的 **6dof/outputs/step9_deeplie_vs_mlp_structural_validation_v1/data/**。每个场景目录包含：

| 文件或目录 | 内容 |
|---|---|
| rgb/ | RGB PNG |
| depth/ | float32 米制深度 NPY |
| transforms.json | 内参、OpenCV T_c2w、RGB/深度路径、轨迹和 TRAIN/VAL 标签 |
| train_rgbd_edges.json | 不含 GT 的有效 TRAIN 相对运动边 |
| train_rgbd_matching.csv | 全部 TRAIN 候选边的匹配质量和接受状态 |

[TRAIN/VAL 清单](train_val_manifest.json)记录精确路径、校验哈希、帧与轨迹 ID、渲染参数、原始网格来源和运动统计。[场景清单](scene_availability.csv)逐一列出全部 16 个候选。本轮未生成或读取 TEST，未执行训练更新。

## 决定

三个场景满足 Step9 的数据准备条件。C1、MLP、G1 的正式实验还不能直接启动。后续需先核对等监督和参数量，锁定 TRAIN 标定与 VAL 位姿估计方案，收到下一步训练指令后通过 Smoke。
