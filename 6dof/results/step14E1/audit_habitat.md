# Replica office_2 数据与相机审计

核验对象为 Step9 的原始采集目录，由分割清单中的 `scenes.office_2.root` 定位。实验种子 401 与采集种子 9202 用途不同。重新采集直接重放归档相机，不重新抽轨迹。

| 检查项 | 核验结果 |
|---|---|
| 场景和采集配置 | `~/datasets/replica_dataset/office_2`，原版 mesh.ply、navmesh、textures/parameters.json 的 SHA-256 与采集凭据逐项相同。8 个 Ptex 文件全在，大小逐一相同。历史凭据未记录 Ptex 的哈希。|
| 历史分割 | `step9_preflight_replica_recovery_v1/train_val_split_manifest.json` 的 SHA-256 为 `696dfe10b95d39432eb8575047719f7634e3a4a2e3d56646c2408bfbe281e755`。TRAIN 14 轨 210 帧，VAL 为 traj_006、008、013 共 45 帧。TRAIN 帧号不连续。|
| 归档相机与图像 | transforms.json 的 SHA-256 为 `568519afbd0c8c658e74ade6010a61b19bfcf82fbaff385bbdf208ec8a9ab9c6`。255 张 RGB 的哈希与归档相同，尺寸均为 160×120。|
| Habitat-Sim | `~/conda-envs/step9-habitat39` 可导入版本 0.3.3，与采集版本相同。PINHOLE、零传感器偏移、无光照、flat 着色。传感器默认 near/far 为 0.01 / 1000 米。历史采集中的 0.15 到 20 米用于检查有效深度，3DGS 的 0.05 到 30 是渲染空间的裁剪距离。|
| 内参 | HFOV 80°，VFOV 64.36644377°。按像素中心 (u+0.5,v+0.5) 和 fx=fy=W/(2 tan(HFOV/2))，原始焦距 95.34028741 px，主点 (80,60)。原生 640×480 视场角固定，焦距 381.36114963 px，主点 (320,240)。|
| 相机变换 | 历史数据世界为 +Y 向上。Replica Ptex 在 Habitat 世界绕 X 轴正转 90°。归档 OpenGL 相机右乘 diag(1,−1,−1,1) 得到 OpenCV C2W，255 帧最大元素误差为 0，C2W × W2C 相对单位阵最大元素误差 8.88×10⁻¹⁶。重放时将归档 OpenGL C2W 左乘 T_sim_from_canonical_world，再设置 Habitat AgentState。|

历史生成代码见 [step9_capture.py](../../scripts/step9_capture.py) 和 [generate_replica_6dof.py](../../scripts/generate_replica_6dof.py)。生成器从配置读取每轨帧数，使用独立最短路、整轨划分和跨划分近视角过滤。历史 Step14D 的 adapter 与 registration 用固定的 14×15 阵列，initialize 和 pose 用整数除以 15 取得轨号，train_views 和 plots 也有相同的索引假设。score 取首 15 个中心的做法限定在 P1 历史对照。新采集按清单中每一条轨迹的实际帧号取数，训练和验证分别输出仅含 RGB、帧号和 K 的文件。重放所需的位姿仅由采集和离线审计程序读取，不向模型暴露真实位姿或真实深度。
