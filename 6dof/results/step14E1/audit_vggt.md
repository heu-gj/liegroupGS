# VGGT 输入与坐标审计

对本机[固定提交的官方源码](https://github.com/facebookresearch/vggt/tree/a288dd0f14786c93483e45524328726ab7b1b4ce)执行 Git 状态和关键源码 blob 核对。重新计算 VGGT-1B、14 份历史 TRAIN 缓存、210 张 RGB 和 Step9 划分的 SHA-256，均通过。具体摘要、顺序与数值误差见 [audit_vggt.json](audit_vggt.json)。从仓库根目录可运行以下检查。

```bash
source 6dof/scripts/step14d/cuda.sh
CUDA_VISIBLE_DEVICES='' python -m step14e1.vggt_audit
```

## 路径与相机约定

- [load_fn.py](https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/vggt/utils/load_fn.py) 的 crop 模式按宽 518 进行 PIL 双三次插值，高度舍入到 14 的整数倍。历史 160×120 和计划 640×480 两种原生图均变成 518×392，无裁剪、无填充。4 帧实测形状为 4×3×392×518。高分辨率输入只改变进入预处理的原生信息量，VGGT 的 patch 网格相同。
- [pose_enc.py](https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/vggt/utils/pose_enc.py) 解码末次 9 维预测。外参为 OpenCV W2C，旋转来自 xyzw 四元数。C2W 的旋转为 Rᵀ，中心为 −Rᵀt。相机轴右、下、前。相机编码末两维按垂直、水平视场角排列。fx = 259 / tan(FOVx/2)，fy = 196 / tan(FOVy/2)，主点固定为 (259,196)。合成相机经官方编解码与坐标反转后，焦距误差 0 px，C2W 最大元素误差 8.85×10⁻⁸。
- [geometry.py](https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/vggt/utils/geometry.py) 使用从零开始的整数网格，深度为相机前向 z 值，反投影是 z K⁻¹[u,v,1]ᵀ。转换到 gsplat 的半像素中心和原生尺寸应先将主点加 0.5，再按宽高分别缩放。即 p_native = diag(w/518,h/392) (p_grid + 0.5)。与官方反投影对照，每条轨迹第一个深度图合计最大坐标误差 5.96×10⁻⁸。直接取主点 (w/2,h/2) 会改变该采样约定。
- 历史 TRAIN 的平均 fx、fy、cx、cy 为 129.9429、128.3894、80.15444、60.15306 px。约 0.15 px 主点偏差来自以上固定中心约定。此转换不改变焦距的相对误差。预测点图由独立 head 产生，可以和预测 z 反投影点云不同。
- [官方训练归一化](https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/training/train_utils/normalization.py) 把样本坐标变换到首相机系并按有效点平均距离统一缩放。14 次推理的坐标系和尺度没有跨次一致保证。新的主推理只传有序 TRAIN RGB，整组一次前向传播，统一预测空间；保留解码原始坐标，避免单独移动相机引入点图错位。使用同一空间的位姿、深度与高斯。TRAIN GT 对齐图限于冻结后诊断。

## 15 帧约束

- Step14A 的 vggt.py 在图像数量、输入、预测形状、缓存读回处都验证 15。assets.py、metrics.py、inventory.py、run.py 和测试用于历史切分、轨迹与计数。model.py、train.py 和 Step14AS correction.py/cache.py、Step14B paired.py、Step14C latent.py、Step14CU inference.py/latent.py 也依赖 15 帧局部窗口或 FRAMES 常量。
- Step14D 的 adapter.py 把 210 帧重排为 14×15。registration.py、initialize.py 和 pose.py 通过整除 15 查找轨迹或局部尺度。score.py 前 15 帧属于旧 P1 协议，train_views.py、plots.py 和测试也沿用固定分组。部分 15 常量是匹配阈值、种子或图号，不能批量替换。
- 保留旧接口和历史缓存。新适配器只复用权重核验、模型对象、图像预处理、相机编解码和通用变换，按输入长度校验，避免调用历史 predict、checked 和 14×15 形状的配准逻辑。DPT 头逐帧分批输出不改变全场景注意力上下文。
