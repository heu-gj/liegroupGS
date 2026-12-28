# Step14C-U 冻结位姿修正接口

[推理代码](../../scripts/step14cu/inference.py) · [重载与接口测试](../../scripts/step14cu/test_inference.py) · [模型与预测清单](inference_manifest.json)

## 输入、输出与适用范围

输入为按时间排列的 15 帧 OpenCV C2W 齐次矩阵，列向量约定，相机轴向右、向下、向前。接受浮点 NumPy 数组或 PyTorch 张量，形状为 `[15, 4, 4]` 或 `[B, 15, 4, 4]`，精度为 float32 或 float64。一个批次内每条轨迹有独立的首帧。输出保留输入类型、形状、精度及设备。若 VGGT 返回 3×4 W2C，先用 `step14a.vggt.to_c2w` 转换，旋转为 R 的转置，中心为 −Rᵀt。不得对已经转换的 C2W 再求逆。

模型只接收预测位姿。无独立尺度恢复，无轨迹半径归一化，无真值、深度、内参或监督损失输入。D1 固定的全局 normalizer 已保存在推理权重中。VGGT 原始单位没有米制保证，网络修正后的平移也没有独立的场景尺度标定。若下游几何点由 VGGT 深度初始化，应在同一坐标系中按修正相机重新反投影，并单独验证深度与基线的尺度一致性。

## 使用示例

在本分支仓库根目录使用 Step14C 的 Python 环境，令 `PYTHONPATH="$PWD/6dof:$PWD/6dof/scripts"`。部署时只需本分支的 Python 模型代码、一个部署权重文件和对应清单条目。可以将权重复制到新路径并将该路径传给加载器。加载器会严格核验模型名称、来源 checkpoint 摘要、部署文件与权重状态 SHA256。

以下代码从已导出的第一条 TRAIN 轨迹取原生 VGGT C2W 演示，U-D1-V0 仅用于说明调用方式。接入时可将输入直接替换为冻结 VGGT 的预测。所有 18 组均导出，未按 VAL 筛选。

```python
import json
from pathlib import Path
import numpy as np
from step14cu.inference import load_pose_corrector

folder = Path("6dof/results/step14CU_optimized_direct_refinement_v1")
manifest = json.loads((folder / "inference_manifest.json").read_text())
method = "U-D1-V0"
item = manifest["models"][method]
corrector = load_pose_corrector(item["checkpoint"], {**item, "device": "cuda"})
sample = manifest["poses"][f"TRAIN_{method}.npz"]
with np.load(sample["path"], allow_pickle=False) as data:
    vggt_c2w = data["input_c2w"][0]

corrected = corrector.refine_poses(vggt_c2w)
first_camera = corrector.refine_poses(vggt_c2w, frame="first")
```

配置省略 `device` 时默认使用 CPU。模型关闭训练及参数梯度，输出与输入计算图分离。后续相机优化应以输出为初始化常量，单独构造待优化的 SE(3) 增量。该接口面向初始化，坐标变换在 CPU 双精度完成，模型前向采用 float32。

## 两个参考系与导出

记输入为 Tᵢ，首帧 A = T₀。送入历史 U 网络的是 Xᵢ = A⁻¹Tᵢ，将 X₀ 的逆乘舍入误差清为精确单位阵。网络使用 H1 右局部更新 Yᵢ = Xᵢ Exp(δξᵢ)，Y₀ = I。

- `frame="first"` 返回 Yᵢ。它与冻结评价所用的每轨首相机坐标系一致。
- `frame="input"` 默认返回 A Yᵢ。第一帧仍为 A。该变换只恢复输入的世界坐标约定。若轨迹分别推理得到各自的 VGGT 世界系，跨轨迹融合仍需独立建立帧间约束，不能直接拼接。
- `corrector.export_poses(path, vggt_c2w)` 写入一个新的 NPZ，并返回 SHA256。文件已存在时拒绝覆盖。可选 `trajectory_ids` 和 `frame_ids` 的形状分别为批次前缀与批次前缀加 `[15]`，仅用于输出关联。

| NPZ 字段 | 含义 |
|---|---|
| input_c2w | 原生输入 Tᵢ |
| corrected_c2w | 修正后 A Yᵢ |
| first_to_input | 本轨迹首帧 A |
| input_first_c2w | 首帧参考输入 Xᵢ |
| corrected_first_c2w | 网络的首帧参考输出 Yᵢ，float32 |
| trajectory_ids、frame_ids | 轨迹及帧顺序，批量导出时保留 |
| convention、explicit_scale_recovery | OpenCV camera-to-world，false |
| method、checkpoint_sha256 | 模型身份及部署包摘要 |

## 从冻结结果生成部署包并复验

在完成全部预测冻结后执行以下两条命令。生成命令读取本地训练终点、预测归档和原始 VGGT 缓存中的 C2W，不提取 GT 标签。独立推理不需要这些训练资产。

```bash
python -m step14cu.inference
python -m unittest -v step14cu.test_inference
```

部署包位于 `6dof/outputs/step14CU_optimized_direct_refinement_v1/deployment/`，包含 18 份去除优化器及训练专用解码器的权重与 36 份双坐标系预测。所有模型均以严格加载恢复，原始 C2W 先逐元素复核首帧参考 U0，再按历史 TRAIN 14 条、VAL 3 条的完整批次重放。清单记录每份部署文件摘要、来源摘要、轨迹与帧编号及重放最大绝对差。完全一致的检查针对同一 A100、相同浮点设置与批次形状。单轨迹调用、更换 GPU 或切换到 CPU 时，矩阵运算顺序可能造成浮点末位差异。测试临时文件独立于正式产物。
