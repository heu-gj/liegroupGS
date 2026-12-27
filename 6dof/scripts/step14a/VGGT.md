# Step14A 的 VGGT 输入、坐标与尺度

## 在 A100 准备模型

从 LiePoseGS 仓库根目录执行。脚本将官方源码和约 5.03 GB 权重放在仓库外，检查 Git 提交与权重 SHA-256。若路径中已有不同版本，脚本会退出并保留原文件。它不会执行 pip 或更改当前 Python 环境。

```bash
export VGGT_REPO="$HOME/.cache/lieposegs/vggt"
export VGGT_WEIGHTS="$HOME/.cache/lieposegs/model.safetensors"
bash 6dof/scripts/step14a/prepare_vggt.sh
```

已有相同版本可以将两个环境变量指向现有路径。文件名以 `.pt` 结尾时脚本下载该格式。隔离网络下可以预先将锁定的官方 Git 仓库与权重复制到目标主机。

| 来源 | 固定版本或文件 SHA-256 |
| --- | --- |
| [facebookresearch/vggt](https://github.com/facebookresearch/vggt/tree/a288dd0f14786c93483e45524328726ab7b1b4ce) | `a288dd0f14786c93483e45524328726ab7b1b4ce` |
| [facebook/VGGT-1B 的 model.safetensors](https://huggingface.co/facebook/VGGT-1B/blob/main/model.safetensors) | `f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e` |
| [facebook/VGGT-1B 的 model.pt](https://huggingface.co/facebook/VGGT-1B/blob/main/model.pt) | `d15bf50a8615c8225ed48b51ea5cac673d82442ec0309036df555a053253afe0` |

## 依赖和复核

[VGGT 官方依赖表](https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/requirements.txt) 固定 PyTorch 2.3.1、torchvision 0.18.1 和 NumPy 1.26.1。以下是新建隔离环境的示例，适用于 Python 3.11 和支持 CUDA 12.1 的 Linux 驱动。若服务器已有可用环境，可以直接执行后面的复核。其他 CUDA 版本可参考 [PyTorch 版本搭配表](https://pytorch.org/get-started/previous-versions/#v231)。

```bash
python3.11 -m venv "$HOME/.venvs/lieposegs-step14a"
source "$HOME/.venvs/lieposegs-step14a/bin/activate"
python -m pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r "$VGGT_REPO/requirements.txt" matplotlib safetensors
python -m pip check
```

独立核验官方编解码器时无需加载模型权重。下列命令从仓库根目录运行，避免本地文件 `step14a/vggt.py` 遮蔽官方包。完整预检还会检查源码文件、权重、设备和模型参数是否严格匹配。

```bash
PYTHONPATH="$VGGT_REPO:$PWD/6dof/scripts" python - <<'PY'
import os
from pathlib import Path
import torch
from step14a.vggt import _source, roundtrip
repo = Path(os.environ["VGGT_REPO"]).resolve()
_source(repo, {})
from vggt.utils import pose_enc
assert Path(pose_enc.__file__).resolve() == repo / "vggt/utils/pose_enc.py"
print(roundtrip(pose_enc))
print(torch.__version__, torch.version.cuda, torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(), torch.cuda.mem_get_info())
PY
PYTHONPATH="$PWD/6dof/scripts" python -m unittest -v step14a.test_vggt
```

## 从 RGB 到相机位姿

1. 每次仅传入同一轨迹按 `trajectory_frame` 排序的 15 张 RGB。官方 [load_fn.py](https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/vggt/utils/load_fn.py) 的 crop 模式将宽设为 518 像素，将高调至最接近的 14 倍数。高超过 518 时中心裁剪。输入为 RGB 的 [0, 1] 张量。
2. 冻结 [VGGT](https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/vggt/models/vggt.py) 的全部参数并使用 `eval()` 与 `inference_mode()`。A100 上启用 BF16 自动混合精度。原模型在相机、深度、点图预测头关闭自动混合精度。传入完整序列，不提供跟踪查询、已知内参、GT 位姿或深度。
3. 官方 [pose_enc.py](https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/vggt/utils/pose_enc.py) 解码最后一次相机预测。前三维为平移，接下来的 [XYZW 四元数](https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/vggt/utils/rotation.py) 构成旋转，最后两维按高、宽次序存放视场角。内参以预处理后的像素为单位，主点为 `(W/2, H/2)`，焦距分别由对应半边长除以半视场角的正切得到。
4. [geometry.py](https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/vggt/utils/geometry.py) 在反投影时先对外参求逆。解码得到的 `[R|t]` 是 OpenCV W2C，相机轴为右、下、前。适配器输出 `[Rᵀ | −Rᵀt]` 的齐次 C2W，保留原始参考系和尺度。历史采集脚本已将 `T_c2w` 转为 OpenCV 相机轴。禁止再次翻转。预测轨迹和 GT 分别计算 `inv(T[0]) @ T[i]`。
5. 每条轨迹的私有 `predictions.npz` 保存 pose_enc、w2c、c2w、c2w_rel、K、depth 和 world_points。其 `manifest.json` 记录输入顺序及文件哈希、模型、精度、依赖、适配器摘要、原始首帧矩阵、输出形状与 NPZ 哈希。校验不符会中止。复用相同轨迹时让不同 seed 指向同一缓存目录，变更实验条件时采用新目录。缓存和权重保留在服务器。

## 研究边界

[VGGT 论文第 3.4 节](https://arxiv.org/html/2503.11651v1#S3.SS4) 将 Replica 明确列为训练来源。具体场景、轨迹与图像是否重叠尚不清楚。报告只描述 Replica VAL 上冻结视觉模型的位姿修正，不能据此声称数据集独立或零样本泛化。

[训练器](https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/training/trainer.py) 调用的[归一化代码](https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/training/train_utils/normalization.py) 将参考系移到首个相机，再按该样本有效三维点到原点的平均距离缩放平移、点与深度。网络学习这种规范化，首帧预测也可能偏离单位矩阵。重新选择首帧只能消除刚体自由度，不能恢复米制尺度。原始误差须注明按每单位 1 米进行比较的假设，SE(3) 与 Sim(3) 拟合仅用于诊断。若 TRAIN 上尺度检查不通过，应先报告偏差并停止 6DoF 训练。禁止用 VAL GT 反推推理尺度。

三个合成相机位姿的编解码回环覆盖非单位首帧、非直角旋转、非零平移和非方形图像。该核验只检查坐标变换和内参运算。实际视觉误差、米制尺度和修正效果都需要真实 RGB 推理后才能判断。
