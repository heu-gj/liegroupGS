# Step 1D.1：有限最终数学审计与观测约束设计

代码根目录 `/shares2/zhangqun/LiePoseGS/6dof/scripts/ms_se3_deeplie/step1D1/`；结果根目录 `/shares2/zhangqun/LiePoseGS/6dof/outputs/MS_SE3_DeepLie/step1D.1/`。历史模型、相机、数据、checkpoint、3dof全只读。

- `equivalence.py`复用冻结Step1D.0 A公式，对原P及原点匹配Aeq做固定函数/J/H比较；先锁定停止判定，再读取保存ID/OOD motion作描述复核。
- `history.py`完整读取指定五阶段实际源码/报告；没有执行其中的训练或优化脚本。
- `graph_audit.py`复用RGB-D内点和观测，计算条件化点到点GN信息及6N图谱；不解线性更新、不优化位姿。旧float32旋转只在一次性副本正交化以校验严格gauge。
- `residual_audit.py`用phi1(ad)独立推导两端点Log残差Jacobian；`verify_curvature.py`核对完整Hessian FD与原点身份。
- `documents.py`输出停止决定及观测/不确定性/gauge/Deep Lie角色/未来pilot协议；协议not_run。
- `summarize.py`、`plots.py`、`report.py`只处理保存数值。
- `protect.py`及`finalize.py`封存41910个历史文件的完整性和所有新增交付；`validate.py`核对证据。

没有teacher或Pose Encoder前向，没有网络训练、pose graph solve、Gaussian更新、renderer或GPU工作。原D、均衡D和A不删除。当前多尺度结构路线正式关闭。

本轮输出已存在，产生同名输出的入口采用独占写，禁止覆盖重跑。可纯只读复核：

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 /shares2/zhangqun/conda-envs/py310/bin/python -B /shares2/zhangqun/LiePoseGS/6dof/scripts/ms_se3_deeplie/step1D1/validate.py --check-only
```

主报告与下一阶段协议仅设计，不构成训练或3DGS运行入口。原始失败记录在结果development/；交付SHA见delivery_manifest.json。
