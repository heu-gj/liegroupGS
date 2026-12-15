# Step 1D.0 独立数学审计

代码只写入 `/shares2/zhangqun/LiePoseGS/6dof/outputs/MS_SE3_DeepLie/step1D.0/`。历史包只读导入 `se3_ops.py`、解析 vec 运算和历史稳定积分函数；没有构造/执行神经 Pose Encoder 或 Predictor。

- `candidates.py`：A点轨道、B局部状态SPD、C二阶矩作用、D单SPD矩阵映射；全部冻结解析定义。
- `audit.py`：共同协议、473输入、SE3群/括号、左右作用、两种Jacobian、FD与秩。
- `representation_checks.py`：独立Sym(4)/13维仿射生成元和解析Jacobian、Adjoint链式法则。
- `supplement.py`、`metric_semantics.py`：驻点/退化反例、场与评分的区别、匹配固定SPD限制。
- `interface.py`、`interface_checks.py`：固定观测的两个相机端点；只有矩阵计算，不更新相机。
- `runtime.py`：各候选独立CPU子进程、计时与内存trace分离。
- `inventory.py`、`protect.py`：历史阅读证据及41831文件完整性；`report.py`输出数学文档，`plots.py`只读数值绘图。
- `validate.py`：独立核对原始数值和所有声称的检查；`correct_counts.py`记录并保留首轮直方图格式错误的修正。

本轮完整结果已生成。脚本使用独占文件创建，拒绝覆盖；不要直接重跑产生同名文件的入口。可以执行以下纯只读复核：

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 /shares2/zhangqun/conda-envs/py310/bin/python -B /shares2/zhangqun/LiePoseGS/6dof/scripts/ms_se3_deeplie/step1D0/validate.py --check-only
```

主报告 `/shares2/zhangqun/LiePoseGS/6dof/outputs/MS_SE3_DeepLie/step1D.0/step1D0_report.md`。新文件哈希见该目录 delivery_manifest.json。报告中的 Step1D.1 只有提案，没有可执行的训练入口。
