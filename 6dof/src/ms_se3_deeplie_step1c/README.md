# Step 1C：独立受控 CPU 合成学习

原始结果：`/shares2/zhangqun/LiePoseGS/6dof/outputs/MS_SE3_DeepLie/step1C/`。
固定协议、三种子 D/control 配对、冻结 W=I、600步、CPU float64。

- `config_v1.json` 与 `step1C_protocol.md`：训练前锁定的设置/成功规则。
- `data.py`：4次右乘独立噪声观测；无标签输入；不同split seed及张量SHA。
- `model.py`：共同24→32→32→6 SiLU，2054参数；右乘预测校正。
- `losses.py`：独立实现 D 与原点/参考梯度校准的单径向 pseudo-Huber。
- `tests.py`：Phase1九项检查；只读核对历史D源码。
- `train.py`：tiny与formal固定预算训练，不导入测试集。
- `run_formal.py`：原始六个独立CPU进程顺序执行；已完成，不覆盖重跑。
- `evaluate.py`：选模锁定后生成测试集，保存逐样本预测、独立几何指标及配对统计。
- `diagnostics.py`：真实残差/网络参数的逐分支梯度，加性Log与物理右扰动Hessian。
- `review.py`：从磁盘独立重算选模/指标/配对初始化与batch/数据支持。
- `plots.py`：存储数据的静态PNG/PDF；`supplement.py`：单分支曲率及明确标注post-hoc失败点诊断。
- `protection.py`：历史SHA256/size/mtime_ns/符号链接保护。
- `report.py`：仅由持久化结果生成报告；没有训练或调参。

原始入口用独占创建拒绝覆盖已有产物。原结果已完成，不能原地再次运行 tests/train/evaluate。
`review.py`也使用独占文件，执行一次后不会静默覆盖其结论。

需要另行明确复现实验时，下面命令在Step1C内创建全新目录，并重复**相同**3840个优化器步骤（含tiny），不会自动扩大预算、改变超参数或进入下一阶段：

```bash
cd /shares2/zhangqun/LiePoseGS
PYTHONPATH=6dof/src CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 /shares2/zhangqun/conda-envs/py310/bin/python -B -m ms_se3_deeplie_step1c.reproduce --run-name explicit_repeat_01
```

该命令未在原始实验后再次执行。输出为`step1C/reproductions/explicit_repeat_01/`。
模型、数据、batch和checkpoint均可逐项哈希复核；实际CPU时间不保证逐位一致。
历史checkpoint只读字节SHA，不反序列化；torch.load只用于本阶段新生成的数据和模型。
共享SE3运算来自冻结`ms_se3_deeplie_v1/se3_ops.py`，禁写pyc；经典Autograd避免原PyTorch版本的torch.func常量构造兼容问题。

D是一个可重写成单个分离模态多转折函数的损失，不增加位姿信息。
分支门控、损失值、真实梯度和Hessian所有权有独立口径。
最终性能看统一几何误差，不比较两种损失绝对数值，也不由曲线漂亮推断3DGS收益。
