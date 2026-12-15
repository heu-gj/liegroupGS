# Step1C.2：冻结训练残差梯度曝光权重

本轮已完成，不要原地重跑覆盖。结果目录：`/shares2/zhangqun/LiePoseGS/6dof/outputs/MS_SE3_DeepLie/step1C.2/`。

流程：protection before → prepare（仅train）→ smoke（独立27步）→ source lock → run_formal（九个独立进程共5400步）→ selection lock → evaluate → analyze → supplement → plots → validate → protection after → report。

- `common.py`：历史只读导入、模型/评价、CUDA1占用预检和独占保存。
- `gradients.py`：逐样本完整共享网络参数梯度、样本组/积分分支分开统计。
- `prepare.py`：历史资产清单、初始化train-only固定分组、gamma=.5且受约束权重、设计锁。
- `smoke.py`：初始化/输入/顺序/加权FD/边界/自然评价/checkpoint/CPU-CUDA检查。
- `train.py`：共同600步，B只改变样本loss权重；回调0/60/150/300/450/600；选模仍0与每50步。
- `run_formal.py`：固定顺序，物理CUDA1逐运行复查，无其他GPU。
- `evaluate.py`：锁定全部选模后，CPU统一自然无权重评价，CPU推理计时，历史GPU训练成本与显存另列。
- `analyze.py`：原始真实记录的配对比较和预设机制/任务分层判据。
- `supplement.py`：固定初始组向当前残差响应迁移，未重算权重。
- `plots.py`：8组真实数据PNG/PDF。
- `validate.py`：从保存预测和初末梯度独立复算公平性和结果。
- `protection.py`：全部既有文件SHA/size/mtime及symlink校验。
- `report.py`：报告生成，不训练。

环境：`/shares2/zhangqun/conda-envs/py310/bin/python -B -m ms_se3_deeplie_step1c2.<module>`，项目根目录，PYTHONPATH=6dof/src，PYTHONDONTWRITEBYTECODE=1；OMP/MKL/OPENBLAS各2线程。

训练时CUDA_VISIBLE_DEVICES=1、CUDA_DEVICE_ORDER=PCI_BUS_ID、CUBLAS_WORKSPACE_CONFIG=:4096:8、float64、TF32 off。prepare和最终分析CPU。所有9次训练结束后物理1出现他人任务，因此没有运行GPU评价/推理，不换卡；CPU自然评价保证A/B/C一致。此后任何复现需新输出根和重新占用检查，不能原地调用已完成入口。

历史代码和原始D未改；新包避免往冻结v1包里写。历史初始checkpoint/数据/batch直接复用，不调用数据生成器。开发启动/报告错误及派生CSV更正说明在输出development/。预设分组与判断协议、设计/源码锁在输出顶层。

固定初始样本组不等同当前loss分支；mean_i(w_i L_i)不使用minibatch权重归一化。正scalar权重不会改变同参数下单例branch argmax。C只有一项非线性损失，不伪造它的三分支。不得把M/L曝光增加、固定响应保留或更小loss当成实际任务收益。

完成后停止，没有Step1D/1E、RGB训练或3DGS。下一方案只是建议，需另行指令。
