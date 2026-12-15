# Step1C.3：CPU只读几何互补/冗余诊断

当前任务已完成，全部产物：`/shares2/zhangqun/LiePoseGS/6dof/outputs/MS_SE3_DeepLie/step1C.3/`。
源码只在用户指定的本目录；根scripts链接到3dof，不用于写入。旧源码、checkpoint、数据/日志均不改。

流程：protect before → audit → responses → geometry → spd → ablation → runtime → summarize → plots → directions → validate → protect after → report。
入口`/shares2/zhangqun/conda-envs/py310/bin/python -B <本目录脚本.py>`，CUDA_VISIBLE_DEVICES=''，PYTHONDONTWRITEBYTECODE=1，OMP/MKL/OPENBLAS各2线程，float64。

旧SE3运算/损失只读导入，不重新实现Exp/Log/Adjoint。公共setup阻断Adam/SGD.step，不构造优化器；无训练或新数据生成。独占创建输出，不能原地覆盖复跑。

- `audit.py`：实际资产、恢复原9个A/B/C selected/final，选模规则复核。
- `responses.py`：原467固定探针和原val/test已保存残差，真实scalar/modal响应及raw/RMS/zscore相关和谱。
- `geometry.py`：scalar1×6 J、堆叠/求和、两模态2×6诊断、共享vec16×6，主角度及FD；详细test只取预定每组前2，完整test秩另存。
- `spd.py`：当前共享I与历史标定参照，不能虚构三个独立SPD或对非SPD做AIRM。
- `ablation.py`：原beta不重归一化的7种loss删除，固定响应/曲率和仅val预测不变检查；不用test选新subset。
- `runtime.py`：20热身100次CPU重复，全部subset先计算同一terms再mask，明确不是优化过的单尺度实现成本；native tensor peak不可测部分标注。
- `summarize.py`：分层证据与四类结论限制，不强迫把不同响应说成新增位姿信息。
- `directions.py`：右奇异方向，历史满秩线性参考空间相同的反例。
- `plots.py`：八组实际数据PNG/PDF。
- `validate.py`/`protect.py`：数学/资产/源锁/历史校验。
- `report.py`：汇总报告；保留数值summary旧状态后追加完成状态，不改数值。

fixed467是压力探针而非全部OOD；通用scope helper的一次派生重复标签更正和旧表保存在输出development/。未改自然val/test数据、统计或模型。

D的S/M/L是scalar loss项。scalar Jacobian秩1并非预测器只有1DOF；三个scalar堆叠最多观察两项径向能量，不能与共享SE3 code的rank6混淆。删除loss不改变预测前向，因此冻结模型task ablation为0变化不能代替独立单尺度训练。C残差上的D响应仅为探针，C没有三个D分支。

结论和最小补充实验在step1C3_report.md；补充训练需新授权，当前不执行。完成后不Step1D/3DGS。
