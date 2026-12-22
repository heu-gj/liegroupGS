# 执行与交付

训练使用 py310、物理 CUDA 2（进程内 cuda:0），每进程两个 CPU 线程。启动前检查 nvidia-smi，卡上无计算进程。没有操作其他用户进程。

可复现入口。先按配置放置 protocol.json 及其 SHA-256 至新的正式输出目录。

```bash
export CUDA_VISIBLE_DEVICES=2 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
step6a_python=/shares2/zhangqun/conda-envs/py310/bin/python
step6a_script=6dof/scripts/step6A_relative_sequence_v1
"$step6a_python" "$step6a_script/run.py" preflight
"$step6a_python" "$step6a_script/run.py" smoke
"$step6a_python" "$step6a_script/run.py" formal
CUDA_VISIBLE_DEVICES= "$step6a_python" "$step6a_script/report.py"
```

本次实际正式阶段开始时启动无参数 dispatcher，承担首组 office_0/101。其余五组通过 `formal --scene <scene> --seed <seed>` 在同一设备调度，每配对组有独立目录。已由其他进程创建的配对目录会触发原 dispatcher 的排他创建检查，避免重复写入。原 dispatcher 日志和独立作业日志均保留。最终交付以 24 个完整、不重复的正式 run 及每个 run 的 21 个可加载 checkpoint 验收。
