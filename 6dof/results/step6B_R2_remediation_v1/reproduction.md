# 复核与复现

基线提交为 `a460bec5638b50d458581db3dc9828aae9722adc`。本阶段锁定配置在 [protocol.json](../../configs/step6B_R2_remediation_v1/protocol.json)。历史 Step6A 训练、Step6B 匹配及冻结资产使用本服务器现存版本。复现命令依赖服务器可读的 Replica 数据、既有 Step6A 源码和冻结 checkpoint。它不会从 GitHub 下载模型或数据。必须使用新的同名目录副本执行，以便保留原诊断输出。

```bash
conda activate py310
export CUDA_VISIBLE_DEVICES=
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
python -u 6dof/scripts/step6B_R2_remediation_v1/run.py
python 6dof/scripts/step6B_R2_remediation_v1/plot.py
```

先把锁定配置复制为新输出目录的 `protocol.json`，并把归档摘要复制为 `protocol.sha256`。脚本用这两份文件锁定输入，写入前核验历史基线 SHA。重跑时在历史 SHA 的独立复现 checkout 内采用同一配置和新脚本文件。完整本机输出保存在 `6dof/outputs/MS_SE3_DeepLie/step6B_R2_remediation_v1/`，包括逐端点距离、A/B 特征成员身份、输入 SHA-256 及两次运行日志。归档的 checkpoint 清单只含路径、模型摘要和哈希。
