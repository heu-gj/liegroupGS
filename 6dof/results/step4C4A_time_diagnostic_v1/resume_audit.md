# C0 seed401 受控续训恢复审计

模型、13组 Adam 状态、原始 loss 配置及冻结采样序列均核验通过。加载原100步 checkpoint，不重置模型或优化器；联合训练 office_0/office_1，每批各48对，总batch96。学习率0.001，clip10，无 Scheduler。原始采样序列第101–400行（零基100–399）继续，新增300次更新。

旧 RNG 快照缺失；本次固定 Python/NumPy/Torch seed401，并记录新状态。历史训练使用GPU，本次因物理GPU1被占用改CPU两线程。模型无 Dropout/BN，forward无随机操作，但不宣称与历史GPU训练逐位一致。旧200步模型未保存，本次200步是新续训产物，绝不将旧100步改称200步。

保持原损失 rec+0.1 metric+0.1 variance+eq；调用历史 common.loss（extra lambda=0）。不增加SPD或其他损失。原完整谱口径、45个验证相机门槛≥2不变；低秩不改变本次预注册400步终点。所有评价副本冻结，测试仅查划分数量，不计算测试位姿指标。新checkpoint在独立进程检验model/Adam/RNG/sampler与推理，SHA保存在旁置manifest，避免文件内自引用哈希。

逐项证据：training_config.json、audit/resume_verification.json、audit/pair_sequence.json、audit/config_lock.json。
