# Step6C3-2A 基线修正与六组只读资产审计

**六组资产全部通过。物理 CUDA 2 仍占用，训练未启动。**

使用远端 Step6C3-1A 已核实的提交 229f03b00edc138f18ca17e7ed33b582253fed80。从该提交创建独立 worktree，原工作区的九个未跟踪目录和所有历史实验保留。预检前目标路径及实验分支均未占用。

| 场景 | 种子 | C1 配对资产 | C2 状态 |
|---|---:|---|---|
| office_0 | 101 | PASS | CPU/GPU 两份复现完整，同一实验单元 |
| office_0 | 202 | PASS | 五组待训练之一 |
| office_0 | 303 | PASS | 五组待训练之一 |
| office_1 | 101 | PASS | 五组待训练之一 |
| office_1 | 202 | PASS | 五组待训练之一 |
| office_1 | 303 | PASS | 五组待训练之一 |

每组核对 Step6A 冻结协议、摘要、完整的 5,000 行 C1 训练记录和原始窗口序列。C1 共 126 个 checkpoint 在 CPU 加载，读出 scene、seed、step、method、优化器步数、协议哈希和窗口哈希。初始化与历史参数摘要一致，Adam 在 step0000 为空。将原采样器的结果在内存中与历史 NPZ 逐元素对照，六组完全一致，原 NPZ 未写入或替换。长窗的起始帧也与每批对应相邻窗核对一致。

两场景各有 210 个 TRAIN 位姿、45 个 VAL 位姿。验证轨迹均为 traj_005、traj_016、traj_019。冻结位姿包及历史窗口 manifest 对账通过，场景内 TRAIN/VAL 无共同帧 ID、轨迹或完全相同位姿。两个场景的 TRAIN/VAL 位姿摘要及归一化不同，各 checkpoint 的归一化 buffer 与所属场景 TRAIN 统计完全一致。位姿重放只读取 train/val 冻结包与来源清单。报告中原始 transforms.json 的摘要来自已冻结的数据 manifest，本轮没有打开含测试位姿的原始索引。

历史 office_0/101 C2-CPU 和 C2-GPU 的日志各为 5,000 步，7 个保存点分别通过 CPU 加载，初始化和窗口哈希与对应 C1 一致。CPU 逐步 Q 文件与 GPU replay 引用摘要一致，重复窗口的 Q 分配也通过核验。五组其余单元具备严格配对条件，无需补造历史初始化、数据或窗口。

## 硬件与停止条件

审计完成快照的物理 CUDA 2 为历史 RTX 4090 D，编号、型号、UUID 均匹配。设备利用率 75%，已用 17,432 MiB，剩余 6,784 MiB，同时有 3 个计算进程。按历史 GPU 空闲检查规则，尚不具备启动条件。这是一份瞬时快照，正式启动前需再次查询同一 GPU。

没有发现需要换基线、换数据或跨种子配对的协议冲突。office_1 既有多视图观测图的阻断不影响本轮 pose-only 资产结论。五组正式训练仍须另行确认并等待 CUDA 2 空闲。保留历史验收门槛。

192 项实际审计输入的 SHA-256 前后一致，另核对 44,408 项原历史文件状态。全程 CPU，CUDA 上下文未初始化，未读取测试位姿，0 次训练更新。报告保留在独立工作区和分支。

[逐组资产](asset_availability.csv) · [Checkpoint 元数据](checkpoint_metadata_audit.json) · [窗口审计](sampling_schedule_audit.json) · [GPU 快照](gpu_resource_snapshot.json) · [预检决定](preflight_decision.json)
