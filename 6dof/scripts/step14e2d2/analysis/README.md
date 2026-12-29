# Step14E-2D-2 复核与图表

[中文分析](../../../results/step14E2D2/diagnosis.md) · [完整表格](../../../results/step14E2D2/tables.md) · [原实验协议](../README.md)

实际运行从 8000ea50e5a9a182f557a8295de45314c4383fa2 的独立工作区开始。原始运行脚本、训练器、评分器和历史结果均保持原样。新增的 analysis 子目录与原始预检封存的 Python 文件分开管理。

在原服务器的 6dof 目录使用已有的 py310 环境，按以下顺序复核。原始缓存只读。下列命令都不会启动训练。第一条审查程序在实际训练前已经执行过，在已有记录的工作区会比对记录。后续程序需要原服务器的 outputs/step14E2D2 和完整评分结果。绘图命令会重新生成派生图表。仅查阅结果无需 GPU 或缓存。

```bash
source scripts/step14d/cuda.sh
python -m step14e2d2.analysis.audit_inputs
python -m step14e2d2.analysis.verify
python -m step14e2d2.analysis.consistency
python -m step14e2d2.analysis.tables
python -m step14e2d2.analysis.plot_clouds
python -m step14e2d2.analysis.figures
python -m step14e2d2.analysis.influence
```

- audit_inputs 核验高分辨率 VGGT 的 160×120 缓存、E5a、R4、来源索引及训练顺序，并独立用刚体变换复算 G2。
- verify 核验原有封存、训练曲线及快照、渲染数组散列和协议，逐帧从浮点数组重算 PSNR，并从逐帧台账复核三项指标的均值与胜帧数。
- consistency 使用相同的 4 至 6 帧间隔，在五组共有的来源点与目标帧上复核深度和 RGB 差异。RGB 以 [0,1] 计，深度差采用绝对对数比。
- tables 生成 Markdown 指标表、逐帧差、删一轨迹的敏感性和初始化表。frame_deltas 的三列为有符号差，fusion_interaction 是 (G3−G2)−(G4−G0)，G0-E5a 是新基线与历史同配置的差。主协议始终包含全部帧。
- plot_clouds 使用共同正交视角与比例。figures 按固定序号展示留出渲染和误差。influence 在同一对齐下分解建图轨迹的平方误差净变化，不重新配准。train_influence 的中心距离单位是 mm，转角单位是度。alignment_change 中三项画质指标均为 P2 减 P2_shared。
- figures/step14E2D2 包含五套 PNG 和 PDF。原始图像、带 GT 的全帧 PDF、离线点云查看器、NPZ 和权重仅保留在服务器 outputs/step14E2D2。

[首次执行日志](../../../results/step14E2D2/first_invocation.txt)记录所有五组训练与预检。五组终点封存后，首次评分在读取参考数据期间被终止，进程返回 143，当时未写出评分表。按原分支的中断恢复规则，再次执行 bash scripts/step14e2d2/run.sh --publish。[恢复日志](../../../results/step14E2D2/resume.txt)记录单元测试、环境检查、评分及首次推送。两次之间 sealed.json 的 SHA256 为 a8c71af99f412937332d5759413758ab7792f252b9d66a8a730a1dbe9765739d，与五份评分审计完全一致。每组正式训练仅执行一次。
