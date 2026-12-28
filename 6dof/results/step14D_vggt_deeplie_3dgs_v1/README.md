# Step14D · office_2 / seed 401 · exploratory Pilot

**主协议的 A 组受场景尺度错配影响，A3 有 22/45 帧只渲染出背景。** 解读主表时请同时阅读覆盖率和独立参考尺度对照。两套协议使用同一批冻结终点。

- [中文科研报告](diagnosis.md) 与 [决策](decision.json)
- [八组 Fixed / Joint 和 44 行完整比较](comparisons.md) · [LaTeX 双表](paper_tables.tex)
- [主表](summary.csv) · [参考尺度表](sensitivity.csv) · [覆盖记录](render_coverage.csv) · [逐视图失败记录](render_ledger.csv)
- [配对差值](paired_comparisons.csv) · [参考尺度差值](paired_comparisons_sensitivity.csv) · [逐轨迹](per_trajectory_nvs.csv) · [逐视图](per_view_nvs.csv)
- [位姿与几何](pose_metrics.csv) · [逐帧位姿](pose_frames.csv) · [初末位姿](pose_stages.csv) · [轨迹尺度变化](scale_components.csv) · [TRAIN 视图复核](train_view_diagnostics.csv)
- [协议](experiment_protocol.json) · [环境](environment.json) · [历史审计](historical_audit.json) · [配准](registration_audit.json) · [起始快照](initial_gaussians_manifest.json)
- [运行记录](run_status.csv) · [训练曲线](training_curves.csv) · [终点路径与 SHA256](frozen_manifest.json) · [评分与权重](score_audit.json) · [验证](verification.json)
- [复现实验](../../scripts/step14d/README.md) · [30 对图表](../../figures/step14D_vggt_deeplie_3dgs_v1/) · [图表哈希](figure_index.csv)

`valid_views` 指至少有一个像素累积不透明度大于零，`scored_views` 始终包含全部 45 帧。覆盖过低的图像也参与均值。尺度敏感性表仅换算查询位姿，TRAIN 位姿指标仍在原生建图坐标中。跨族不报告不可比的平移差值。所有配对指标为前者减后者，LPIPS 为负值时前者更好。

数据与组合图用于非商业科研。参见 [Replica Dataset](https://github.com/facebookresearch/Replica-Dataset) 和 [研究条款](https://github.com/facebookresearch/Replica-Dataset/blob/main/LICENSE)。公开内容限科研图表与轻量记录，未上传数据集、单张原始视图、缓存或模型。
