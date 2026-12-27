# LiePoseGS

## DeepLie 方法与实验

[下载中文 Word 总结](docs/LiePoseGS-methods-and-experiments.docx) · [Step12A 长跨度预测](6dof/results/step12A_deeplie_long_horizon_refinement_v1/diagnosis.md) · [Step13B 新视角合成](6dof/results/step13B_replica_pose_noise_nvs_v1/diagnosis.md)

D1 在九组 Replica 验证中均降低了 k=8 和 k=10 的隐空间端点误差。高噪声下，D1 在已知验证相机视角的平均 PSNR 比固定带噪相机高 0.5325 dB，比 SE(3) 基线高 0.0233 dB，比 D0 高 0.0011 dB。

Replica 的冻结划分每个场景含 14 条 TRAIN、3 条 VAL 和 0 条 TEST 轨迹。Step13B 的图像指标来自 VAL，独立 TEST 评价因缺少冻结数据而暂停。[查看资产审计](6dof/results/step13B_test_only_nvs_evaluation_v1/diagnosis.md)

### 各阶段报告

- [step6C3 2d latent geometry diagnosis v1](https://github.com/heu-gj/liegroupGS/blob/ffd77205ff6003e4d4fae3e8163f78a8ea74885f/6dof/results/step6C3_2d_latent_geometry_diagnosis_v1/diagnosis.md)
- [step6C3 3 multistep motion consistency v1](https://github.com/heu-gj/liegroupGS/blob/5fd5ea622c7a28c3bfc1811f462912bca5d2b2a3/6dof/results/step6C3_3_multistep_motion_consistency_v1/diagnosis.md)
- [step7B five cell multiseed v1](https://github.com/heu-gj/liegroupGS/blob/8d2cd16364e050f786a46f2a3af1149b2577775a/6dof/results/step7B_five_cell_multiseed_v1/diagnosis.md)
- [Step8 C1/C2 下游机制](https://github.com/heu-gj/liegroupGS/blob/9014b096a56f9637d634a7afe7e0f113ca095803/6dof/results/step8_c1_c2_downstream_mechanism_v1/diagnosis.md)
- [step9 deeplie vs mlp structural validation v1](https://github.com/heu-gj/liegroupGS/blob/51b5e9e530e34c38c925e34b4c70e472bf43ef60/6dof/results/step9_deeplie_vs_mlp_structural_validation_v1/step9_2/diagnosis.md)
- [step10A multihorizon deeplie 3dgs v1](https://github.com/heu-gj/liegroupGS/blob/ff464d478d1fd25079a53cd644ce87cc1badfd41/6dof/results/step10A_multihorizon_deeplie_3dgs_v1/diagnosis.md)
- [step10B deeplie pullback metric v1](https://github.com/heu-gj/liegroupGS/blob/e874771d9be0733e3f23ec6e27b379717fe02456/6dof/results/step10B_deeplie_pullback_metric_v1/diagnosis.md)
- [step11B deeplie pose graph optimization v1](https://github.com/heu-gj/liegroupGS/blob/11be3b86f9edef9aaebc5e7bf24824a7d63d55c3/6dof/results/step11B_deeplie_pose_graph_optimization_v1/diagnosis.md)
- [step11C pose graph factor audit v1](https://github.com/heu-gj/liegroupGS/blob/ae7df52161d38e2623d78e4c9f214224c9b35fb9/6dof/results/step11C_pose_graph_factor_audit_v1/diagnosis.md)
- [Step12A 长跨度训练](6dof/results/step12A_deeplie_long_horizon_refinement_v1/diagnosis.md)
- [step12B d1 deeplie 3dgs downstream v1](https://github.com/heu-gj/liegroupGS/blob/26196f826a2413ef7f8decac73dc0d80958ee14b/6dof/results/step12B_d1_deeplie_3dgs_downstream_v1/diagnosis.md)
- [step12C horizon aligned deeplie refinement v1](https://github.com/heu-gj/liegroupGS/blob/bc1765e1e3b57502c255b4656cde10af6705f435/6dof/results/step12C_horizon_aligned_deeplie_refinement_v1/diagnosis.md)
- [step13A 7scenes gscpr deeplie temporal v1](https://github.com/heu-gj/liegroupGS/blob/7696d0ea4707cccc553f6169ae9f43bb29a1a888/6dof/results/step13A_7scenes_gscpr_deeplie_temporal_v1/diagnosis.md)

## Repository layout

- [`3dof/`](3dof/MIGRATION_README.md): frozen historical single-scene 3DOF experiments, source, data, checkpoints, results and logs. See `3dof/experiment_archive/` for the inventory and reproduction notes.
- [`6dof/`](6dof/README.md): independent workspace for full six-degree-of-freedom camera pose and Gaussian Splatting research. Its outputs and results are isolated from the 3DOF archive.

Migration date: 2026-11-09. Regular-file SHA-256 verification: see `3dof/experiment_archive/integrity_check.json`.

The Git repository contains source code, configurations, documentation, data manifests, and experiment audit records. Raw/processed datasets, model checkpoints, training outputs, downloaded archives, and local environment caches remain local and are excluded by the root and `3dof/` `.gitignore` files. Historical references to these artifacts require the corresponding local files.
