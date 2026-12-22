# Step6C3-2C · Historical C2 replay on A100

**Outcome B.** A100 increased all three normalized errors against the same C1. The historical regression recurred.

The A100 run completed 5000 updates in 150.9 seconds on physical GPU 0. Step-100 Smoke passed. All 7 checkpoints were independently loaded and hashed. Initialization, the sample schedule and all historical Q assignments matched. The three checkpoints were evaluated using the same CPU evaluator and frozen TRAIN/VAL data.

| Metric | Same C1 | RTX 4090 D C2 | A100 C2 | RTX vs C1 | A100 vs C1 |
|---|---:|---:|---:|---:|---:|
| translation_rmse_m | 0.0573358 | 0.00410074 | 0.00400921 | -92.85% | -93.01% |
| rotation_rmse_deg | 2.76574 | 0.35761 | 0.366158 | -87.07% | -86.76% |
| k1 | 0.0182061 | 0.0237283 | 0.0237308 | +30.33% | +30.35% |
| k3 | 0.0533731 | 0.0682074 | 0.0682142 | +27.79% | +27.81% |
| k5 | 0.0866868 | 0.107726 | 0.107734 | +24.27% | +24.28% |
| k8 | 0.133234 | 0.156431 | 0.156429 | +17.41% | +17.41% |
| k10 | 0.163085 | 0.182656 | 0.182635 | +12.00% | +11.99% |
| chart_mean | 0.559988 | 0.543811 | 0.54386 | -2.89% | -2.88% |
| chart_p95 | 0.865081 | 0.786509 | 0.786539 | -9.08% | -9.08% |
| jacobian_rank | 6 | 6 | 6 | +0.00% | +0.00% |
| validation_effective_rank | 2.30701 | 2.34107 | 2.34119 | +1.48% | +1.48% |
| condition_max | 2.94625 | 2.30381 | 2.30429 | -21.81% | -21.79% |
| singular_min | 0.347934 | 0.21849 | 0.218534 | -37.20% | -37.19% |

![Raw and normalized multi-step errors](historical_a100_replay_multistep.png)

TRAIN centered latent RMS was 1.099309 for C1, 0.521145 for historical C2, and 0.521140 for A100 C2. The Step6A metric divides each model's raw L2 RMSE by its own TRAIN centered latent RMS. A100 raw L2 RMSE changed by -38.21% / -39.41% / -41.08% at k=1/3/5. The raw residual and latent scale both shrank. The latent scale shrank more, which accounts for the higher normalized error.

| Validation trajectory | A100 vs C1 k=1 | k=3 | k=5 |
|---|---:|---:|---:|
| traj_005 | +49.76% | +56.32% | +62.37% |
| traj_016 | +38.56% | +34.62% | +29.09% |
| traj_019 | +5.61% | -4.18% | -14.92% |

After substituting the replay, 5/6 scene–seed pairs improved at all three primary horizons. At least one scene or seed mean fell short of improvement at a primary horizon.

The A100 and RTX 4090 D runs used FP32 with AMP disabled and the same effective TF32 flags. PyTorch, the CUDA build and cuDNN versions matched. The GPU model and driver differed. Deterministic algorithms were disabled in both runs. A single matched replay cannot isolate the effects of hardware, driver or training numerical variability. The campaign used historical C1 checkpoints and sampled two scenes and three seeds.

## Research decision

Keep C2 as a comparison arm and defer a formal baseline decision and Step6C3-R. Investigate the replayed cell's raw errors, latent scale, and trajectory-level deviations.
