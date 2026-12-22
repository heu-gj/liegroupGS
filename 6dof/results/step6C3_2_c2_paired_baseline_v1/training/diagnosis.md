# Step6C3-2B · A100 C2 paired results

All 5 A100 runs completed 5000 updates and passed the step-100 Smoke. All seven checkpoints per run passed CPU reload and SHA-256 verification. The historical office_0/seed101 C2 checkpoint was reused.

## Main comparisons

| Metric | Mean paired change | 95% paired bootstrap interval | C2 lower |
|---|---:|---:|---:|
| translation_rmse_m | -88.22% | [-90.45%, -86.03%] | 6/6 |
| rotation_rmse_deg | -89.61% | [-92.47%, -86.36%] | 6/6 |
| k1 | -23.03% | [-38.95%, -0.24%] | 5/6 |
| k3 | -24.55% | [-40.25%, -2.18%] | 5/6 |
| k5 | -26.07% | [-41.34%, -4.59%] | 5/6 |
| k8 | -28.26% | [-42.38%, -8.48%] | 5/6 |
| k10 | -29.70% | [-42.81%, -11.64%] | 5/6 |
| chart_mean | -29.89% | [-39.93%, -17.34%] | 6/6 |
| chart_p95 | -30.47% | [-40.36%, -19.57%] | 6/6 |

Pose translation and rotation improved together in 6/6 pairs. Chart mean and P95 improved together in 6/6 pairs. Both k=3 and k=5 degraded in 1/6 pairs.

Among the five A100 C2 pairs, the corresponding counts were 5/5, 5/5, and 0/5. Step6A documents RTX 4090 D in its campaign-level preflight. The historical C2 was trained on an RTX 4090 D. The historical C1 runtime flags were not archived per cell. The six-unit comparison includes hardware differences. The 95% percentile bootstrap intervals use 10,000 draws of scene–seed pairs. With two scenes and three seeds, interpret them as descriptive uncertainty for these units.

The archived evaluator reproduced the primary results within the historical absolute tolerance. The exact discrepancy in the archived C2 relative-motion rotation-axis detail is recorded in training/historical_evaluator_check.json.

## Recommendation

Keep C2 as a comparison arm and defer C3-R. Inspect the scene- and seed-specific paired changes before treating C2 as a formal improvement.
Replay office_0/seed101 on A100 before the formal baseline decision. Its legacy checkpoint changed the three normalized errors by k1 +30.33%, k3 +27.79%, k5 +24.27%. It is the only pair with joint k=3/5 degradation. A matched replay would test whether this result repeats on A100.
