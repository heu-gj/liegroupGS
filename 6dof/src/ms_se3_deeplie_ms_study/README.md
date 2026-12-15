# Step 1B.1 — independent CPU scale-gating study

Read-only dependencies: frozen `ms_se3_deeplie_v1` SE(3), representation, baselines,
and synthetic geometry generator. No dataset, historical checkpoint load,
optimizer, training entry point or GPU initialization.

All new code/config/tests live in this directory; outputs live only in
`6dof/outputs/MS_SE3_DeepLie/step1B_scale_gate_study/`.

- `protection.py`: exact original 40,849-file scope comparison plus full current SHA protection.
- `audit_baseline.py`: phases A/B, source hashes, 1D loss/gradient/Hessian derivation.
- `study_config.json`: fixed candidates, scales, seeds, FD tolerances and scan grids.
- `mechanisms.py`: three gated alternatives, expert-normalized variants and integrated positive slope bands.
- `experiments.py`: common probes, full gate/expert derivatives, Hessians and ablations.
- `spd_study.py`: frozen/variable SPD stress tests, trace/logdet/spectral/condition comparisons.
- `validation.py`, `tests.py`: independent six-axis and two-endpoint FD, group/invariance tests.
- `run_study.py`: phases D/E/F; stops and persists failure on mathematical/numerical error.
- `supplement.py`: integrated derivative identities, SPD scale absorption counterexample, ties and directional curvature.
- `matched_controls.py`: D-origin-matched single quadratic and pseudo-Huber controls.
- `plots.py`: saved-data-only PNG/PDF figures.
- `write_report.py`: phase G report, no tuning or sample selection.

From project root, reproduce into a **new** run subdirectory:

```bash
MS_STUDY_RUN=runs/new_recheck PYTHONPATH=6dof/src CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 /shares2/zhangqun/conda-envs/py310/bin/python -B -m ms_se3_deeplie_ms_study.run_study
```

Use the same environment with `-m ms_se3_deeplie_ms_study.supplement` and
`-m ms_se3_deeplie_ms_study.matched_controls` for the independent controls.
The plot/report scripts write top-level delivery files once and refuse to replace
already-created report artifacts.

Authoritative finished results are in `runs/revision03/`. Earlier compatibility
failures are retained. They did not alter formulas, sample seeds or thresholds.
See `authoritative_run.json` and the full report.

D is not a new pose representation or proof of training benefit. Its additive
Log-coordinate curvature result does not imply globally convex SE(3) pose
optimization. Softmax switches can produce outward-decreasing loss; all such
failures are reported. The study ends before Step 1C.
