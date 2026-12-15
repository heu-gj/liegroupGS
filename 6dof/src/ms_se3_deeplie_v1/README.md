# MS-SE3-DeepLie v1 / Step 1B

All new code is under `6dof`; Step 0, Step 1A and historical source/results remain read-only.

- `se3_ops.py`: copied Step 1A `[omega,v]` operations plus explicit `se3_*` aliases.
- `analytical.py`: exact column-vectorized homogeneous representation and left/right actions.
- `metrics.py`: configurable packed Cholesky SPD metrics and stable pseudo-Huber.
- `model.py`: SingleMetric, MSSE3DeepLie (quadratic), MSSE3ScaleSeparated (nonlinear), fresh untrained neural control.
- `local_geometry.py`: separate Jacobian and population covariance diagnostics.
- `synthetic.py`: deterministic geometry-only fixtures.

Run from the project root:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 /shares2/zhangqun/conda-envs/py310/bin/python -B 6dof/scripts/ms_se3_deeplie/run_validation.py
```

The runner refuses to replace an existing final summary. Outputs are in
`6dof/outputs/MS_SE3_DeepLie/step1B`. Development runs were archived there.
No optimizer or training entry point is provided in Step 1B.

Quadratic branches are exactly one equivalent SPD metric. The nonlinear
version has different robust transition scales but does not demonstrate
exclusive S/M/L ownership. See the report for measured S dominance, negative
retraction curvature away from zero and principal-Log cut limitations.
