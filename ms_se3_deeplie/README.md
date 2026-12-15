# MS-SE3-DeepLie Step 1A core

Independent CPU-first mathematics. No historical imports or edits, no datasets,
checkpoint loading, optimizers, training, or GPU initialization.

Conventions: column-vector `T_c2w`, twist `[omega_x,omega_y,omega_z,v_x,v_y,v_z]`,
angles in radians, lengths in meters, column-major `vec(T)=T.T.reshape(16)`.
`relative_left(T1,T2)=T2@inverse(T1)` and
`relative_right(T1,T2)=inverse(T1)@T2` are separate APIs.

Files:

- `se3_ops.py`: Exp/Log, inverse/compose, adjoint, brackets, distances.
- `lie_generators.py`: independently constructed epsilon structure constants.
- `motion_representation.py`: exact left/right actions, primal/dual orbit blocks.
- `multiscale_blocks.py`: direct sums, valid automorphisms, metric branches.
- `local_geometry.py`: actual right Jacobians, explicit SPD W, separate rank measures.
- `validate_step1a.py`: deterministic main CPU verification with persisted failure state.
- `validate_metric_branches.py`: optional materialized 48D metric-coordinate verification.
- `protection.py`: historical SHA256/size/mtime and symlink protection.

Run the main verifier from the repository root, choosing a **new** output
folder outside `3dof` (it refuses to overwrite its reports):

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 /shares2/zhangqun/conda-envs/py310/bin/python -B -m ms_se3_deeplie.validate_step1a --output /tmp/ms_se3_step1a_recheck
```

The completed delivery is in `6dof/outputs/MS_SE3_DeepLie/step1A/`. This path
was selected by the user because root `outputs/` points into protected `3dof`.
The Step 0 proposal to use root `src/lie/` is superseded by that protection
requirement; root `src/` also points into `3dof`.

These fixtures do not train learned Lie generators. A legal representation,
a faithful orbit encoder, and a useful learned representation are separate
claims. Step 1A establishes the first two for the selected constructions and
leaves usefulness to later controlled experiments.
