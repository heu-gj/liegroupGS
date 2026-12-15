# LiePoseGS

- [`3dof/`](3dof/MIGRATION_README.md): frozen historical single-scene 3DOF experiments, source, data, checkpoints, results and logs. See `3dof/experiment_archive/` for the inventory and reproduction notes.
- [`6dof/`](6dof/README.md): independent workspace for full six-degree-of-freedom camera pose and Gaussian Splatting research. Its outputs and results are isolated from the 3DOF archive.

Migration date: 2026-11-09. Regular-file SHA-256 verification: see `3dof/experiment_archive/integrity_check.json`.

The Git repository contains source code, configurations, documentation, data manifests, and experiment audit records. Raw/processed datasets, model checkpoints, training outputs, downloaded archives, and local environment caches remain local and are excluded by the root and `3dof/` `.gitignore` files. Historical references to these artifacts require the corresponding local files.
