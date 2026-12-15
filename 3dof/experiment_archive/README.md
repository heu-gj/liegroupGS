# 3DOF experiment archive

This archive indexes the historical experiments retained under `../`. It was generated from the moved files on November 9, 2026; it does not retrain or regenerate results.

- `experiment_inventory.csv` lists formal experiment sources and protocols.
- `main_results_3dof.csv` records metrics read from retained JSON summaries.
- `checkpoints_manifest.csv` records serialized artifact paths, sizes and SHA-256 values.
- `data_protocol.md`, `environment.md`, `reproduction_guide.md`, and `limitations_and_next_steps.md` document the protocols and limits.
- `integrity_check.json` records migration verification and smoke-test status.
- `audit/` contains the pre-move inventory, dry-run plan, path scan, SHA-256 manifests, and resumable move journal.

The historical phase is a single-scene 3DOF study with planar pose `[x, z, yaw]`. E0/E1 pilot results use a 400-camera protocol; Step13 and later formal results use the audited 268/43/50 split. Oracle-camera renders remain separate from estimated-camera results. The archive does not describe the work as full 6DOF, fully unsupervised, or pose-free.
