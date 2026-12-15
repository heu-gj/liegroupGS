# 3DOF migration record

Migrated on 2026-11-09 from `/shares2/zhangqun/LiePoseGS` to this directory by same-filesystem atomic renames. The original experiment files remain byte-for-byte verified by SHA-256. See `migration_path_map.json` and `experiment_archive/audit/` for old/new paths, manifests, exception records, and restartable move journal.

The sole data symlink was updated from an absolute old-root target to `../../../raw/mp3d/data/output`; it still resolves to the same in-tree data. Historical configs, results, scripts, and checkpoints were not rewritten. Legacy JSON paths are mapped in-memory only by `scripts/run_legacy_3dof.sh`.

Root `.git`, `.agents`, and `.codex` were retained as sandbox-mounted shared metadata. The execution view did not expose actual Git repository metadata. CUDA was unavailable during post-migration validation, so GPU formal smoke evaluation remains pending on the original GPU host.

For historical absolute paths embedded in manifests, the root contains compatibility symlinks `data`, `outputs`, `scripts`, `src`, and `figures` pointing into `3dof/`. They contain no independent files and prevent old readers from breaking; new work must use explicit `3dof/` or `6dof/` paths.
