# GridCell-SE3-LiePose Step01 reproducible CPU audit

Interpreter: `/shares2/zhangqun/conda-envs/py310/bin/python` (py310).
Set `CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2` and invoke Python with `-B`. Matplotlib cache is explicitly placed inside the new output directory. No GPU availability probe, simulator, renderer, network optimizer or checkpoint load is needed.

Executed order: `protection.py before`, `freeze_design.py`, `group_audits.py`, `geometry_audits.py`, `spatial_audits.py`, `unit_tests.py`, `plots.py`, `documents.py`, `independent_interface_checks.py`, `supplement_documents.py`, `protection.py after`, `finalize.py`.

Frequency design and thresholds use TRAIN only and are frozen before validation. Formal Step00 split is still a proposal: train210/validation44 are used for this diagnostic, quarantine75/215 are unused, and test is not extracted/encoded/evaluated. Whole-manifest parsing and byte hashing necessarily read its bytes, but no test coordinate statistics are used. Scripts do not write a new split into the source dataset.

`group_audits.py` contains a synthetic fixed feature-span least-squares projection to diagnose nonexistence of a general rotation action. It does not train or update the encoder/network/frequencies; coefficients are discarded. Physical SE(3) operations and latent feature equivariance are separate claims.

Most writers deliberately use exclusive creation and reject rerunning over a completed report. Do not delete or overwrite the completed audit merely to rerun it. After completion, `finalize.py --check-only` validates report/config/delivery hashes without replacing outputs. Source snapshots, configs, seeds, formulas, thresholds, actual errors and environment details are saved in the report directory. Reproduction into a different output directory requires an explicit new-run path in the scripts, not modification of the frozen original dataset or this completed evidence.

Expected result: 32 core implementation tests plus 9 independent checks pass; general SO(3)/SE(3) linear feature closure does NOT pass. Stop condition7 is recorded, full SE(3) equivariance is not claimed, and no training/Step2 follows automatically.

Root src/scripts/outputs are unchanged symlinks into 3dof. Only the authorized GridCell namespaces receive new files. All preexisting project files (including Step00), 71 external files and existing symlink targets are protected by SHA256/size/mtime_ns comparisons.
