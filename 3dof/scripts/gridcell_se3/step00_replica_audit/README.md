# GridCell-SE3-LiePose Step00 audit code

This directory contains CPU-only data and protocol audit scripts, not a model or training pipeline. Original project code, datasets, configurations and checkpoints are read only. Writes are restricted by convention to the five newly requested GridCell namespaces. Root `scripts`, `src`, `outputs` are existing symlinks into `3dof`; their targets are preserved.

Interpreter: `/shares2/zhangqun/conda-envs/py310/bin/python`. Invoke with `-B`, `CUDA_VISIBLE_DEVICES=''`, `PYTHONDONTWRITEBYTECODE=1`, and OMP/MKL/OPENBLAS thread limits of 2. No renderer, simulator, network forward or optimizer is invoked. `common.setup()` additionally disables Adam/SGD step and checks that CUDA is not initialized.

Executed order: `protect.py before`, `data_audit.py`, `protocols.py`, `history.py`, `alignment.py`, `documents.py`, `report.py`, `plots.py`, `validate.py`, `scene_metadata.py`, `enrich_documents.py`, `protect.py after`, `finalize.py`. Most output writers use exclusive creation and deliberately reject overwriting an existing completed audit. These are evidence-generation scripts tied to this snapshot, not an instruction to rerun in place. `validate.py --check-only` rechecks the generated evidence without replacing it. `finalize.py` checks required documents, proposal hashes and protection, parses new sources, and hashes all five new namespaces.

No split is applied. Noise samples are audit probes (twists and delta matrices), not a replacement dataset. Historical checkpoint files are hashed but not deserialized. See `step00_report.md` and the machine-readable evidence in the new output directory. Stop after Step00.
