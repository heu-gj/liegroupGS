# Environment and integrity notes

- Historical formal-run records identify Python 3.10, PyTorch 2.2.2+cu121, gsplat 1.4.0, and NVIDIA GeForce RTX 4090 D. See each retained run's environment/protocol/provenance JSON.
- At migration verification, `/shares2/zhangqun/conda-envs/py310/bin/python` reports Python 3.10.20, PyTorch 2.2.2+cu121, NumPy 1.26.4, Pillow 12.3.0, gsplat 1.4.0. CUDA is unavailable inside this execution context.
- No Python virtual-environment artifacts were moved; shared conda environments are outside the project.
- `checkpoints_manifest.csv` lists SHA-256 for all serialized `.pt/.pth/.ckpt/.safetensors` files (including caches separately labelled). `audit/sha256_before.json` and `audit/sha256_after.json` cover every pre-migration regular file.
