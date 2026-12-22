# Reproduction

Python environments already installed:

- Capture requires Habitat-Sim 0.3.3 and the upstream Replica assets. Set `LIEPOSEGS_HABITAT_PYTHON` to the Habitat environment's Python.
- Mathematics/rendering/training: `/data1/users/zhangqun/conda-envs/py310/bin/python`, PyTorch 2.2.2+cu121 and gsplat 1.4.0.
- The PyTorch runner exposes A100 GPU 0 by default. Set `CUDA_VISIBLE_DEVICES` to choose another GPU. Habitat uses the GPU index in its capture configuration.

Run from the project root:

```bash
6dof/scripts/run_habitat.sh --probe
6dof/scripts/run_habitat.sh
6dof/scripts/run_habitat.sh --audit-clearance
6dof/scripts/run_py310.sh test_se3.py
6dof/scripts/run_py310.sh test_renderer_6dof.py
6dof/scripts/run_py310.sh audit_replica_6dof.py
6dof/scripts/run_py310.sh run_po3dgs_6dof.py --smoke
6dof/scripts/run_py310.sh run_po3dgs_6dof.py
```

GPU/EGL access must be enabled on the host. For another reproduction, choose fresh `dataset_dir` and `output_dir` names in a copied config; dataset and run creation reject an existing directory. The original v1 capture is retained as rejected evidence; use the accepted v2 dataset. The configuration file has a `.yaml` suffix but contains valid JSON, which is also valid YAML 1.2 and is parsed without an extra dependency.

All writes, build/cache files, generated data, checkpoints, metrics and documentation stay under `6dof/`. Original Replica files and `3dof/` are read-only. Full 3DOF SHA-256 manifests before and after the task verify this constraint. The pretrained VGG files are read-only external metric dependencies and are not downloaded or copied into the experiment.

The source code manifest, frozen configuration, dataset/frame hashes, noise samples, Gaussian initialization, training frame schedule hash, validation logs, optimizer states and RNG states are saved. CUDA rasterizer backward uses float32 atomic reductions: resume is checked within 1e-6 rather than promising bitwise-identical future training on all hardware. Selected checkpoint inference itself is verified separately.
