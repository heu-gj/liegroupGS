# Reproduction guide

From any working directory, launch repository scripts with `scripts/run_legacy_3dof.sh scripts/<script>.py [arguments...]`. The launcher sets the relocated project root as the working directory and `PYTHONPATH`, then applies JSON runtime path mapping for legacy root prefixes without rewriting archived protocol/config/result files.

For formal GPU runs, supply the original environment's required `CUDA_VISIBLE_DEVICES` and use the original recorded config. Prefer evaluation/audit modes that write only to a new output path. Do not point a training command at a retained historical output directory.

The launcher's `--check` verifies path and dataset access without training. A CUDA smoke test could not be run from this environment because `torch.cuda.is_available()` is false.
