# Step14D · office_2 / 401 exploratory reconstruction

The base is the final Step14C-U commit `7f68faa3604376e390e1e1e83aa76427e5d2178d`. See [the locked protocol](../../results/step14D_vggt_deeplie_3dgs_v1/experiment_protocol.json) and [report](../../results/step14D_vggt_deeplie_3dgs_v1/diagnosis.md). This experiment uses the licensed Replica capture, the archived A100 Python environment and the server-local Step9, Step14A, Step14C and Step14C-U assets recorded in those manifests. Checkpoint names and paths are absolute. Git contains no training images, checkpoints, inference caches or Gaussian snapshots.

## Fresh run

Use a fresh checkout of this experiment on the asset host. The published run is sealed. In a **disposable copy only**, move the tracked Step14D results and figures aside before starting. Check that the new output directory is empty. Each stage rejects conflicting existing inputs or runs. Keep the historical experiments read-only. Run from the repository root with two available A100s. Use A_DEVICE and B_DEVICE to select the two GPUs for the batch runner.

```bash
source 6dof/scripts/step14d/cuda.sh
export CUDA_VISIBLE_DEVICES=0
python -m step14d.lock
python -m step14d.adapter
python -m step14d.registration
python -m step14d.initialize
python -m step14d.train smoke
python -m step14d.train boundary
python -m step14d.collect smoke
python -m unittest -v step14d.test_core step14d.test_pipeline
bash 6dof/scripts/step14d/batch.sh F
python -m step14d.collect F
bash 6dof/scripts/step14d/batch.sh J
python -m step14d.collect J
```

## Sealed evaluation

Use these commands in the sealed asset checkout. The scoring process revalidates the 16 terminal checkpoints and input files. Do not use the capture loader from any TRAIN process. A re-render can change timings. The baseline of the first TRAIN trajectory supplies an independent, prespecified sensitivity analysis. Pixels never optimize the query.

```bash
source 6dof/scripts/step14d/cuda.sh
export CUDA_VISIBLE_DEVICES=0
python -m step14d.score
python -m step14d.compare
python -m step14d.plots
python -m step14d.coverage
python -m step14d.train_views
bash 6dof/scripts/step14d/regression.sh
python -m step14d.report
```

The regression runner uses the sibling historical checkouts for package-specific sealed artifacts. CUDA rasterization uses floating-point reductions and can vary slightly between fresh runs. The comparisons share initial parameter bytes and the historical 3,000-index sampling stream. Each independent Joint warm-up is checked for camera immobility. Its Gaussian trajectory need not be bit-identical to a separate Fixed process.
