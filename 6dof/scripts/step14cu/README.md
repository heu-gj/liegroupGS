# Step14C-U — direct refinement of raw VGGT poses

Start from the isolated branch based on Step14C b56634a. Use a fresh worktree and the private data roots identified in the historical manifests. The raw inputs are exactly the TRAIN and VAL U exports from Step14B direct. The first camera is fixed to identity and no scale is applied. U0 position errors assume one metre per native unit only for numerical comparison. No absolute scale claim follows. All trained poses use that same unscaled input, H1 right-local updates and the fixed Step12A global chart.

The program reads Step14C tables for the 18 R references. It does not retrain them. Results are exploratory on the previously observed office_2 split and seed 401. The headline V4 comparison is the counterpart of the Step14C V4 experiment. No VAL selection or alignment is used.

## Reproduction

Run the commands from the repository root in the archived Python environment. The six worker processes use GPUs 0 and 1. Match the allocation to the available devices when reproducing. The code uses assertions. Use the normal interpreter without optimization. A fresh output directory is required for the initial run. Model state and local evaluation arrays are separate from the tracked results.

```bash
export PATH="$HOME/conda-envs/py310/bin:$PATH"
export PYTHONPATH="$PWD/6dof:$PWD/6dof/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m step14cu.run
bash 6dof/scripts/step14cu/phase.sh smoke
python -m unittest -v step14cu.test_protocol
bash 6dof/scripts/step14cu/phase.sh pilot
python -m step14cu.optimization
python -m step14cu.evaluate freeze
python -m unittest -v step14cu.test_seal
python -m step14cu.evaluate score
python -m step14cu.analysis
python -m step14cu.direction
python -m step14cu.latent
python -m step14cu.inference
python -m unittest -v step14cu.test_inference
python -m step14cu.tables
python -m step14cu.plots
python -m step14cu.verify_results
```

## Protocol

G, M and D are the unmodified Direct architectures. Full TRAIN calibration, loss calculation and gradient probes call Step14C implementations directly. V0–V2 use historical pose supervision and V3–V5 balance the rotational gradient once at initialization. The correction penalty multipliers are 1, 0.1 and 0 in that order, applied after calibration. Only the adjacent horizon is supervised. Six forward and six backward context slots are unchanged. Smoke and Pilot always start from the same initial state, with no transfer of optimizer state. All 38 prediction arrays and their hashes must exist before the scoring process can use VAL labels. The only fitted scale appears in a post hoc projection diagnostic.

The sign of gain is reference minus candidate. In u_vs_r_comparison.csv, positive values favor R. In lie_structure_ablation.csv, positive values favor D. A paired MSE fraction can exceed 100% when its complementary term is negative. The deployment API operates on one or more independent 15-frame paths and does not register their coordinate systems.

[Results](../../results/step14CU_optimized_direct_refinement_v1/diagnosis.md) · [Tables](../../results/step14CU_optimized_direct_refinement_v1/tables.md) · [API](../../results/step14CU_optimized_direct_refinement_v1/inference_interface.md) · [3DGS audit](../../results/step14CU_optimized_direct_refinement_v1/step14d_3dgs_integration_plan.md)
