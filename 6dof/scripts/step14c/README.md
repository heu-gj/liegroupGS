# Step14C — 16-dimensional pose correction

The locked cell is Replica office_2, seed 401, with 14 TRAIN and 3 previously observed VAL trajectories. Each contains 15 frames. The input files are exactly the R tensors exported by Step14B. All correction models use the same historical sample order. Nominal Steps 14B R-M1 and R-D1 are replayed in V0 to obtain missing full-TRAIN gradient probes. R0 is reused. This is an exploratory comparison. No TEST or downstream reconstruction runs are launched.

## Reproduction

Use a fresh sibling worktree with the historical private data locations recorded in the manifests. Use a separate output tree for reproductions and keep prior publications intact. Run at the repository root with the Step14A Python environment. The scripts depend on Python assertions. Use normal interpreter mode.

```bash
export PATH="$HOME/conda-envs/py310/bin:$PATH"
export PYTHONPATH="$PWD/6dof:$PWD/6dof/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m step14c.run
bash 6dof/scripts/step14c/phase.sh smoke
python -m unittest -v step14c.test_step14c
bash 6dof/scripts/step14c/phase.sh pilot
python -m step14c.optimization
python -m step14c.evaluate freeze
python -m unittest -v step14c.test_sealed
python -m step14c.evaluate score
python -m step14c.latent
python -m step14c.tables
python -m step14c.plots
python -m step14c.verify_results
```

The run directory is created exclusively. Once the new run directory exists the training workers reuse finished arms only. The collector compares all 100 smoke rows against the first 100 rows after restart. Both phases use nine concurrent processes, distributed over GPUs 0/1/2 for Smoke and GPUs 0/1 for Pilot. Wall times include diagnostics under different contention. Memory is peak PyTorch allocation per worker. Forward latency is measured separately on one 15-frame sequence with precomputed inputs and batch size one.

## Configuration and interpretation

V0/1/2 use P0 and V3/4/5 use P1. Penalty multipliers within each triplet are 1, 0.1 and 0. R-D1-V0 is the full-feature reference. The three masks zero the corresponding head columns throughout both phases. All masks retain all prior losses and use the original full D1 coefficients. G uses the historical geometry-only head with R data. The D and M states share the D1 encoder initialization up to basis folding. The six bidirectional context spans are fixed. Only k=1 is supervised. ScaleOnly predicts one positive scalar from the average of logits of a shared 12–32–1 MLP on first-camera relative poses. Its scalar operates about frame zero. For export it multiplies the original positions in double precision while preserving rotations exactly.

Each per-step log records the objective, gradient norms before and after clipping, post-clip module norms and raw terms. Full TRAIN probes evaluate cloned models. The translation and rotation rows partition the pose term and are never added twice. P1 scales their sum to match the initial P0 parameter gradient norm. The correction penalty multiplier is applied after calibration. A gradient cosine is undefined for a zero vector. The raw cosine for a zero-weight penalty is diagnostic only. Module names refer to head, encoder and MLP or gauge. The decoder participates in total gradients. All norms use shared parameter coordinates with absent gradients set to zero. For masked networks the inference count includes weights executed in the forward pass. The connected count excludes suppressed head columns and the encoder and gauge if both features are absent.

The evaluator verifies all 46 exports before requesting VAL labels. Each corrected sequence retains the input frame zero. RPE uses valid same-path pairs, with equal weighting of squared errors per span. Positive gain means reference error minus candidate error. Projection onto a uniformly scaled trajectory and RMS shape normalization are post hoc diagnostics. Each scale component and residual is squared for the MSE decomposition. Repeated frames do not constitute independent replicates.

## Reading the results

The [Chinese report](../../results/step14C_latent_lie_pose_optimization_v1/diagnosis.md) links the complete tables. The plotting and audit commands require Matplotlib, Pillow and PyMuPDF. The audit verifies PDF drawing objects and PNG DPI. Per-step CSV logs are separate from the full TRAIN probes. The unprefixed gradient files refer to Pilot, and the smoke-prefixed probe files are collected by the final audit. The extra matched MSE and per-gap comparisons are descriptive analyses of the frozen outputs. The final audit, tables and figures do not update model parameters or predictions.
