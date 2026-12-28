# Step14B direct VGGT pose correction

Start from an isolated checkout with the sibling Step14A, Step14A-S and Step12A private files described in experiment_protocol.json and environment.json. Use the historical py310 environment, two available A100s and a fresh outputs directory. Published files in a completed experiment should remain read-only. Run at repository root without Python optimization flags.

```bash
export PYTHONPATH="$PWD/6dof:$PWD/6dof/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for d in step14a step14as step14b; do python -m unittest discover -s 6dof/scripts/$d -t 6dof/scripts; done
python -m direct14b.run prepare
python -m direct14b.audit inventory
python -m unittest direct14b.test_direct
bash 6dof/scripts/direct14b/phase.sh smoke
bash 6dof/scripts/direct14b/phase.sh pilot
python -m direct14b.audit training
python -m direct14b.evaluate freeze
python -m unittest direct14b.test_frozen
python -m direct14b.evaluate score
python -m direct14b.diagnostics
python -m direct14b.plots
```

The historical scripts remain unchanged. The new run uses Step14A's calibrator, six-span chart, action, MLP, numerical checks and right-local updates. Step14A-S provides frozen poses and scales. Step14B supplies the matched inputs, single-span switches, gradient comparisons, pooled metrics and decomposition. Training workers have no VAL label call. Only the scorer and trajectory renderer read VAL labels, after verifying the frozen files.

The U tensor is the native relative camera export, checked against every VGGT camera. M and D use the same seeded head. G retains only the fixed global chart constants. It has a wider head to approximate inference-active parameter counts. All H1 models share the H0 rotation formula and remove the translation cap. H0 is the historical forward pass. All loss weights use the initial TRAIN gradient ratios. Both the pose and motion losses divide translation by 0.05 and angle by 5 degrees. Calibration is per arm, so the comparison includes consequent weight changes.

Per-step CSV files contain raw and weighted losses and pre-weight gradient norms. Head and encoder gradient norms are post-clip. The diagnostic CSV compares full-TRAIN gradients at initialization and completion. A zero span coefficient denotes an inactive diagnostic probe. Translation and rotation rows partition pose for diagnosis. Both are included once via pose. Cosines use all parameter coordinates. No auxiliary probes modify training.

In paired_comparison.csv positive gain means reference minus candidate. U0 treats one native unit as one metre only for numerical diagnosis. The relative shape error uses each trajectory's own RMS radius from its first frame. This normalization is confined to scoring. Timing excludes precomputed inputs and VGGT. Concurrent workers make training duration a throughput observation, not a controlled latency comparison. Files under outputs are local-only.
