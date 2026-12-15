# Step4C4B-4 Preflight

All five fixed input hashes, the protocol hash, the historical Control provenance, step100 model and 13 Adam states, original Pair pool, schedule rows101–200, normalization, fixed probes, and six historical diagnostic batches were verified. The Control is the existing C0 step200 checkpoint and is not retrained.

The Encoder scope is exactly three Linear weights and biases (six tensors); the remaining seven tensors retain the original total-loss gradient. Synthetic no-conflict/conflict projections, finite gradients, Encoder decomposition, non-Encoder equality, global clipping, and one-batch forward/backward smoke all passed on an independent model copy. No formal optimizer update occurred during preflight.

The historical step100 checkpoint has no RNG snapshot. The explicit Pair schedule is exact and the model has no stochastic layers, but this is a controlled continuation rather than bitwise restoration. No test data, GPU, B2 treatment data, or 3DGS is used.
