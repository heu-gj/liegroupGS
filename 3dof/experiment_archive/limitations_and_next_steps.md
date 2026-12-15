# Limitations and next steps

- Evidence is single-scene and 3DOF with planar pose `[x,z,yaw]`; it does not establish full 6DOF capability.
- Historical E0/E1 400-camera pilot runs and Step13 268/43/50 runs differ in protocol.
- E4 trajectory regularization did not establish a stable extra rendering benefit over E3.
- Step15E latent refinement is positive on the saved 50-view evaluation; more scenes and seeds are needed.
- Step16 confidence adaptation did not stably beat the fixed prior in paired comparisons.
- E3 protocol v1 estimated-camera result is poor and must remain separate from the oracle-camera diagnostic.
- This work uses supervised pose priors in encoder/decoder training; do not label it fully unsupervised or fully pose-free.
- Next research phase may implement full 6DOF in the separate `6dof/` workspace after selecting the new dataset, camera model, SO(3) representation and gradient validation.
