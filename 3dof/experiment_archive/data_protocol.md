# Data protocol

- The archive is a single Matterport3D scene, evaluated with a planar 3DOF representation `[x, z, yaw_degree]`; it is not a full 6DOF pose dataset.
- The retained `data/processed/mp3d_dev500/split.json` has a 500-view subsample from the raw 30,000-view export. The original dev500 split is 400 train / 50 validation / 50 test. The audited Step13 protocol intersects train membership with an audited train-only manifest, yielding 268 train / 43 validation / 50 test; its test set is explicitly disjoint from the training manifest. See the retained `outputs/LiePoseGS/step13/core_v1/data_protocol.json`.
- E0/E1 pilot metrics use 400 cameras; Step13 E2/E3 uses the audited 268/43/50 subset. These are not a fully matched protocol comparison.
- E3 adds frozen Deep Lie code-consistency supervision to the E2 render objective. Step13 is noisy-GT initialization pose correction.
- E4 adds verified training-trajectory motion consistency; results show no consistent extra rendering gain over E3.
- E3 protocol v1 reports `estimated_pose`, `estimated_camera`, and a separate `oracle_camera` mode. Never merge oracle rendering with estimated-camera performance. E3 v2 and Step15E/Step16 are unknown-pose inference using an encoder/decoder trained with training pose labels; they remain supervised-prior methods, not unsupervised or pose-free.
- Step15E reports a positive paired refinement result on the fixed 50-view evaluation. Step16 confidence adaptation has mixed aggregate results and its paired comparisons against the fixed prior include zero.
