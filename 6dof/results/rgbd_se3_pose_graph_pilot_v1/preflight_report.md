# Step5A preflight

- Status: **PASS**
- Dataset: Replica office_0 v2, transforms SHA-256 `c9c73779728903c986a9e92fdb186e96f86fd1da9e841896edb7fac030bbfb7d` matches the manifest.
- Used data: train 210 frames / 14 trajectories; validation 45 / 3. Test files and test GT are excluded from the estimator input.
- RGB-D integrity: all 510 train/validation RGB and depth files match their recorded SHA-256.
- Coordinates: project `T_c2w`, right-local `T @ Exp(xi)`, and `Z_ij=inverse(T_i)@T_j` tests passed.
- Dependencies: OpenCV/SciPy available in `py310`; Open3D unavailable, so the frozen protocol is PnP-only.
- Edge policy: ORB mutual ratio matching, PnP-RANSAC, fixed thresholds, uniform weights; no GT selection or weighting.
- Execution: CPU, two threads; no network training, GPU, 3DGS, download, or dataset regeneration.
