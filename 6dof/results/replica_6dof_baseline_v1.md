# 6DOF-1 Replica + SE(3) + PO-3DGS baseline

Completed on 2026-11-10 (Asia/Singapore). Formal single-scene, single-seed pilot; engineering smoke results are stored separately and are not used as the experimental conclusion.

## Data and source

Existing official-format Replica assets were read from `/shares/zhangqun/Camera_pose_representation/replica_dataset`; no dataset was downloaded. Habitat-Sim 0.3.3 generated **office_0, 300 RGB/depth frames in 20 independent trajectories**, at 160x120, horizontal FoV 80 degrees. Split by complete trajectories: 14/3/3, giving **210/45/45 train/validation/test**. Capture seed is 0. The accepted v2 capture is in `data/processed/replica_office0_6dof_v2`. The initial v1 capture failed coordinate/clearance audit and is retained, excluded from training.

Translation world ranges: x [-0.5602, 1.7082] m, y [0.1743, 0.6820] m, z [-1.0023, 2.4531] m. Capture rotations: roll [-14.000, 13.997] degrees; pitch [-18.996, 19.000] degrees; yaw [-172.063, 169.009] degrees. Euler quantities describe capture distribution only, never the optimization state.

Adjacent-frame translation mean 0.1248 m and geodesic rotation mean 2.687 degrees. Depth-consistent overlap mean 88.95%, minimum 65.37%. All 300 accepted positions pass the independent six-direction depth-clearance check. No shared trajectories, duplicate RGB hashes or cross-split cameras within 5cm/5deg were found. Same-scene views intentionally share surfaces. Finite-FoV sensor checks do not establish exhaustive physical collision-volume safety.

## Geometry and renderer

Canonical world +Y up; OpenCV camera +X right, +Y down, +Z forward; full 4x4 T_c2w, T_w2c=inverse(T_c2w). Replica Ptex render world and supplied navmesh have an installed coordinate mismatch: capture applies a recorded Rx(+90deg) world registration, then converts OpenGL camera axes by diag(1,-1,-1,1). The registration is checked using image previews and depth reprojection, not only matrix roundtrips.

Core optimizer state is xi=[rho,phi] in se(3), metres/radians. Retraction is **T_new=T_current@Exp(xi)**, right-local camera increments. No Euler optimization or planar-height assumption is used. The matrix-Exp reference error is 5.55e-16; zero/small-angle/pi roundtrips, inverse, relative pose, orthogonality, determinant, autograd and CPU/GPU checks passed. Exact pi uses the principal Log branch; a globally smooth Log at its branch cut is not claimed.

Actual gsplat 1.4.0 CUDA synthetic tests passed for all six DOFs. Relative finite-difference gradient errors range from 0.003% to 6.374%. Known OpenCV projections, translation-induced image directions, off-axis Gaussian centroid, positive-Z visibility, CPU/GPU projection and checkpoint readback were checked. No CPU rasterizer is substituted for formal rendering. Checkpoint current rendering is exact on restore; next-step float32 atomic-reduction tolerance is 1e-6.

## Matched formal pilot

GPU: RTX 4090 D physical 2. PyTorch 2.2.2+cu121, gsplat 1.4.0. All methods share 24,000 initial Gaussians, RGB/degree-0 appearance, Gaussian optimizer/config, train schedule, loss and 3,000 iterations. E2 has 600 Gaussian-only warmup iterations. Gaussian count is fixed; no densification is used.

**RGB-D initialization:** the identical scene initialization backprojects training depth/RGB through the common noisy E1 cameras. No validation/test data initializes the scene. Depth is not an optimization loss. This is not an RGB-only baseline. E0 receives the exact same Gaussian initialization but frozen GT train cameras. E1 freezes the shared noisy train cameras. E2 optimizes Gaussians and all six camera DOFs under photometric loss and a bound relative to the noisy initial camera, without a GT pose loss.

Noise is isotropic Gaussian rho/phi in se(3), empirical-RMS normalized to 0.05 m physical translation / 5 degrees rotation geodesic after Exp. All xi values and initial cameras are saved. Validation-only photometric loss with fixed validation oracle cameras selects checkpoints; test data is read only after all methods freeze selection.

| Method | Selected step | Train translation RMSE / MAE (m) | Train rotation RMSE / MAE (deg) | Test oracle PSNR | SSIM | LPIPS VGG |
|---|---:|---:|---:|---:|---:|---:|
| E0 | 3000 | 0.000000 / 0.000000 | 0.000000 / 0.000000 | 24.050595 | 0.837992 | 0.349137 |
| E1 | 2700 | 0.050000 / 0.046077 | 5.000000 / 4.594680 | 23.044394 | 0.723015 | 0.525619 |
| E2 | 3000 | 0.048058 / 0.043906 | 3.856600 / 3.298618 | 23.344867 | 0.747839 | 0.489455 |

E2 correction improves translation RMSE by **3.88%**, rotation geodesic RMSE by **22.87%**, and oracle PSNR by **0.300 dB** versus E1 in this run. Translation improvement is small. All oracle rendering metrics improve over E1, while E2 remains below E0. These are raw unaligned world-frame errors; possible joint camera/scene gauge drift is not removed by aligning to GT.

LPIPS uses existing pretrained ImageNet VGG16 and LPIPS-v0.1 weights, whose paths/hashes are recorded in `pilot_seed0_v1/lpips_provenance.json`. No random-feature LPIPS is reported.

## Independent verification and reproducibility

Independent selected-checkpoint rendering reproduces PSNR/SSIM for all 45 test views. E0 and E1 cameras remain exactly frozen. E1/E2 initial camera hashes match; all three initial Gaussian/schedule/config hashes match, and accumulated E2 camera corrections respect their bounds. All formal parameters are finite and final SO(3) matrices satisfy orthogonality/determinant checks. See `validation/independent_pilot_verification.json`.

**3DOF protection:** all 33,552 regular files have identical pre/post SHA-256 and unchanged membership. No 3DOF algorithm, data, checkpoint or historical result was edited. All new files and caches reside under 6dof.

Files: config `configs/replica_6dof_baseline.yaml`; accepted dataset manifest `data/manifests/replica_office0_6dof_v2.json`; complete per-view outputs/checkpoints `outputs/replica_6dof_baseline_v1/pilot_seed0_v1/`; engineering checks `outputs/replica_6dof_baseline_v1/validation/`; CSV `results/replica_6dof_baseline_v1.csv`. Source hashes, frozen configs, initialization, noise, optimizer/RNG states and frame schedule hashes are saved. Source scripts added after training are separate verification/report tools; training source provenance remains frozen in the run directory.

## Decision

The full-SE(3), dataset and differentiable-rendering engineering baseline is ready for follow-up research. This one scene/seed supports only a preliminary correction result, with weak translation improvement. Before attributing benefit to 6DOF Deep Lie, establish baseline stability with a few additional seeds and a second scene under the frozen protocol, and examine translation/gauge sensitivity. Large multi-scene training is not justified yet. No Deep Lie, Pose Encoder, unknown-pose evaluation or confidence-adaptive training was performed. Unknown-pose/estimated-camera reconstruction remains unimplemented.

Reproduction commands and caveats are in `docs/reproduction.md`, coordinate details in `docs/coordinate_conventions.md`, and the evaluation contract in `docs/evaluation_protocol.md`.
