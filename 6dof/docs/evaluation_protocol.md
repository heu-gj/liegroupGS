# 6DOF-1 evaluation protocol

This is a controlled-noisy-initialization 6DOF pose-correction pilot, not an unknown-pose or pose-free reconstruction experiment.

One Replica office_0 scene is captured into 20 complete independent shortest-path trajectories, 15 frames each. The seeded trajectory assignment gives 14/3/3 train/validation/test trajectories (210/45/45 images). Entire trajectories are assigned together. The audit checks disjoint trajectories and image hashes and reports cross-split near duplicates below 5 cm and 5 degrees. Same-scene routes may observe the same surfaces; this is intentional scene-reconstruction overlap rather than random adjacent-frame splitting.

E0 uses frozen GT training cameras. E1 uses frozen noisy cameras. E2 starts from exactly the E1 cameras and jointly optimizes Gaussians and right-local SE(3) increments after 600 warmup iterations. All three use the same 24,000 Gaussian initialization, seed, training frame schedule, Gaussian parameter groups, learning rates, photometric objective, 3,000 steps, and validation schedule. Appearance is RGB/degree-0 and Gaussian count stays fixed; this is a minimal gsplat baseline with no densification.

The common Gaussian initialization backprojects *training* depth using the same noisy E1 camera transforms and training RGB. It does not use test/validation depth, pose, or RGB. Depth is used only for initialization, with no depth loss. The setup must be described as RGB-D-initialized, not RGB-only. E0 deliberately receives the exact same initial Gaussians to preserve the matched initialization condition.

Noise is sampled as independent isotropic normal vectors rho and phi in se(3), then empirical RMS-rescaled per block. Rho is finally rescaled to make physical translation RMS after the SE(3) V(phi) coupling equal to 0.05 m; rotation geodesic RMS is 5 degrees. No independent Euler-angle noise is used. The six-dimensional noise samples and complete noisy cameras are saved.

Training objective: `0.8 L1 + 0.2 DSSIM`, where DSSIM is `(1-SSIM)/2`. No GT pose loss, Deep Lie loss, Pose Encoder, confidence prior or heldout pose update is used. E2 camera correction has a trust bound relative to its noisy initial pose, independent of GT. Report raw unaligned world-frame pose RMSE/MAE; scene/camera gauge drift may remain.

Every 300 steps, validation RGB and frozen GT validation cameras select the checkpoint with minimum validation photometric loss. Test cameras and RGB are read by the training runner only after all three methods finish selection. Selected checkpoint files are immutable iteration-specific files; a separate final checkpoint retains the last iteration.

Final test rendering is labelled **oracle_camera** and reports per-view and mean PSNR/SSIM/LPIPS-v0.1 VGG. The pretrained ImageNet VGG trunk and calibrated LPIPS weights are loaded from existing local files, with SHA-256 recorded. There is no download and no estimated-camera claim.

The independent 60-step engineering smoke is stored separately and supplies no formal quality conclusion. The formal single-seed pilot is stored under `pilot_seed0_v1/`. One scene/seed is insufficient to establish generalization or statistical superiority.
