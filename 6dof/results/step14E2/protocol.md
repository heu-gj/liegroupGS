# Step14E-2 · office_2 / 401 · preregistered exploratory transfer

Base b032b87b5680bd8d3b06d10f58508a0f7ced3391. Full TRAIN joint VGGT-1B cache, 210 native 640×480 inputs, one attention context, E5a geometry on the 160×120 grid. The 14 ordered tracks define only the batch of the frozen U-V4 correctors. All checkpoints are the preselected 1,000-step endpoints. No adaptation, learned scale model, COLMAP or noisy GT. This is a previously supervised scene. TRAIN camera errors measure mapping inputs. VAL was seen in earlier pilots.

## Input gauges fixed before evaluation

Let S_b(T) multiply only the C2W translation by b. Let s = 2 / median(positive predicted depth). G is the unscaled joint prediction expressed relative to its first TRAIN camera. For each 15-frame path j, A = G[j,0] and X = inverse(A) @ G[j]. The frozen API f returns first-relative poses Y = X @ Exp(delta). Its D1 coordinate chart and learned weights are unchanged. Norm r(X) is the RMS Euclidean distance from the path's first centre, including frame zero.

- C0 / R0 keeps E5a exactly, S_s(G).
- C1 restores S_s(A @ f(X)). Both input and returned numbers are treated as visual coordinates for this transfer. Historical metre supervision may have induced a scale response. This is the primary migration, without assuming metric calibration.
- C2 returns S_s(A) @ f(S_s(X)). It probes the numerical scale of the input and never reapplies s.
- C3 returns S_s(A @ S_b(f(X))) with b = r(X)/r(f(X)). Only the predicted trajectory is changed. No fitted rotations, offsets or GT. A zero predicted radius fails the check.

Keep each first camera and original frame order. Use all 210 frames identically for all three U-G1/M1/D1-V4 correctors. Freeze all ten arrays and digests before reading TRAIN labels. No rank selection. Fixed diagnostic sets include trajectory 015, its first 7 and last 8 (232–239), all other 202 frames and the complete 14 tracks. RPE lags 1/2/3/5/8/10 stay inside each track. Score correspondence quality on the held-out TRAIN associations from Step14E-1.

## Reconstruction

Use a separate 3,000-step E5a-F replay and check the schedule, initialization, training curves and numerical drift before starting the main runs. Its NVS check is deferred until the global seal, to preserve the VAL embargo. Independent smoke and 602-step boundary checks are excluded from the budget.

S0 baseline. S1/2/3 use only C1 from Geometry/MLP/DeepLie and backproject the same sources in the corrected cameras. S4 duplicates S3 cameras but retains S0 Gaussians. S5 applies the E4 solver to the high-resolution joint E5a output. Use median predicted K as E4's initial shared intrinsics, refine focal, pose and depth using the historical TRAIN fit partition and preserve the independent evaluation partition. Backproject updated depth and K. Identical source indices and colors across all six. No inferred depth rescaling from local trajectory changes. Gaussian scale 1.3 z/fx in all axes. Identity quaternion and alpha 0.5.

The E5a-F cfg in the historical fit record governs all twelve runs. Same seed 401, TRAIN RGB and 3,000 image indices, 24,000 degree-zero Gaussians, 160×120, no densification or pruning. Photometric loss 0.8 L1 + 0.1 (1−SSIM). Fixed updates only Gaussians. Independent Joint restarts add right-local camera Adam from step 601, with camera zero excluded and per-pose cumulative caps 0.2 units and 20 degrees. No corrections are learned online. Save steps 100, 300, 600, 1000, 1500, 2000, 2500 and 3000, always report the last. All six Fixed precede Joint.

## Evaluation

No VAL access until all checkpoints are sealed. P0 identity, P1 first TRAIN path RMS conversion from the common E5a baseline, P2 one Umeyama fit per method and checkpoint over all 210 TRAIN centres, P2_shared the same single fit of the original E5a centres for every arm. P2_shared at 160×120 is primary. Report both resolutions including native 640×480 and all protocols. Use known cameras and E1 RGB/SSIM/VGG LPIPS, no query optimization. Keep blank and low-opacity (<0.1 mean) images. Never recalibrate or write back. P1 and both P2 protocols need offline TRAIN GT.

Compare S3 with S0/1/2/4/5, S2 with S1, and Joint with Fixed. Differences use candidate minus reference, LPIPS lower is better. Track-level wins are descriptive. No independent 45-view significance claims. Show view eight from each trajectory and the highest/lowest S3 minus S2 PSNR per track and mode under the primary endpoint protocol, label negative best cases honestly. No new stage or multi-scene runs.
