#!/usr/bin/env python3
"""Build final traceable report and standard static scientific figures."""
import json,sys,csv,math,os,datetime
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from common import ROOT,read_config,write_json,sha

def main():
 cfg=read_config();base=ROOT/cfg['output_dir'];pilot=base/'pilot_seed0_v1';d=json.loads((pilot/'summary.json').read_text());audit=json.loads((base/'validation/dataset_audit.json').read_text());verify=json.loads((base/'validation/independent_pilot_verification.json').read_text());renderer=json.loads((base/'validation/renderer.json').read_text());maths=json.loads((base/'validation/se3.json').read_text())
 assert all(x['passed'] for x in [d,audit,verify,renderer,maths])
 rows=[]
 for m,r in d['methods'].items():
  pose=r['selected_pose_errors'];render=r['oracle_camera'];rows.append({'method':m,'selected_step':r['selected_step'],'train_translation_RMSE_m':pose['translation_rmse_m'],'train_translation_MAE_m':pose['translation_mae_m'],'train_rotation_geodesic_RMSE_deg':pose['rotation_geodesic_rmse_deg'],'train_rotation_geodesic_MAE_deg':pose['rotation_geodesic_mae_deg'],'oracle_camera_PSNR_dB':render['PSNR'],'oracle_camera_SSIM':render['SSIM'],'oracle_camera_LPIPS_VGG':render['LPIPS'],'checkpoint':r['checkpoint'],'checkpoint_SHA256':r['checkpoint_sha256']})
 resultcsv=ROOT/'results/replica_6dof_baseline_v1.csv'
 with resultcsv.open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 e1=d['methods']['E1'];e2=d['methods']['E2'];tr=(1-e2['selected_pose_errors']['translation_rmse_m']/e1['selected_pose_errors']['translation_rmse_m'])*100;rr=(1-e2['selected_pose_errors']['rotation_geodesic_rmse_deg']/5)*100
 delta_psnr=e2['oracle_camera']['PSNR']-e1['oracle_camera']['PSNR']
 distribution=audit['distribution'];ranges=distribution['translation_world_m'];angles=distribution['capture_rotation_deg']
 report=f'''# 6DOF-1 Replica + SE(3) + PO-3DGS baseline

Completed on 2026-11-10 (Asia/Singapore). Formal single-scene, single-seed pilot; engineering smoke results are stored separately and are not used as the experimental conclusion.

## Data and source

Existing official-format Replica assets were read from `{cfg['replica_root']}`; no dataset was downloaded. Habitat-Sim 0.3.3 generated **office_0, 300 RGB/depth frames in 20 independent trajectories**, at 160x120, horizontal FoV 80 degrees. Split by complete trajectories: 14/3/3, giving **210/45/45 train/validation/test**. Capture seed is 0. The accepted v2 capture is in `{cfg['dataset_dir']}`. The initial v1 capture failed coordinate/clearance audit and is retained, excluded from training.

Translation world ranges: x [{ranges['x']['min']:.4f}, {ranges['x']['max']:.4f}] m, y [{ranges['y']['min']:.4f}, {ranges['y']['max']:.4f}] m, z [{ranges['z']['min']:.4f}, {ranges['z']['max']:.4f}] m. Capture rotations: roll [{angles['roll']['min']:.3f}, {angles['roll']['max']:.3f}] degrees; pitch [{angles['pitch']['min']:.3f}, {angles['pitch']['max']:.3f}] degrees; yaw [{angles['yaw']['min']:.3f}, {angles['yaw']['max']:.3f}] degrees. Euler quantities describe capture distribution only, never the optimization state.

Adjacent-frame translation mean {distribution['adjacent_translation_m']['mean']:.4f} m and geodesic rotation mean {distribution['adjacent_rotation_geodesic_deg']['mean']:.3f} degrees. Depth-consistent overlap mean {distribution['adjacent_depth_overlap']['mean']:.2%}, minimum {distribution['adjacent_depth_overlap']['min']:.2%}. All 300 accepted positions pass the independent six-direction depth-clearance check. No shared trajectories, duplicate RGB hashes or cross-split cameras within 5cm/5deg were found. Same-scene views intentionally share surfaces. Finite-FoV sensor checks do not establish exhaustive physical collision-volume safety.

## Geometry and renderer

Canonical world +Y up; OpenCV camera +X right, +Y down, +Z forward; full 4x4 T_c2w, T_w2c=inverse(T_c2w). Replica Ptex render world and supplied navmesh have an installed coordinate mismatch: capture applies a recorded Rx(+90deg) world registration, then converts OpenGL camera axes by diag(1,-1,-1,1). The registration is checked using image previews and depth reprojection, not only matrix roundtrips.

Core optimizer state is xi=[rho,phi] in se(3), metres/radians. Retraction is **T_new=T_current@Exp(xi)**, right-local camera increments. No Euler optimization or planar-height assumption is used. The matrix-Exp reference error is {maths['checks']['matrix_exp_reference_max']:.3g}; zero/small-angle/pi roundtrips, inverse, relative pose, orthogonality, determinant, autograd and CPU/GPU checks passed. Exact pi uses the principal Log branch; a globally smooth Log at its branch cut is not claimed.

Actual gsplat 1.4.0 CUDA synthetic tests passed for all six DOFs. Relative finite-difference gradient errors range from {min(r['relative_error'] for r in renderer['six_dof']):.3%} to {max(r['relative_error'] for r in renderer['six_dof']):.3%}. Known OpenCV projections, translation-induced image directions, off-axis Gaussian centroid, positive-Z visibility, CPU/GPU projection and checkpoint readback were checked. No CPU rasterizer is substituted for formal rendering. Checkpoint current rendering is exact on restore; next-step float32 atomic-reduction tolerance is 1e-6.

## Matched formal pilot

GPU: RTX 4090 D physical 2. PyTorch 2.2.2+cu121, gsplat 1.4.0. All methods share 24,000 initial Gaussians, RGB/degree-0 appearance, Gaussian optimizer/config, train schedule, loss and 3,000 iterations. E2 has 600 Gaussian-only warmup iterations. Gaussian count is fixed; no densification is used.

**RGB-D initialization:** the identical scene initialization backprojects training depth/RGB through the common noisy E1 cameras. No validation/test data initializes the scene. Depth is not an optimization loss. This is not an RGB-only baseline. E0 receives the exact same Gaussian initialization but frozen GT train cameras. E1 freezes the shared noisy train cameras. E2 optimizes Gaussians and all six camera DOFs under photometric loss and a bound relative to the noisy initial camera, without a GT pose loss.

Noise is isotropic Gaussian rho/phi in se(3), empirical-RMS normalized to 0.05 m physical translation / 5 degrees rotation geodesic after Exp. All xi values and initial cameras are saved. Validation-only photometric loss with fixed validation oracle cameras selects checkpoints; test data is read only after all methods freeze selection.

| Method | Selected step | Train translation RMSE / MAE (m) | Train rotation RMSE / MAE (deg) | Test oracle PSNR | SSIM | LPIPS VGG |
|---|---:|---:|---:|---:|---:|---:|
'''
 for r in rows:report+=f"| {r['method']} | {r['selected_step']} | {r['train_translation_RMSE_m']:.6f} / {r['train_translation_MAE_m']:.6f} | {r['train_rotation_geodesic_RMSE_deg']:.6f} / {r['train_rotation_geodesic_MAE_deg']:.6f} | {r['oracle_camera_PSNR_dB']:.6f} | {r['oracle_camera_SSIM']:.6f} | {r['oracle_camera_LPIPS_VGG']:.6f} |\n"
 report+=f'''
E2 correction improves translation RMSE by **{tr:.2f}%**, rotation geodesic RMSE by **{rr:.2f}%**, and oracle PSNR by **{delta_psnr:.3f} dB** versus E1 in this run. Translation improvement is small. All oracle rendering metrics improve over E1, while E2 remains below E0. These are raw unaligned world-frame errors; possible joint camera/scene gauge drift is not removed by aligning to GT.

LPIPS uses existing pretrained ImageNet VGG16 and LPIPS-v0.1 weights, whose paths/hashes are recorded in `pilot_seed0_v1/lpips_provenance.json`. No random-feature LPIPS is reported.

## Independent verification and reproducibility

Independent selected-checkpoint rendering reproduces PSNR/SSIM for all 45 test views. E0 and E1 cameras remain exactly frozen. E1/E2 initial camera hashes match; all three initial Gaussian/schedule/config hashes match, and accumulated E2 camera corrections respect their bounds. All formal parameters are finite and final SO(3) matrices satisfy orthogonality/determinant checks. See `validation/independent_pilot_verification.json`.

**3DOF protection:** all {verify['3dof_regular_files_before']:,} regular files have identical pre/post SHA-256 and unchanged membership. No 3DOF algorithm, data, checkpoint or historical result was edited. All new files and caches reside under 6dof.

Files: config `configs/replica_6dof_baseline.yaml`; accepted dataset manifest `data/manifests/replica_office0_6dof_v2.json`; complete per-view outputs/checkpoints `{cfg['output_dir']}/pilot_seed0_v1/`; engineering checks `{cfg['output_dir']}/validation/`; CSV `results/replica_6dof_baseline_v1.csv`. Source hashes, frozen configs, initialization, noise, optimizer/RNG states and frame schedule hashes are saved. Source scripts added after training are separate verification/report tools; training source provenance remains frozen in the run directory.

## Decision

The full-SE(3), dataset and differentiable-rendering engineering baseline is ready for follow-up research. This one scene/seed supports only a preliminary correction result, with weak translation improvement. Before attributing benefit to 6DOF Deep Lie, establish baseline stability with a few additional seeds and a second scene under the frozen protocol, and examine translation/gauge sensitivity. Large multi-scene training is not justified yet. No Deep Lie, Pose Encoder, unknown-pose evaluation or confidence-adaptive training was performed. Unknown-pose/estimated-camera reconstruction remains unimplemented.

Reproduction commands and caveats are in `docs/reproduction.md`, coordinate details in `docs/coordinate_conventions.md`, and the evaluation contract in `docs/evaluation_protocol.md`.
'''
 (ROOT/'results/replica_6dof_baseline_v1.md').write_text(report)
 (ROOT/'README.md').write_text('''# LiePoseGS 6DOF workspace

6DOF-1 establishes a complete SE(3) camera and gsplat PO-3DGS pilot on one Replica office_0 scene. All code, generated data, caches and results are independent of the frozen `../3dof/` archive.

- [Formal results](results/replica_6dof_baseline_v1.md)
- [Result CSV](results/replica_6dof_baseline_v1.csv)
- [Configuration](configs/replica_6dof_baseline.yaml)
- [Coordinate conventions](docs/coordinate_conventions.md)
- [Evaluation protocol](docs/evaluation_protocol.md)
- [Reproduction](docs/reproduction.md)

Accepted capture: 300 RGB-D frames / 20 trajectories, split 210/45/45. Camera pose is complete 3D translation plus SO(3); optimization uses six-dimensional right-local Lie increments and full 4x4 transforms. `[x,z,yaw]` is not used.

The formal single-seed E0/E1/E2 pilot uses matched shared RGB-D Gaussian initialization and reports separate training-camera correction and oracle-camera test rendering. It does not solve unknown-pose reconstruction. The first capture is retained as rejected coordinate/clearance evidence; training uses the validated v2 dataset.

No 6DOF Deep Lie, Pose Encoder or confidence-adaptive model has been trained. Future module reuse must respect the full-SE(3) convention and a fresh dataset/model validation contract.
''')
 raw=Path(cfg['replica_root'])/cfg['scene'];assets=[raw/'mesh.ply',raw/'habitat/mesh_semantic.navmesh',ROOT/cfg['stage_config'],ROOT/cfg['scene_dataset_config']]
 write_json(ROOT/'data/raw/replica_source.json',{'read_only_external_root':cfg['replica_root'],'scene':cfg['scene'],'assets':{str(p):sha(p) for p in assets},'downloaded':False,'upstream_assets_modified':False,'registration':'Rx(+90deg) canonical-navmesh world to actual Habitat Ptex render world'})
 # Static publication-style local figures; no browser dependency.
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 figures=ROOT/'figures/replica_6dof_baseline_v1';figures.mkdir(exist_ok=False)
 fig,axes=plt.subplots(1,3,figsize=(11,3.2))
 for ax,key,title in zip(axes,['PSNR','SSIM','LPIPS'],['Oracle-camera PSNR (dB)','Oracle-camera SSIM','Oracle-camera LPIPS (lower better)']):
  ax.bar(list(d['methods']),[r['oracle_camera'][key] for r in d['methods'].values()],color=['#3f7f93','#d89952','#4e9b69']);ax.set_title(title);ax.grid(axis='y',alpha=.2)
 fig.suptitle('Replica office_0 — formal single-seed pilot');fig.tight_layout();fig.savefig(figures/'oracle_camera_metrics.png',dpi=180);plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(8,3.3))
 for ax,key,title in zip(axes,['translation_rmse_m','rotation_geodesic_rmse_deg'],['Training camera translation RMSE (m)','Training camera rotation RMSE (deg)']):
  ax.bar(['Initial noisy','E2 corrected'],[e1['selected_pose_errors'][key],e2['selected_pose_errors'][key]],color=['#d89952','#4e9b69']);ax.set_title(title);ax.grid(axis='y',alpha=.2)
 fig.tight_layout();fig.savefig(figures/'pose_correction.png',dpi=180);plt.close(fig)
 fig,ax=plt.subplots(figsize=(7,3.3))
 for method in d['methods']:
  logs=[json.loads(l) for l in (pilot/method/'train.jsonl').read_text().splitlines()];ax.plot([r['step'] for r in logs],[r['loss'] for r in logs],label=method,alpha=.8)
 ax.set(xlabel='iteration',ylabel='sampled train photometric loss',title='Matched 3,000-step pilot; noisy per-frame train loss');ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(figures/'training_losses.png',dpi=180);plt.close(fig)
 write_json(base/'completion.json',{'date':'2026-11-10','timezone':'Asia/Singapore','engineering_checks_passed':True,'formal_pilot_passed':True,'independent_verification_passed':True,'3dof_unchanged':True,'results':str((ROOT/'results/replica_6dof_baseline_v1.md').relative_to(ROOT)),'formal_scene_count':1,'formal_seed_count':1,'accepted_image_count':300,'rejected_capture_image_count':300,'test_camera_protocol':'oracle_camera','E2_vs_E1_translation_RMSE_reduction_pct':tr,'E2_vs_E1_rotation_RMSE_reduction_pct':rr,'E2_vs_E1_oracle_PSNR_gain_dB':delta_psnr,'expand_to_large_multiscene':False,'Deep_Lie_trained':False,'Pose_Encoder_trained':False,'confidence_adaptive_trained':False})
 print('REPORT',ROOT/'results/replica_6dof_baseline_v1.md',flush=True)
if __name__=='__main__':main()
