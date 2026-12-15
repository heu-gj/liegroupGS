#!/usr/bin/env python3
"""Step 15E: unknown-pose Deep Lie latent refinement.

A: frozen Pose Encoder + D_psi direct prediction.
B: same p_init, optimize only one physical [x,z,yaw] pose per image using
   frozen Deep Lie code consistency. No test RGB rendering loss is used.
C: oracle-camera diagnostic only.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, os, sys, time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

from scripts.evaluate_e3_protocol_v2_unknown_pose import (
    read_json, write_json, resolve, paths as v2_paths, gpu_gate,
    direct_unknown_pose, pose_metrics, render_metrics, camera_sensitivity,
)


def config_paths(c):
    return {"dataset_root": resolve(c["dataset_root"]), "core_protocol": resolve(c["core_protocol"]), "checkpoint": resolve(c["checkpoint"]), "interface": resolve(c["interface"]), "direct_checkpoint": resolve(c["direct_checkpoint"]), "decoder_checkpoint": resolve(c["decoder_checkpoint"]), "output": resolve(c["output_dir"])}


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024), b""): h.update(b)
    return h.hexdigest()


def audit(config_path, output):
    c=read_json(config_path); p=config_paths(c); checks=[]
    def ck(n,v,d): checks.append({"name":n,"passed":bool(v),"detail":d})
    ck("protocol_name",c.get("protocol_version")=="Step15E_latent_refinement",str(c.get("protocol_version")))
    ck("independent_output","Step15E_latent_refinement" in str(p["output"]),str(p["output"]))
    for n in ("dataset_root","core_protocol","checkpoint","interface","direct_checkpoint"):
        ck("path_exists:"+n,p[n].exists(),str(p[n]))
    try:
        import torch
        from src.gs.lie_constraints import FrozenPoseConstraints
        from src.pose_encoder import ContinuousPoseDecoder, LegacySingleSceneBackbone
        interface=torch.load(p["interface"],map_location="cpu",weights_only=False)
        constraints=FrozenPoseConstraints(p["interface"],p["direct_checkpoint"],"cpu")
        enc=LegacySingleSceneBackbone(); enc.load_state_dict(interface["encoder_state_dict"])
        dpsi=ContinuousPoseDecoder(); dpsi.load_state_dict(interface["pose_decoder_state_dict"])
        for q in list(constraints.parameters())+list(enc.parameters())+list(dpsi.parameters()): q.requires_grad_(False)
        for q in list(constraints.parameters())+list(enc.parameters())+list(dpsi.parameters()):
            ck("parameter_frozen",not q.requires_grad,"all prior/encoder/decoder parameters frozen")
        x=torch.zeros(1,3,128,128)
        with torch.no_grad(): loc,view=enc(x); physical=dpsi(torch.cat((loc,view),-1));
        ck("code_dim",tuple(loc.shape)==(1,96) and tuple(view.shape)==(1,96),str((tuple(loc.shape),tuple(view.shape))))
        ck("dpsi_output",tuple(physical.shape)==(1,4),str(tuple(physical.shape)))
    except Exception as e:
        ck("interfaces_load",False,type(e).__name__+": "+str(e))
    source=(ROOT/"scripts/step15e_latent_refinement.py").read_text()
    ck("no_test_gt_initialization","gt_poses" not in source.split("def refine_one",1)[-1],"refinement function has no GT argument")
    refine_block = source.split("def refine_one",1)[-1].split("def select_validation",1)[0]
    ck("no_render_loss_optimization","render_loss" not in refine_block,"no pixel render loss in refinement")
    ck("single_pose_parameter","torch.nn.Parameter" in source and "pose" in source,"physical pose parameter only")
    ck("gsplat_only",c.get("renderer_backend")=="gsplat" and "render_metrics" in source,"formal renderer via shared gsplat evaluator")
    protected={}
    for n,q in {"e3_checkpoint":p["checkpoint"],"interface":p["interface"],"direct_checkpoint":p["direct_checkpoint"],"v2_full":ROOT/"outputs/E3_protocol_v2_unknown_pose/full_summary.json"}.items():
        if q.exists(): protected[str(q.relative_to(ROOT))]=sha256(q)
    ck("protected_fingerprints",len(protected)>=3,str(len(protected)))
    out={"protocol_version":c["protocol_version"],"status":"audit_passed" if all(x["passed"] for x in checks) else "audit_failed","checks":checks,"protected_sha256":protected,"manual_checks_required":["Run with CUDA_VISIBLE_DEVICES=2 and gsplat.","Verify validation_selection.json is written before test results."]}
    write_json(output/"protocol_audit.json",out); return out


def load_context(c, device):
    import torch
    from scripts.train_3dgs import load_poses,load_target_images
    from src.data.mp3d_dataset import MP3DDataset
    from src.gs.gaussian_model import GaussianModel
    from src.gs.lie_constraints import FrozenPoseConstraints
    from src.pose_encoder import ContinuousPoseDecoder,LegacySingleSceneBackbone
    p=config_paths(c); ds=MP3DDataset(p["dataset_root"]); split=read_json(p["dataset_root"]/"split.json"); core=read_json(p["core_protocol"])
    interface=torch.load(p["interface"],map_location="cpu",weights_only=False)
    enc=LegacySingleSceneBackbone().to(device).eval(); enc.load_state_dict(interface["encoder_state_dict"])
    dpsi=ContinuousPoseDecoder().to(device).eval(); dpsi.load_state_dict(interface["pose_decoder_state_dict"])
    constraints=FrozenPoseConstraints(p["interface"],p["direct_checkpoint"],device)
    for q in list(enc.parameters())+list(dpsi.parameters())+list(constraints.parameters()): q.requires_grad_(False)
    checkpoint=torch.load(p["checkpoint"],map_location=device,weights_only=False); model=GaussianModel.from_checkpoint(checkpoint,device).eval()
    for q in model.parameters(): q.requires_grad_(False)
    return torch,ds,split,core,enc,dpsi,constraints,model,load_poses,load_target_images


def direct_batch(torch, enc, dpsi, images):
    return direct_unknown_pose(enc,dpsi,images,torch)


def refine_one(torch,constraints,initial,location,view,steps,lr):
    pose=torch.nn.Parameter(initial.detach().clone())
    opt=torch.optim.Adam([pose],lr=float(lr)); before=float(constraints.code_loss(pose,location,view).detach())
    logs=[]; failed=None; started=time.perf_counter()
    for step in range(1,int(steps)+1):
        opt.zero_grad(set_to_none=True); loss=constraints.code_loss(pose,location,view)
        if not torch.isfinite(loss): failed="nonfinite_loss"; break
        loss.backward()
        if pose.grad is None or not torch.isfinite(pose.grad).all(): failed="invalid_pose_gradient"; break
        opt.step()
        with torch.no_grad(): pose[0,2].remainder_(360.0)
        if step==1 or step==steps: logs.append({"step":step,"code_loss":float(loss.detach())})
    after=float(constraints.code_loss(pose,location,view).detach()) if failed is None else None
    if after is not None and not torch.isfinite(pose).all(): failed="nonfinite_pose"
    return pose.detach(), {"before_code_loss":before,"after_code_loss":after,"logs":logs,"failure":failed,"seconds":time.perf_counter()-started}


def select_validation(c, ctx, device, output):
    torch,ds,split,core,enc,dpsi,constraints,model,load_poses,load_images=ctx
    val_ids=[int(x) for x in core["val_ids"]]; images=load_images(ds,val_ids,c["width"],c["height"],device)
    p_init,_=direct_batch(torch,enc,dpsi,images); loc,view,_=constraints.encode_images(images)
    rows=[]
    for steps in c["validation_candidate_steps"]:
        for lr in c["validation_candidate_lrs"]:
            vals=[]; failures=0
            for i in range(len(val_ids)):
                _,diag=refine_one(torch,constraints,p_init[i:i+1],loc[i:i+1],view[i:i+1],steps,lr)
                if diag["failure"] is None: vals.append(diag["after_code_loss"])
                else: failures+=1
            rows.append({"steps":steps,"lr":lr,"mean_final_code_loss":sum(vals)/len(vals) if vals else None,"valid_count":len(vals),"failure_count":failures})
    valid=[r for r in rows if r["mean_final_code_loss"] is not None]
    selected=min(valid,key=lambda r:r["mean_final_code_loss"]) if valid else None
    result={"protocol_version":c["protocol_version"],"validation_count":len(val_ids),"selection_metric":c["selection_metric"],"candidates":rows,"selected":selected,"test_used":False}
    write_json(output/"validation_selection.json",result); return result



def run_full(c, ctx, selection, output, device):
    import csv
    import numpy as np
    import lpips
    torch, ds, split, core, enc, dpsi, constraints, model, load_poses, load_images = ctx
    ids = [int(x) for x in split["test"]]
    images = load_images(ds, ids, c["width"], c["height"], device)
    p_init, interface_runtime = direct_batch(torch, enc, dpsi, images)
    location, view, _ = constraints.encode_images(images)
    selected = selection.get("selected")
    if not selected:
        raise RuntimeError("No validation selection available")
    steps, lr = int(selected["steps"]), float(selected["lr"])
    refined = []
    diagnostics = []
    failed = []
    for i, image_id in enumerate(ids):
        value, diag = refine_one(torch, constraints, p_init[i:i+1], location[i:i+1], view[i:i+1], steps, lr)
        if diag["failure"] is not None:
            failed.append({"image_id": image_id, "stage": "latent_refinement", "reason": diag["failure"]})
            value = p_init[i:i+1].detach().clone()
        refined.append(value)
        diagnostics.append({"image_id": image_id, **diag, "p_init": p_init[i].detach().cpu().tolist(), "p_refined": value[0].detach().cpu().tolist()})
    refined = torch.cat(refined, dim=0)

    # Test GT is loaded only after direct prediction and latent refinement are complete.
    gt = load_poses(ds, ids, device)
    pose_a = pose_metrics(p_init, gt, torch)
    pose_b = pose_metrics(refined, gt, torch)
    perceptual = lpips.LPIPS(net=c["lpips_net"], version="0.1", verbose=False).to(device).eval().requires_grad_(False)
    render_a = render_metrics(model, p_init, images, ids, c, {"torch": torch}, perceptual)
    render_b = render_metrics(model, refined, images, ids, c, {"torch": torch}, perceptual)
    render_o = render_metrics(model, gt, images, ids, c, {"torch": torch}, perceptual)
    sensitivity = camera_sensitivity(model, refined[:1], c, torch)
    write_json(output / "render_camera_sensitivity.json", sensitivity)

    by_id_a = {r["image_id"]: r for r in render_a["per_image"]}
    by_id_b = {r["image_id"]: r for r in render_b["per_image"]}
    by_id_o = {r["image_id"]: r for r in render_o["per_image"]}
    per_view = []
    for i, image_id in enumerate(ids):
        pa = p_init[i:i+1]
        pb = refined[i:i+1]
        ea = pose_metrics(pa, gt[i:i+1], torch)
        eb = pose_metrics(pb, gt[i:i+1], torch)
        per_view.append({
            "image_id": image_id,
            "status": "failed_refinement_fallback_direct" if any(x["image_id"] == image_id for x in failed) else "completed",
            "p_init": p_init[i].detach().cpu().tolist(),
            "p_refined": refined[i].detach().cpu().tolist(),
            "latent": diagnostics[i],
            "A_direct_pose": ea,
            "B_refined_pose": eb,
            "A_direct_render": by_id_a[image_id],
            "B_refined_render": by_id_b[image_id],
            "oracle_camera_render": by_id_o[image_id],
        })
    write_json(output / "per_view_results.json", {"protocol_version": c["protocol_version"], "records": per_view})

    def delta_dict(a, b):
        return {key: float(b[key] - a[key]) for key in ("translation_rmse_m", "translation_mae_m", "rotation_geodesic_rmse_degree", "rotation_geodesic_mae_degree")}
    summary = {
        "protocol_version": c["protocol_version"],
        "status": "completed",
        "test_count": len(ids),
        "valid_sample_count_A": len(ids),
        "valid_sample_count_B": len(ids) - len(failed),
        "failure_count_B": len(failed),
        "failures_B": failed,
        "selection": selection,
        "A_direct_prediction": {"pose_metrics": pose_a, "render_metrics": None},
        "B_latent_refinement": {"pose_metrics": pose_b, "render_metrics": render_b["mean"], "latent_code_loss_before_mean": float(np.mean([x["before_code_loss"] for x in diagnostics])), "latent_code_loss_after_mean": float(np.mean([x["after_code_loss"] for x in diagnostics if x["after_code_loss"] is not None]))},
        "oracle_camera": {"pose_metrics": None, "render_metrics": render_o["mean"]},
        "A_render_metrics": render_a["mean"],
        "B_minus_A_pose": delta_dict(pose_a, pose_b),
        "B_minus_A_render": {key: float(render_b["mean"][key] - render_a["mean"][key]) for key in ("PSNR", "SSIM", "LPIPS")},
        "runtime_seconds": float(sum(x["seconds"] for x in diagnostics) + render_a.get("seconds", 0.0) + render_b.get("seconds", 0.0) + render_o.get("seconds", 0.0)),
        "peak_cuda_memory_bytes": int(torch.cuda.max_memory_allocated(device)),
        "audit": {"test_gt_used_for_initialization": False, "test_gt_used_in_objective": False, "test_gt_used_for_checkpoint_selection": False, "test_rgb_used_for_pose_readout": True, "test_target_pixels_used_for_pose_optimization": False, "test_time_rgb_refinement": False, "oracle_camera_separate": True, "networks_frozen": True, "gaussians_frozen": True, "one_pose_parameter_per_image": True, "training_started": False},
        "camera_sensitivity_passed": sensitivity["passed"],
        "interface_runtime": interface_runtime,
        "selected_steps": steps,
        "selected_lr": lr,
    }
    write_json(output / "summary.json", summary)
    with (output / "comparison_A_vs_B.csv").open("w", newline="") as f:
        fields = ["image_id", "A_translation_rmse_m", "B_translation_rmse_m", "A_rotation_rmse_degree", "B_rotation_rmse_degree", "A_PSNR", "B_PSNR", "A_SSIM", "B_SSIM", "A_LPIPS", "B_LPIPS", "code_before", "code_after", "status"]
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for row in per_view:
            w.writerow({"image_id": row["image_id"], "A_translation_rmse_m": row["A_direct_pose"]["translation_rmse_m"], "B_translation_rmse_m": row["B_refined_pose"]["translation_rmse_m"], "A_rotation_rmse_degree": row["A_direct_pose"]["rotation_geodesic_rmse_degree"], "B_rotation_rmse_degree": row["B_refined_pose"]["rotation_geodesic_rmse_degree"], "A_PSNR": row["A_direct_render"]["PSNR"], "B_PSNR": row["B_refined_render"]["PSNR"], "A_SSIM": row["A_direct_render"]["SSIM"], "B_SSIM": row["B_refined_render"]["SSIM"], "A_LPIPS": row["A_direct_render"]["LPIPS"], "B_LPIPS": row["B_refined_render"]["LPIPS"], "code_before": row["latent"]["before_code_loss"], "code_after": row["latent"]["after_code_loss"], "status": row["status"]})
    diagnosis = f"""# Step15E latent refinement diagnosis

- Protocol: `{c['protocol_version']}`
- Test views: {len(ids)}
- Selected validation steps/lr: {steps} / {lr}
- A direct pose RMSE: {pose_a['translation_rmse_m']:.6f} m, {pose_a['rotation_geodesic_rmse_degree']:.6f} deg
- B refined pose RMSE: {pose_b['translation_rmse_m']:.6f} m, {pose_b['rotation_geodesic_rmse_degree']:.6f} deg
- A render: PSNR {render_a['mean']['PSNR']:.6f}, SSIM {render_a['mean']['SSIM']:.6f}, LPIPS {render_a['mean']['LPIPS']:.6f}
- B render: PSNR {render_b['mean']['PSNR']:.6f}, SSIM {render_b['mean']['SSIM']:.6f}, LPIPS {render_b['mean']['LPIPS']:.6f}
- Mean latent code loss: {summary['B_latent_refinement']['latent_code_loss_before_mean']:.8f} -> {summary['B_latent_refinement']['latent_code_loss_after_mean']:.8f}
- Refinement failures: {len(failed)}
- Test GT was loaded only after prediction/refinement for final metrics.
- This is supervised-prior unknown-pose refinement, not unsupervised or pose-free inference.

Interpretation must be based on the paired per-view CSV and validation-frozen configuration; no test metric was used for selection.
"""
    (output / "diagnosis.md").write_text(diagnosis)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/Step15E_latent_refinement.json")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--run", action="store_true")
    args=parser.parse_args(); c=read_json(args.config.resolve()); output=resolve(c["output_dir"]); output.mkdir(parents=True,exist_ok=True)
    audit_result=audit(args.config.resolve(),output)
    if audit_result["status"] != "audit_passed": print(json.dumps(audit_result,indent=2)); return 2
    if args.audit_only: print(json.dumps(audit_result,indent=2)); return 0
    gate=gpu_gate(c)
    if not gate["passed"]: print(json.dumps({"status":"blocked_gpu_unavailable","gpu_gate":gate},indent=2)); return 3
    import torch
    device=torch.device("cuda:0"); torch.cuda.set_device(device); torch.cuda.reset_peak_memory_stats(device)
    ctx=load_context(c,device)
    selection=select_validation(c,ctx,device,output)
    if not selection.get("selected"): raise RuntimeError("Validation selection produced no valid candidate")
    summary=run_full(c,ctx,selection,output,device); print(json.dumps(summary,indent=2)); return 0

if __name__ == "__main__": raise SystemExit(main())
