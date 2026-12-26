"""Paired frozen-prior Step12B training using the locked Step9 geometry."""
import argparse
from contextlib import nullcontext
import fcntl
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import time

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SCRIPTS / p) for p in ("step9_2", "step9_1")] + [str(SCRIPTS)]

import numpy as np
import torch

from common import ROOT, sha, write_json
from downstream import PairedConstraints, fit_validation_poses, observation_set, validation_report, write_log
from formal import freeze, load_data
from priors import pose_index
from run_po3dgs_6dof import atomic_save, initialize, make_lpips, noisy_cameras, run_method, state_digest
from run_step7a_deeplie_3dgs import calibration
from smoke import NAME as STEP9, RESULTS as STEP9_1, digest, pose_batches, read
from src.cameras.se3 import inverse, pose_errors
from src.gs.gaussian_model import GaussianModel
from src.se3_deeplie_v1.representation import PoseRepresentation

BASE = "6aeae08118240e8fbd5d00ee3f2cad1d837e9e53"
NAME = "step12B_d1_deeplie_3dgs_downstream_v1"
STEP12A = "step12A_deeplie_long_horizon_refinement_v1"
RESULTS = ROOT / "results" / NAME
FIGURES = ROOT / "figures" / NAME
OUTPUTS = ROOT / "outputs" / NAME
PREVIOUS = ROOT / "results" / STEP12A
STEP9_FORMAL = ROOT / "results" / STEP9 / "step9_2"
SCENES = ("office_2", "office_3", "office_4")
SEEDS = (401, 502, 603)
CELLS = [(s, k) for s in SCENES for k in SEEDS]
METHODS = ("G1", "D0", "D1")
MODES = ("physical_only", "prior_active")


def gaussian(state):
    model = GaussianModel(state["xyz"], state["color"].sigmoid(), state["log_scale"].exp())
    model.load_state_dict(state)
    return model


def priors(root, cell, train, device, hashes):
    scene, seed = cell
    part = Path(scene)/f"seed{seed}"
    train_poses=pose_index(train)["T"]
    center = train_poses[:,:3,3].mean(0)
    scale = (train_poses[:,:3,3]-center).square().sum(1).mean().sqrt()
    results, verified = {}, {}
    for label in ("D0", "D1"):
        record = read(PREVIOUS/"cells"/part/f"{label}.json")
        path = root/"6dof"/"outputs"/STEP12A/"formal"/part/f"{label}_step8000.pt"
        expected = hashes[scene,seed,label]
        if sha(path) != expected or record["checkpoints"]["8000"] != expected:
            raise ValueError(f"Prior checkpoint digest mismatch: {cell}/{label}")
        state = torch.load(path,map_location="cpu",weights_only=True)
        identity = state["identity"]
        if state["step"]!=8000 or identity!=record["checkpoint_meta"] or (identity["scene"],identity["seed"],identity["method"])!=(scene,seed,label):
            raise ValueError("Incorrect frozen Step12A prior identity")
        model = PoseRepresentation("C",center,scale)
        model.load_state_dict(state["model"],strict=True)
        if (model.latent_dim!=16 or model.parameter_counts()["total"]!=11985 or
                not torch.equal(model.normalizer.center,center) or not torch.equal(model.normalizer.scale,scale)):
            raise ValueError("Incompatible C1 model or TRAIN normalizer")
        model.to(device).eval().requires_grad_(False)
        with torch.no_grad():
            encoded=model(train_poses.to(device)).double()
            rms=float((encoded-encoded.mean(0)).norm(dim=-1).square().mean().sqrt())
        anchor = record["train_latent"]["rms"]
        if abs(rms-anchor)>3e-6:
            raise ValueError("Replayed TRAIN latent RMS differs from Step12A")
        results[label] = model, anchor
        verified[label] = dict(checkpoint_sha256=expected, scene=scene, seed=seed, step=8000,
                               latent_dim=16, parameter_counts=model.parameter_counts(), sigma=float(scale),
                               center=center.tolist(), train_latent_rms=anchor, replayed_train_latent_rms=rms,
                               model_sha256=state_digest(model.state_dict()))
    return results,verified


def setup(args, cell, entry, cfg, device):
    s,seed=cell
    datasets, tr, va, observations = entry
    train,val=datasets["train"],datasets["val"]
    part=Path(s)/f"seed{seed}"
    source = STEP9_FORMAL/part
    history = args.step9/"6dof"
    local = history/"outputs"/STEP9/"step9_2"/part
    fixed=read(source/"initialization.json")
    streams=fixed["rng_streams"]
    train_gt,val_gt=(pose_index(d)["T"].to(device) for d in (train,val))
    noisy,_=noisy_cameras(train_gt,dict(cfg,seed=streams["train_noise"]))
    val_initial,_=noisy_cameras(val_gt,dict(cfg,seed=streams["val_noise"]))
    config=dict(cfg,width=train.width,height=train.height,seed=seed,photometric_schedule_seed=streams["train_images"],
                log_every=50,record_pose_grad_norm=True,check_finite_gradients=True)
    original = local/"initial_gaussians.pt"
    if original.is_file():
        initial = torch.load(original,map_location=device,weights_only=True)
        initializer_provenance="Historical initial Gaussian snapshot"
    else:
        initial = initialize(train,noisy,dict(config,seed=streams["gaussian_init"])).state_dict()
        initializer_provenance="Step9 initialization replay with identical historical state hash"
    train_schedule=np.random.default_rng(streams["train_images"]).integers(0,len(train),size=config["iterations"])
    rng=np.random.default_rng(streams["val_images"])
    val_schedule=np.concatenate([rng.permutation(len(val)) for _ in range((300+len(val)-1)//len(val))])[:300]
    realized=dict(train_noisy_cameras=state_digest({"camera":noisy}),val_noisy_cameras=state_digest({"camera":val_initial}),
                  initial_gaussians=state_digest(initial),train_schedule=digest(train_schedule),val_schedule=digest(val_schedule),
                  train_edge_sha256=observations["train"]["sha256"],val_edge_sha256=observations["val"]["sha256"])
    if any(fixed[k]!=v for k,v in realized.items()):
        raise ValueError(f"Historical initialization, RGB-D or schedule differs: {cell}")
    weights=read(source/"calibration.json")
    if weights["initialization"]!=fixed or weights["validation_used"]:
        raise ValueError("Step9 weights do not match frozen data")
    if not np.isfinite(weights["lambda_geo"]) or weights["lambda_geo"]<=0:
        raise ValueError("Invalid historical lambda_geo")
    train_edges=observation_set(train,tr,realized["train_edge_sha256"],"Frozen Step9 TRAIN RGB-D",device)
    val_edges=observation_set(val,va,realized["val_edge_sha256"],"Frozen Step9 VAL RGB-D",device)
    return dict(train=train,val=val,gt=train_gt,val_gt=val_gt,noisy=noisy,val_initial=val_initial,initial=initial,
                images=pose_batches(train,device),val_images=pose_batches(val,device),intrinsic=torch.as_tensor(train.K,device=device),
                train_edges=train_edges,val_edges=val_edges,train_schedule=train_schedule,val_schedule=val_schedule,
                cfg=config,fixed=fixed,realized=realized,initializer_provenance=initializer_provenance,
                history=history,local=local,source=source,geo=weights["lambda_geo"],
                original_calibration_indices=[r["train_index"] for r in weights["photo_pose_gradient"]])


def verify_g1(data):
    source, local, fixed = (data[k] for k in ("source","local","fixed"))
    try:
        summary=read(source/"G1/completion.json")
        protocol=read(source/"G1/3dgs_protocol.json")
        config=read(local/"G1/config.json")
        state_path=data["history"]/summary["training"]["checkpoint"]
        estimate_path=local/"G1/val_estimated_cameras.pt"
        history_cfg={k:v for k,v in data["cfg"].items() if k not in {"log_every","record_pose_grad_norm","check_finite_gradients"}}
        checks = (
            summary["training"]["selected_step"]==3000 and summary["training"]["iterations"]==3000,
            summary["shared_initialization"]==fixed and summary["val_steps"]==300,
            protocol["initial_gaussian_digest"]==fixed["initial_gaussians"] and
                protocol["initial_cameras_sha256"]==fixed["train_noisy_cameras"] and protocol["train_schedule_sha256"]==fixed["train_schedule"],
            protocol["objective"]==PairedConstraints(data["train_edges"],data["geo"]).description(),
            protocol["steps"]==3000 and protocol["warmup"]==600 and protocol["selection"]=="fixed final step",
            all(config.get(k)==v for k,v in history_cfg.items()) and config.get("method")=="G1",
            sha(state_path)==summary["training"]["checkpoint_sha256"] and
                sha(estimate_path)==summary["local_sha256"][str(estimate_path.relative_to(data["history"]))],
        )
        if not all(checks):
            return dict(status="RETRAIN",mismatch_indices=[i for i,p in enumerate(checks) if not p])
        val_resume=torch.load(local/"G1/val_resume.pt",weights_only=True,map_location="cpu")
        identity=val_resume["identity"]
        if (identity["map"]!=summary["final_gaussian_sha256"] or identity["initial"]!=fixed["val_noisy_cameras"] or
                identity["geo_weight"]!=data["geo"] or identity["edge_sha"]!=fixed["val_edge_sha256"] or
                identity["schedule"]!=fixed["val_schedule"] or len(val_resume["log"])!=300):
            return dict(status="RETRAIN",reason="Legacy VAL identity differs")
        return dict(status="REUSED",checkpoint=str(state_path),estimate=str(estimate_path),
                    checkpoint_sha256=summary["training"]["checkpoint_sha256"],estimate_sha256=sha(estimate_path),
                    gaussian_sha256=summary["final_gaussian_sha256"])
    except (OSError,ValueError,RuntimeError,KeyError) as exc:
        return dict(status="RETRAIN",reason=str(exc))


def method_constraints(data, models, weights, label, split):
    model,rms=models.get(label,(None,None))
    return PairedConstraints(data[f"{split}_edges"],weights["lambda_geo"],model,rms,
                             weights["latent"][label]["lambda_latent"] if model is not None else 0.)


def train(data, models, receipts, weights, label, work, smoke):
    pose_constraints=method_constraints(data,models,weights,label,"train")
    cfg=dict(data["cfg"],frozen_prior_sha256=receipts.get(label,{}).get("model_sha256"),
             record_component_pose_gradients=True)
    if smoke:
        cfg.update(iterations=30,warmup=15,validation_every=30,log_every=1)
    model,replay=run_method(label,data["initial"],data["noisy"],data["gt"],data["images"],[],[],data["intrinsic"],
                            cfg,work,smoke=smoke,pose_constraints=pose_constraints,resumable=True)
    out=work/label
    logs=[json.loads(line) for line in (out/"train.jsonl").read_text().splitlines()]
    config=read(out/"protocol.json")
    final=ROOT/replay["checkpoint"]
    if sha(final)!=replay["checkpoint_sha256"] or replay["selected_step"]!=cfg["iterations"]:
        raise ValueError("Fixed final checkpoint mismatch")
    fixed=data["realized"]
    if (config["initial_gaussian_digest"]!=fixed["initial_gaussians"] or config["initial_cameras_sha256"]!=fixed["train_noisy_cameras"]
          or config["train_schedule_sha256"]!=digest(data["train_schedule"][:cfg["iterations"]]) or
          config["objective"]["edge_manifest_sha256"]!=fixed["train_edge_sha256"]):
        raise ValueError("Paired training inputs differed")
    active=[r for r in logs if r["pose_enabled"]]
    assert_frozen(models,receipts)
    checks=dict(gaussians_updated=state_digest(model.state_dict())!=fixed["initial_gaussians"],
                finite_gaussians=all(torch.isfinite(p).all().item() for p in model.parameters()),
                finite_losses=all(np.isfinite(r["loss"]) and np.isfinite(r["photometric_loss"]) for r in logs),
                finite_factors=all(np.isfinite(r["geo_loss"]) and (label=="G1" or np.isfinite(r["latent_loss"])) for r in active),
                pose_gradient=bool(active) and all(r["pose_grad_l2"]>0 for r in active),
                component_gradient=label=="G1" or all(r["latent_loss_pose_grad_l2"]>0 for r in active),
                frozen_prior=True,
                unchanged_definitions=all(("latent_loss" in r)==(label!="G1") for r in active))
    if not all(checks.values()):
        raise ValueError(f"{label} numerical acceptance: {checks}")
    return model,replay,logs,checks


def assert_frozen(models, receipts):
    for m,(prior,_) in models.items():
        if state_digest(prior.state_dict())!=receipts[m]["model_sha256"] or any(
                p.requires_grad or p.grad is not None for p in prior.parameters()):
            raise ValueError("Frozen DeepLie changed")


def val_rpe(estimated, reference, frames):
    tracks={}
    for i,f in enumerate(frames):
        tracks.setdefault(f["trajectory_id"],[]).append(i)
    rr=[]
    for track, groups in [("ALL",list(tracks.values())),*[(t,[v]) for t,v in tracks.items()]]:
        for k in (1,3,5):
            pairs=torch.tensor([(v[i],v[i+k]) for v in groups for i in range(len(v)-k)]).T
            a,b=pairs
            rr.append(dict(track=track,offset=k,pairs=pairs.shape[1],**pose_errors(
                inverse(estimated[a])@estimated[b],inverse(reference[a])@reference[b])))
    return rr


def score(data, models, verified, weights, label, model, metric, mode, rep, work, archived=None, save_examples=False):
    val_edges,initial,images,k,cfg,sched=(data[x] for x in (
        "val_edges","val_initial","val_images","intrinsic","cfg","val_schedule"))
    model.eval().requires_grad_(False)
    model_sha=state_digest(model.state_dict())
    constraint=method_constraints(data,models,weights,label,"val") if mode=="prior_active" and label!="G1" else None
    if archived:
        estimated=torch.load(archived["estimate"],map_location=initial.device,weights_only=True)
        history=torch.load(data["local"]/"G1/val_resume.pt",map_location="cpu",weights_only=True)
        val_log, elapsed=history["log"],history["seconds"]
        if not torch.equal(estimated.cpu(),history["pose"]) or model_sha!=archived["gaussian_sha256"]:
            raise ValueError("Historical G1 scoring archives disagree")
        source="Step9 physical-only 300-step pose fit"
    else:
        resume=work/f"{mode}_resume.pt"
        estimated,val_log=fit_validation_poses(model,initial,images,val_edges,weights["lambda_geo"],k,cfg,sched,
                                                resume_path=resume,pose_constraints=constraint)
        elapsed=torch.load(resume,map_location="cpu",weights_only=True)["seconds"]
        source="Step12B independent 300-step pose fit"
    if len(val_log)!=300 or [r["val_index"] for r in val_log]!=sched.tolist():
        raise ValueError("Incorrect independent VAL pose schedule")
    if any(("latent" in r)!=(constraint is not None) for r in val_log):
        raise ValueError("VAL loss differs from declared mode")
    out=rep/f"{mode}.json"
    examples=work/mode if save_examples else None
    if examples:
        examples.mkdir(exist_ok=True)
    result=validation_report(model,estimated,initial,data["val_gt"],data["val"],images,metric,k,cfg,out,example_root=examples)
    result.update(mode=mode, pose_source=source, val_steps=300, seconds=elapsed,
                  val_initial_sha256=data["fixed"]["val_noisy_cameras"], val_edge_sha256=data["fixed"]["val_edge_sha256"],
                  frozen_gaussian_sha256=model_sha, val_order_sha256=data["fixed"]["val_schedule"],
                  latent_weight=constraint.latent_weight if constraint else None,
                  geo_weight=weights["lambda_geo"], val_gt_used_in_loss=False,
                  rpe=val_rpe(estimated,data["val_gt"],data["val"].frames),
                  first_track=[dict(frame_id=f["frame_id"], noisy=initial[i,:3,3].tolist(),
                                    gt=data["val_gt"][i,:3,3].tolist(),estimate=estimated[i,:3,3].tolist())
                               for i,f in enumerate(data["val"].frames) if f["trajectory_id"]==data["val"].frames[0]["trajectory_id"]])
    if model_sha!=state_digest(model.state_dict()):
        raise ValueError("Frozen Gaussian changed during score")
    assert_frozen(models,verified)
    atomic_save(work/f"{mode}_estimated_cameras.pt",estimated.cpu())
    write_log(rep/f"{mode}_pose_log.jsonl",val_log)
    write_json(out,result)
    return dict(path=out.name,evaluation_sha256=sha(out), pose_sha256=sha(work/f"{mode}_estimated_cameras.pt"))


def cell_run(args, cell, entry, cfg, metric, device, key, hashes, smoke):
    scene,seed=cell
    part=Path(scene)/f"seed{seed}"
    work=OUTPUTS/("smoke" if smoke else "formal")/part
    report=RESULTS/("smoke" if smoke else "cells")/part
    work.mkdir(parents=True,exist_ok=True)
    report.mkdir(parents=True,exist_ok=True)
    done=report/"completion.json"
    if done.exists():
        print(f"Already complete {scene}/seed{seed}",flush=True)
        return
    data=setup(args,cell,entry,cfg,device)
    models,verified=priors(args.step12a,cell,data["train"],device,hashes)
    g1=verify_g1(data)
    if (report/"calibration.json").exists():
        weights=read(report/"calibration.json")
        if weights["initialization"]!=data["realized"] or weights["frozen_priors"]!={m:v["model_sha256"] for m,v in verified.items()}:
            raise ValueError("Locked calibration inputs have changed")
    else:
        weights=calibration(gaussian(data["initial"]),data["noisy"],data["images"],data["intrinsic"],data["cfg"],
                            data["train_edges"],models,key,schedule=data["train_schedule"])
        weights["lambda_geo_if_recalibrated"]=weights["lambda_geo"]
        weights["lambda_geo"]=data["geo"]
        weights["physical_weight_source"]="Step9 historical locked G1 weight"
        weights["actual_weighted_geo_fraction"]=weights["lambda_geo"]*weights["geo"]["l2"]/weights["photo_median_l2"]
        weights["historical_photo_camera_indices"]=data["original_calibration_indices"]
        weights["initialization"]=data["realized"]
        weights["frozen_priors"]={m:v["model_sha256"] for m,v in verified.items()}
        for v in weights["latent"].values():
            v["weighted_fraction"]=v["lambda_latent"]*v["l2"]/weights["photo_median_l2"]
        freeze(report/"calibration.json",weights)
    freeze(report/"assets.json",dict(priors=verified,initialization=data["realized"],gaussian_source=data["initializer_provenance"],G1=g1))
    completed={}
    for label in ("D0","D1") if smoke else METHODS:
        rep=report/label
        group_work=work/label
        rep.mkdir(exist_ok=True)
        group_work.mkdir(exist_ok=True)
        print(f"{'smoke' if smoke else 'formal'} {scene}/seed{seed}/{label}",flush=True)
        if label=="G1" and g1["status"]=="REUSED":
            ck=torch.load(g1["checkpoint"],map_location=device,weights_only=True)
            model=gaussian(ck["gaussians"])
            training=read(data["source"]/"G1/completion.json")["training"]
            rows=[json.loads(l) for l in (data["source"]/"G1/3dgs_train.jsonl").read_text().splitlines()]
            checks={"historical_g1_reused":True}
        else:
            model,training,rows,checks=train(data,models,verified,weights,label,work,smoke)
        write_log(rep/"training.jsonl",rows)
        scores={}
        if not smoke:
            for mode in MODES:
                archived=g1 if label=="G1" and g1["status"]=="REUSED" and mode=="physical_only" else None
                scores[mode]=score(data,models,verified,weights,label,model,metric,mode,rep,group_work,
                                   archived=archived,save_examples=seed==401)
        completed[label]=dict(training=training,checks=checks,evaluations=scores)
    result=dict(scene=scene,seed=seed,passed=True,groups=completed,phase="smoke" if smoke else "formal",gpu=torch.cuda.get_device_name(device),
                gpu_visible_index=__import__("os").environ.get("CUDA_VISIBLE_DEVICES"),test_access=False)
    freeze(done,result)
    print(f"COMPLETE {scene}/seed{seed} {result['phase']}",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--step9",type=Path,required=True)
    p.add_argument("--step12a",type=Path,required=True)
    p.add_argument("--vgg",type=Path,required=True)
    p.add_argument("--scene",choices=SCENES,default="office_2")
    p.add_argument("--seed",type=int,choices=SEEDS,default=401)
    p.add_argument("--phase",choices=("smoke","formal"),required=True)
    args=p.parse_args()
    args.step9=args.step9.resolve()
    args.step12a=args.step12a.resolve()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.set_float32_matmul_precision("highest")
    if subprocess.run(["git","merge-base","--is-ancestor",BASE,"HEAD"],cwd=ROOT).returncode:
        raise ValueError("Unexpected experiment base")
    device=torch.device("cuda:0")
    if "A100" not in torch.cuda.get_device_name(device):
        raise ValueError("Step12B expects an A100")
    s,k=args.scene,args.seed
    if args.phase=="smoke" and (s,k)!=CELLS[0]:
        p.error("Only office_2 / seed401 is the Smoke cell")
    if args.phase=="formal" and not read(RESULTS/"smoke_report.json")["passed"]:
        raise ValueError("Formal runs need paired Smoke acceptance")
    protocol=read(STEP9_1/"protocol_lock.json")
    val_protocol=read(STEP9_1/"val_pose_evaluation_protocol.json")
    if (sha(STEP9_1/"val_pose_evaluation_protocol.json")!=protocol["val_protocol_sha256"] or val_protocol["formal_steps"]!=300):
        raise ValueError("Step9 VAL protocol differs")
    cfg=protocol["downstream"]
    hashes={(r["scene"],r["seed"],r["method"]):r["sha256"] for r in read(PREVIOUS/"checkpoint_hash_audit.json")[
            "verified_continuation_checkpoints"] if r["step"]==8000}
    metric,metric_info=make_lpips(device,args.vgg) if args.phase=="formal" else (None,None)
    if args.phase=="smoke":
        freeze(RESULTS/"protocol_lock.json",dict(base=BASE,step9_lock_sha256=sha(STEP9_1/"protocol_lock.json"),
            step9_val_sha256=protocol["val_protocol_sha256"], methods=METHODS, cells=CELLS, modes=MODES, fp32=True,tf32=False,amp=False,
            validation_steps=300, checkpoint_step=3000, smoke_steps=30,warmup_smoke=15, config=cfg,
            calibration="Keep historical G1 physical lambda. Record realized ratio on first 8 distinct fixed actual TRAIN sampled cameras. "
                        "Set each frozen-prior lambda on those cameras to 10% median photo pose gradient, retaining historical "
                        "centered TRAIN latent normalization. No VAL selects any weight.",
            certification="G1 replay only when historical hashes/protocol differ; reuse physical camera fit when verified. "
                          "Prior-active G1 runs the same physical loss independently for 300 steps.",
            gradient_logging="Per-term unweighted pose L2, translation and rotation gradient norms logged every 50 training steps after warmup. "
                             "Historical reused G1 only has the original combined gradient log and original calibration terms.",
            score="VAL pose RMSE/MAE and within-trajectory RPE in original world frame. Log GT camera and estimated camera rendering separately.",
            decision_rule=dict(pose_joint_win="Both RMSEs lower",render_joint_win="At least two of PSNR/SSIM/LPIPS improve",
                stable="Five or more cells jointly win pose and rendering, with positive paired mean of both pose RMSEs, "
                       "at least two positive rendering means. Evaluate physical-only and prior-active separately.",
                close_pose="Absolute paired means within 0.1 mm and 0.01 degrees",
                close_render="Absolute paired means within 0.05 dB, 0.002 SSIM and 0.002 LPIPS",
                cases="A: Physical-only stable. B: Prior-active stable with no Physical-only stable. "
                      "C: neither stable and both modes within descriptive closeness margins. D: remaining."),
            software=dict(torch=torch.__version__,cuda=torch.version.cuda,gsplat=importlib.metadata.version("gsplat")),
            no_model_pretraining=True, test_access=False))
    lock=OUTPUTS/args.phase/s/f"seed{k}"/"run.lock"
    lock.parent.mkdir(parents=True,exist_ok=True)
    data=load_data(protocol)
    with lock.open("a") as file:
        fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if metric_info:
            freeze(RESULTS/"lpips_receipt.json",metric_info)
        cell_run(args,(s,k),data[s],cfg,metric,device,{"pose_grad_calibration":protocol["step7a_calibration"]},hashes,
                 smoke=args.phase=="smoke")
    if args.phase=="smoke":
        freeze(RESULTS/"smoke_report.json",read(RESULTS/"smoke"/s/f"seed{k}"/"completion.json"))


if __name__=="__main__":
    main()
