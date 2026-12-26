"""Run matched 300-step VAL pose fits with direct RGB-D long edges."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from observations import ROOT, BASE, METHODS, HORIZONS, RESULTS, OUTPUTS, SCENES, historical, read, sha, write_json
from campaign import (STEP9, STEP9_FORMAL, PREVIOUS, SEEDS, gaussian, priors,
                      state_digest, pose_index, noisy_cameras, pose_batches, digest, observation_set)
from formal import freeze
from run_po3dgs_6dof import atomic_save, evaluate, make_lpips, render_gaussians, render_loss, retract_pose
from src.cameras.se3 import inverse, pose_errors, se3_log, update_pose

MODEL = {"P2":"D0","P3":"D1"}


def verify_priors(root, cell, train, device):
    hashes={(r["scene"],r["seed"],r["method"]):r["sha256"] for r in read(PREVIOUS/"checkpoint_hash_audit.json")[
        "verified_continuation_checkpoints"] if r["step"]==8000}
    return priors(root,cell,train,device,hashes)


def split_data(scene, seed, ds, long, cfg, fixed, split, device):
    dataset=ds[split]
    ref=pose_index(dataset)["T"].to(device)
    noisy,_=noisy_cameras(ref,dict(cfg,seed=fixed["rng_streams"][f"{split}_noise"]))
    if state_digest({"camera":noisy})!=fixed[f"{split}_noisy_cameras"]:
        raise ValueError(f"Frozen {split} pose replay differs for {scene}/{seed}")
    rng=np.random.default_rng(fixed["rng_streams"][f"{split}_images"])
    if split=="train":
        schedule=rng.integers(0,len(dataset),size=cfg["iterations"])
    else:
        schedule=np.concatenate([rng.permutation(len(dataset)) for _ in range((300+len(dataset)-1)//len(dataset))])[:300]
    if digest(schedule)!=fixed[f"{split}_schedule"]:
        raise ValueError("Frozen image order differs")
    raw=long[split][scene]["edges"]
    source=digest(np.asarray([e["edge_id"] for e in raw]))
    graph=observation_set(dataset,long[split][scene],source,"Step12C direct RGB-D",device)
    horizons={}
    for k in HORIZONS:
        edges=[e for e in raw if e["temporal_offset"]==k]
        if edges:
            horizons[k]=observation_set(dataset,dict(edges=edges,candidates=len(edges)),source,
                                        "Step12C direct RGB-D subset",device)
    return dict(ds=dataset,ref=ref,noisy=noisy,schedule=schedule,long=graph,horizons=horizons,
                images=pose_batches(dataset,device),k=torch.as_tensor(dataset.K,device=device))


def inputs(args, scene, seed, assets, cfg, device, long, phase):
    ds, old_train, old_val, obs = assets
    folder=Path(scene)/f"seed{seed}"
    receipt=STEP9_FORMAL/folder
    fixed=read(receipt/"initialization.json")
    weight=read(receipt/"calibration.json")
    if weight["initialization"]!=fixed or weight["validation_used"]:
        raise ValueError("Locked local weight provenance differs")
    geo=weight["lambda_geo"]
    g1=read(receipt/"G1/completion.json")
    history=args.step9/"6dof"
    path=history/g1["training"]["checkpoint"]
    expected=g1["training"]["checkpoint_sha256"]
    if sha(path)!=expected or g1["shared_initialization"]!=fixed or g1["training"]["selected_step"]!=3000:
        raise ValueError("G1 frozen Gaussian digest or initialization mismatch")
    ck=torch.load(path,map_location=device,weights_only=True)
    if ck["step"]!=3000 or ck["initial_gaussian_digest"]!=fixed["initial_gaussians"]:
        raise ValueError("G1 checkpoint origin mismatch")
    model=gaussian(ck["gaussians"]).eval().requires_grad_(False)
    map_sha=state_digest(model.state_dict())
    if map_sha!=g1["final_gaussian_sha256"]:
        raise ValueError("Frozen G1 Gaussian state changed")
    trained, frozen=verify_priors(args.step12a,(scene,seed),ds["train"],device)
    for split in ("train","val"):
        if obs[split]["sha256"]!=fixed[f"{split}_edge_sha256"] or long[split][scene]["base_graph_sha256"]!=obs[split]["sha256"]:
            raise ValueError("Frozen base RGB-D edge hash mismatch")
    train=split_data(scene,seed,ds,long,cfg,fixed,"train",device)
    val=split_data(scene,seed,ds,long,cfg,fixed,"val",device)
    val["local"]=observation_set(ds["val"],old_val,obs["val"]["sha256"],"Frozen Step9 local RGB-D",device)
    return dict(train=train,val=val,model=model,priors=trained,geo=geo,cfg=cfg,
                asset=dict(scene=scene,seed=seed,G1_file_sha256=expected,G1_gaussian_sha256=map_sha,
                           priors=frozen,frozen_initialization=fixed,phase=phase))


def latent(inputs, method, edges, cameras):
    if method=="P1":
        return edges.geo(cameras)
    model,rms=inputs["priors"][MODEL[method]]
    return edges.latent(cameras,model,rms)


def photo(data, values, pose, i, cfg):
    pred=render_gaussians(values,pose,data["k"],cfg["width"],cfg["height"])[0]
    return render_loss(pred,data["images"][i:i+1],cfg["loss_dssim_weight"])[0]


def norms(vector):
    return dict(total=float(vector.norm()),translation=float(vector[:3].norm()),rotation=float(vector[3:].norm()))


def calibration(inputs):
    train=inputs["train"]
    values=inputs["model"].values()
    eligible=set(train["long"].i.tolist()) | set(train["long"].j.tolist())
    ids=list(dict.fromkeys(int(i) for i in train["schedule"] if i in eligible))[:8]
    delta=torch.zeros((len(train["ds"]),6),device=train["noisy"].device,requires_grad=True)
    cams=train["noisy"]
    p={i:torch.autograd.grad(photo(train,values,update_pose(cams[i],delta[i]),i,inputs["cfg"]),delta)[0][i] for i in ids}
    target=.05*float(np.median([g.norm().item() for g in p.values()]))
    result={}
    for method in METHODS[1:]:
        value=latent(inputs,method,train["long"],update_pose(cams,delta))
        grads=torch.autograd.grad(value,delta)[0]
        median=float(np.median([grads[i].norm().item() for i in ids]))
        coeff=target/median
        if not np.isfinite(coeff) or coeff<=0:
            raise ValueError(f"Invalid TRAIN-only {method} calibration")
        records=[]
        for i in ids:
            g=grads[i]
            denom=float(g.norm()*p[i].norm())
            records.append(dict(train_index=i,frame_id=train["ds"].frames[i]["frame_id"],photo=norms(p[i]),
                                unweighted=norms(g),weighted=norms(g*coeff),
                                gradient_cosine=float(g@p[i])/denom if denom else None,
                                raw_gradient=g.tolist(),photo_gradient=p[i].tolist(),weighted_gradient=(g*coeff).tolist()))
        result[method]=dict(weight=coeff,median_unweighted=median,median_weighted=median*coeff,records=records)
    return dict(calibration_split="TRAIN",eligible_cameras=len(eligible),camera_indices=ids,photo_median=target/.05,
                target_weighted_gradient=target,lambda_geo=inputs["geo"],methods=result)


def freeze_check(inputs):
    assert state_digest(inputs["model"].state_dict())==inputs["asset"]["G1_gaussian_sha256"]
    assert all(not p.requires_grad and p.grad is None for p in inputs["model"].parameters())
    for m,(model,_) in inputs["priors"].items():
        assert state_digest(model.state_dict())==inputs["asset"]["priors"][m]["model_sha256"]
        assert all(not p.requires_grad and p.grad is None for p in model.parameters())


def optimize(inputs,method,coef,steps,out):
    val=inputs["val"]
    cfg=inputs["cfg"]
    initial=val["noisy"]
    poses=initial.clone()
    delta=torch.nn.Parameter(poses.new_zeros((len(poses),6)))
    optimizer=torch.optim.Adam([delta],lr=1.)
    frozen=inputs["model"].values()
    logs=[]
    start=time.perf_counter()
    for n,i in enumerate(val["schedule"][:steps],1):
        optimizer.zero_grad(set_to_none=True)
        cams=update_pose(poses,delta)
        a=photo(val,frozen,cams[i],i,cfg)
        b=val["local"].geo(cams)
        components=dict(photo=a,local=b)
        loss=a+inputs["geo"]*b
        if method!="P0":
            v=latent(inputs,method,val["long"],cams)
            components["long"]=v
            loss=loss+coef*v
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite VAL objective for {method}/{n}")
        row=dict(step=n,index=int(i))
        for name,value in components.items():
            (g,)=torch.autograd.grad(value,delta,retain_graph=True)
            if not torch.isfinite(g).all():
                raise ValueError(f"Nonfinite {name} gradient for {method}/{n}")
            row.update({f"{name}_loss":float(value),f"{name}_grad_l2":float(g.norm()),
                        f"{name}_grad_t_l2":float(g[:,:3].norm()),f"{name}_grad_r_l2":float(g[:,3:].norm())})
        loss.backward()
        if not torch.isfinite(delta.grad).all() or not delta.grad.norm()>0:
            raise ValueError("Invalid joint pose gradient")
        row.update(loss=float(loss), total_grad_l2=float(delta.grad.norm()))
        original=poses.clone()
        optimizer.step()
        retract_pose(poses,initial,delta,cfg)
        motion=se3_log(inverse(original)@poses)
        row.update(update_t_mean_m=float(motion[:,:3].norm(dim=-1).mean()),
                   update_r_mean_deg=float(torch.rad2deg(motion[:,3:].norm(dim=-1).mean())))
        if not torch.isfinite(poses).all():
            raise ValueError("Nonfinite camera poses")
        logs.append(row)
    elapsed=time.perf_counter()-start
    freeze_check(inputs)
    if method!="P0" and not all(r["long_grad_l2"]>0 for r in logs):
        raise ValueError(f"Long factor was inactive for {method}")
    with (out/f"{method}_optimization.jsonl").open("w") as file:
        for row in logs:
            print(json.dumps(row,allow_nan=False),file=file)
    atomic_save(out/f"{method}_poses.pt",poses.cpu())
    return poses,logs,elapsed


def horizon_diagnostics(inputs, method, poses, stage, coeff):
    val=inputs["val"]
    rows=[]
    for k in HORIZONS:
        for selected in METHODS[1:]:
            item=dict(method=method,factor=selected,stage=stage,k=k,edges=0)
            if k in val["horizons"]:
                edges=val["horizons"][k]
                tangent=torch.zeros((len(poses),6),device=poses.device,requires_grad=True)
                loss=latent(inputs,selected,edges,update_pose(poses,tangent))
                g=torch.autograd.grad(loss,tangent)[0]
                all_count=len(val["long"].i)
                item.update(edges=len(edges.i),loss=float(loss),raw_grad_l2=float(g.norm()),
                    weighted_contribution_grad_l2=float(g.norm())*coeff[selected]["weight"]*len(edges.i)/all_count)
            rows.append(item)
    return rows


def pose_scores(est, ref, frames):
    groups={}
    for i,f in enumerate(frames):
        groups.setdefault(f["trajectory_id"],[]).append(i)
    rows,rpe=[],[]
    for name,tracks in [("ALL",list(groups.values())),*[(t,[v]) for t,v in groups.items()]]:
        idx=[i for t in tracks for i in t]
        rows.append(dict(track=name,frames=len(idx),**pose_errors(est[idx],ref[idx])))
        for k in (1,3,*HORIZONS):
            a,b=torch.tensor([(t[i],t[i+k]) for t in tracks for i in range(len(t)-k)]).T
            rpe.append(dict(track=name,k=k,pairs=len(a),**pose_errors(inverse(est[a])@est[b],inverse(ref[a])@ref[b])))
    return rows,rpe


def cell(args, scene, seed, assets, cfg, device, long, phase, metric):
    out=OUTPUTS/phase/scene/f"seed{seed}"
    report=RESULTS/("cells" if phase=="formal" else "smoke")/scene/f"seed{seed}"
    out.mkdir(parents=True,exist_ok=True)
    with (out/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (report/"result.json").is_file():
            print(f"Already complete {scene}/seed{seed}/{phase}",flush=True)
            return
        data=inputs(args,scene,seed,assets,cfg,device,long,phase)
        report.mkdir(parents=True,exist_ok=True)
        cal_path=report/"calibration_lock.json"
        if cal_path.exists():
            cal=read(cal_path)
        else:
            cal=calibration(data)
            freeze(cal_path,cal)
        audit_path=report/"asset_lock.json"
        freeze(audit_path,data["asset"])
        steps=30 if phase=="smoke" else 300
        poses,summaries={},{}
        val=data["val"]
        for m in METHODS:
            coeff=0. if m=="P0" else cal["methods"][m]["weight"]
            p,logs,t=optimize(data,m,coeff,steps,out)
            poses[m]=p
            summaries[m]=dict(updates=len(logs),elapsed=t,final=logs[-1],frozen_gaussian=True,frozen_priors=True,
                              sha256=sha(out/f"{m}_poses.pt"),log_sha256=sha(out/f"{m}_optimization.jsonl"),
                              long_factor_active=m!="P0")
            print(f"{phase} {scene}/seed{seed}/{m} {steps} complete",flush=True)
        result=dict(scene=scene,seed=seed,asset=data["asset"],calibration=cal,methods=summaries,
                    gpu=torch.cuda.get_device_name(device),visible_gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), passed=True)
        if phase=="formal":
            pose,rpe,render,diagnostics=[],[],[],[]
            ids=[f["frame_id"] for f in val["ds"].frames]
            for name,p in [("GT",val["ref"]),("Noisy",val["noisy"]),*poses.items()]:
                a,b=pose_scores(p,val["ref"],val["ds"].frames)
                pose.extend(dict(method=name,**v) for v in a)
                rpe.extend(dict(method=name,**v) for v in b)
                ex=out/f"{name}_examples" if seed==401 else None
                rendered=evaluate(data["model"],val["images"],p,val["k"],cfg,metric=metric,ids=ids,example_dir=ex)
                kind="gt_camera" if name=="GT" else "noisy_camera" if name=="Noisy" else "estimated_camera"
                render.append(dict(method=name,camera_mode=kind,**rendered["mean"]))
                write_json(out/f"{name}_per_view.json",dict(rendered,camera_mode=kind))
            for m,p in poses.items():
                diagnostics.extend(horizon_diagnostics(data,m,p,"optimized",cal["methods"]))
            diagnostics.extend(horizon_diagnostics(data,"Noisy",val["noisy"],"initial",cal["methods"]))
            result.update(pose=pose,rpe=rpe,render=render,horizon=diagnostics)
        freeze_check(data)
        temp=report/"result.tmp"
        write_json(temp,result)
        temp.replace(report/"result.json")
        if phase=="smoke":
            write_json(RESULTS/"smoke_report.json",result)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("step9","step12a","vgg"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--phase",choices=("audit","smoke","formal"),required=True)
    p.add_argument("--scene",choices=SCENES,default="office_2")
    p.add_argument("--seed",choices=SEEDS,type=int,default=401)
    args=p.parse_args()
    if args.phase=="smoke" and (args.scene, args.seed)!=("office_2", 401):
        p.error("Smoke is locked to office_2/seed401")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.set_float32_matmul_precision("highest")
    if subprocess.run(["git","merge-base","--is-ancestor",BASE,"HEAD"],cwd=ROOT).returncode:
        raise ValueError("Wrong Step12C base")
    protocol,_,assets=historical()
    cfg=protocol["downstream"]
    lock=read(RESULTS/"protocol_lock.json")
    if args.phase=="audit":
        receipts={}
        for scene in SCENES:
            ds=assets[scene][0]["train"]
            for seed in SEEDS:
                _,v=verify_priors(args.step12a,(scene,seed),ds,"cpu")
                receipts[f"{scene}/seed{seed}"]=v
        write_json(RESULTS/"frozen_prior_audit.json",receipts)
        print("All 18 final Step12A priors verified",flush=True)
        return
    if not lock["screen"][args.scene]["feasible"]:
        print(f"Skipped insufficient long-edge coverage: {args.scene}",flush=True)
        return
    if args.phase=="formal" and not read(RESULTS/"smoke_report.json")["passed"]:
        raise ValueError("A successful four-method smoke is required")
    device=torch.device("cuda:0")
    if "A100" not in torch.cuda.get_device_name(device):
        raise ValueError("Expected A100")
    long={}
    for split in ("train","val"):
        path=RESULTS/f"long_baseline_{split}_edges.json"
        if sha(path)!=lock["long_edge_sha256"][split]:
            raise ValueError("Direct long-edge hash mismatch")
        long[split]=read(path)
    metric=make_lpips(device,args.vgg)[0] if args.phase=="formal" else None
    cell(args,args.scene,args.seed,assets[args.scene],cfg,device,long,args.phase,metric)


if __name__=="__main__":
    main()
