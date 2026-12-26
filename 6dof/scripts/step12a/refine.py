"""Continue frozen Step9 C1 checkpoints under the Step12A paired protocol."""
import argparse
import csv
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SCRIPTS / "step9_1"), str(SCRIPTS)]
import numpy as np
import torch

from common import ROOT, sha, write_json
from priors import load_step6a, pose_index
from run_po3dgs_6dof import atomic_save, state_digest
from smoke import BASE_REPORT, NAME as STEP9, RESULTS as STEP9_1, read
from src.cameras.se3 import inverse, se3_log
from src.se3_deeplie_v1.losses import representation_terms
from src.se3_deeplie_v1.representation import relative_left
from step9_preflight.prepared import PreparedReplica, load_capture

BASE = "51b5e9e530e34c38c925e34b4c70e472bf43ef60"
NAME = "step12A_deeplie_long_horizon_refinement_v1"
RESULTS = ROOT / "results" / NAME
OUTPUTS = ROOT / "outputs" / NAME
FIGURES = ROOT / "figures" / NAME
SCENES = ("office_2", "office_3", "office_4")
SEEDS = (401, 502, 603)
CELLS = [(scene, seed) for scene in SCENES for seed in SEEDS]
METHODS = ("D0", "D1")
HORIZONS = (1, 2, 3, 5, 8, 10)
STEP = 5000
STEPS = 3000


def table(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def stable_json(path, value):
    import json
    value = json.loads(json.dumps(value, allow_nan=False))
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Frozen protocol changed: {path}")
    else:
        write_json(path, value)


def assets():
    protocol = read(STEP9_1 / "protocol_lock.json")
    if sha(BASE_REPORT) != protocol["source_split"]["sha256"]:
        raise ValueError("Frozen split manifest differs")
    results = {}
    for scene in SCENES:
        cell = read(BASE_REPORT)["scenes"][scene]
        root = Path(cell["root"])
        receipt = read(root.parents[1] / "capture" / scene / "data_audit.json")
        if cell["transforms_sha256"] != receipt["input_transforms_sha256"]:
            raise ValueError(f"Frozen pose manifest hash differs: {scene}")
        manifest = load_capture(root, receipt)
        splits = {}
        for split in ("train", "val"):
            dataset = PreparedReplica(root, manifest, split)
            groups = {}
            for frame in dataset.frames:
                groups.setdefault(frame["trajectory_id"], []).append(frame["frame_id"])
            if groups != cell["split"][split]:
                raise ValueError(f"Frozen split IDs differ: {scene}/{split}")
            splits[split] = pose_index(dataset)
        results[scene] = splits
    return protocol, results


def historical(h, settings, args, data, scene, seed):
    folder = ROOT / "results" / STEP9 / "step9_2" / scene / f"seed{seed}"
    local = args.history / "6dof" / "outputs" / STEP9 / "step9_2" / scene / f"seed{seed}"
    checkpoint = local / "C1_prior_step5000.pt"
    receipt = read(folder / "C1_prior_summary.json")
    prior = read(folder / "prior_receipt.json")
    calibration = read(folder / "calibration.json")
    digest = sha(checkpoint)
    if {digest, receipt["checkpoint_sha256"], receipt["checkpoint_hashes"]["5000"],
            calibration["prior_sha256"]["C1"]} != {digest} or receipt["steps"] != STEP:
        raise ValueError(f"Historical checkpoint SHA mismatch: {scene}/{seed}")
    package = torch.load(checkpoint, map_location="cpu", weights_only=True)
    identity = package["identity"]
    if (package["step"], identity["method"], identity["scene"], identity["seed"], identity["settings"]) != (
            STEP, "C1", scene, seed, settings):
        raise ValueError("Unexpected C1 checkpoint metadata")
    schedule_sha = sha(local / "prior_schedule.npz")
    if schedule_sha != prior["schedule_sha256"] or schedule_sha != identity["shared_schedule_sha256"]:
        raise ValueError("Historical training schedule digest mismatch")
    norm = h.normalizer(data["train"])
    model = h.clean_model("C", norm, seed)
    model.load_state_dict(package["model"], strict=True)
    counts = model.parameter_counts()
    if counts["total"] != 11985 or model.latent_dim != 16:
        raise ValueError("Unexpected C1 architecture")
    if not (torch.equal(model.normalizer.center, norm["center"]) and torch.equal(model.normalizer.scale, norm["scale"])):
        raise ValueError("TRAIN normalizer has changed")
    if prior["normalization"] != dict(center=norm["center"].tolist(),scale=float(norm["scale"])):
        raise ValueError("TRAIN normalizer differs from prior receipt")
    optimizer = package.get("optimizer")
    if optimizer is not None:
        group, = optimizer["param_groups"]
        if group["lr"] != settings["learning_rate"] or group["betas"] != (.9,.999) or group["weight_decay"] != 0:
            raise ValueError("Adam settings differ from locked protocol")
        if len(optimizer["state"]) != len(group["params"]) or any(int(s["step"]) != STEP for s in optimizer["state"].values()):
            raise ValueError("Incomplete step5000 Adam state")
    return model, package, dict(scene=scene,seed=seed, checkpoint=str(checkpoint), expected_sha256=receipt["checkpoint_sha256"],
                         actual_sha256=digest, model_state_sha256=state_digest(model.state_dict()), parameter_counts=counts,
                         normalizer=prior["normalization"], optimizer_state="restored" if optimizer is not None else "fresh Adam",
                         historical_schedule_sha256=schedule_sha, history_rms=receipt["curve"][-1]["latent"]["train_centered_L2_rms"]), local


def draw(h, data, local, scene, seed):
    pool = h.window_pool(data, "val")  # Same Step6A window construction, all six horizons on TRAIN here.
    old = h.schedule(pool, seed, scene, STEP)
    with np.load(local/"prior_schedule.npz",allow_pickle=False) as archive:
        if set(archive.files)!={k for k in old if k.endswith("_ids")} or any(
                not np.array_equal(archive[k],old[k]) for k in archive.files):
            raise ValueError("Could not reconstruct historical RNG schedule")
    rng=np.random.default_rng()
    rng.bit_generator.state=old["rng_after_sampling"]
    first=rng.integers(len(pool[1][0]),size=(STEPS,48))
    long={k:rng.integers(len(pool[k][0]),size=(STEPS,16)) for k in (2,3,5)}
    starts={row[0]:j for j,row in enumerate(pool[1][0])}
    extras=np.concatenate([np.vectorize(starts.__getitem__)(pool[k][0][long[k],0]) for k in long],axis=1)
    extra_rng=np.random.default_rng(np.random.SeedSequence([seed, int(scene[-1]), 12, 8, 10]))
    extra={k:extra_rng.integers(len(pool[k][0]),size=(STEPS,16)) for k in (8,10)}
    return pool, {"adjacent_ids":np.concatenate((first,extras),axis=1),
                  **{f"k{k}":v for k,v in (long | extra).items()}}


def distribution(x,key):
    return {f"{key}_{n}":float(v) for n,v in zip(("mean","p10","median","p90","p95","max"),
            (np.mean(x),*np.percentile(x,[10,50,90,95]),np.max(x)))}


def motion_data(data, ids):
    # Relative camera-i axes describe physical direction and avoid orientation-dependent world bins.
    x=data["T"][ids].double()
    motion=se3_log(inverse(x[:,0]) @ x[:,-1])
    axes=motion.clone()
    axes[:,3:]=torch.rad2deg(axes[:,3:])
    dist=(x[:,-1,:3,3]-x[:,0,:3,3]).norm(dim=-1).numpy()
    angle=axes[:,3:].norm(dim=-1).numpy()
    return axes.numpy(), dist, angle


def direction_masks(axes, distance, angle):
    masks={"coupled_gt_0.05m_and_5deg":(distance>.05)&(angle>5), "coupled_complement":~((distance>.05)&(angle>5))}
    for base,key in ((0,"translation"),(3,"rotation")):
        values=axes[:,base:base+3]
        peaks=np.argmax(abs(values),axis=1)
        for j,axis in enumerate("XYZ"):
            for sign,flag in (("positive",values[:,j]>0),("negative",values[:,j]<0)):
                masks[f"{key}_{axis}_{sign}"]=(peaks==j)&flag
    return masks


def motion_statistics(h, datasets):
    rows=[]
    for scene,d in datasets.items():
        data=d["train"]
        for k,(ids,tracks) in h.window_pool(data,"val").items():
            axes,dist,angle=motion_data(data,ids)
            rows.append(dict(scene=scene,k=k,windows=len(ids),trajectories=len(set(tracks)),
                             **distribution(dist,"translation_m"),**distribution(angle,"rotation_deg"),
                             translation_rotation_pearson=float(np.corrcoef(dist,angle)[0,1]),
                             **{name:int(mask.sum()) for name,mask in direction_masks(axes,dist,angle).items()}))
    table(RESULTS/"motion_window_statistics.csv",rows)


def direct_residual(model, x):
    return model.action(relative_left(x[:,0],x[:,-1]),model(x[:,0]))-model(x[:,-1])


def d1_loss(model, batch, extra, settings):
    weights=settings["loss_weights"]
    base,parts,zi,zj=representation_terms(model,batch[:,0],batch[:,1],weights,settings["variance_floor"])
    first=(model.action(relative_left(batch[:16,0],batch[:16,1]),zi[:16])-zj[:16]).square().mean()
    losses={1:first, **{k:direct_residual(model,extra[k]).square().mean() for k in HORIZONS[1:]}}
    motion=torch.stack(list(losses.values())).mean()
    return base+weights["lie_equivariance_C_only"]*motion,parts,motion,losses


@torch.no_grad()
def latent(model, data):
    # Batch encoder evaluation in training precision, then stable float64 statistics on CPU.
    z=model(data["T"].to(next(model.parameters()).device)).double().cpu()
    centered=z-z.mean(0)
    vals=torch.linalg.eigvalsh(centered.T@centered/(len(z)-1)).clamp_min(0)
    p=vals/vals.sum().clamp_min(1e-20)
    return dict(rms=float(centered.norm(dim=-1).square().mean().sqrt()), raw_coordinate_rms=float(z.square().mean().sqrt()),
                trace=float(vals.sum()), effective_rank=float(torch.exp(-(p*p.clamp_min(1e-20).log()).sum())),
                covariance_eigenvalues=vals.tolist())


def geometrical_check(h, model, windows):
    device=next(model.parameters()).device
    with torch.no_grad():
        out={}
        for k in (8,10):
            x=windows[k][:16].to(device)
            z=model(x[:,0])
            g=relative_left(x[:,0],x[:,-1])
            direct=model.action(g,z)
            recursive=h.transport(model,z,h.left_steps(x))
            out[k] = dict(left_endpoint_pose_max_abs=float((g@x[:,0]-x[:,-1]).abs().max()),
                          recursive_direct_latent_max_abs=float((direct-recursive).abs().max()),
                          windows=len(windows[k]))
    return out


def optimize(h, settings, args, scene, seed, method, phase, data, device):
    model,package,asset,local=historical(h,settings,args,data,scene,seed)
    model=model.to(device)
    opt=torch.optim.Adam(model.parameters(),lr=settings["learning_rate"])
    if package.get("optimizer") is not None:
        opt.load_state_dict(package["optimizer"])
    torch.set_rng_state(package["cpu_rng"].cpu())
    torch.cuda.set_rng_state(package["cuda_rng"].cpu(),device)
    limit=100 if phase=="smoke" else STEPS
    work=OUTPUTS/phase/scene/f"seed{seed}"
    report=RESULTS/"cells"/scene/f"seed{seed}"
    work.mkdir(parents=True,exist_ok=True)
    report.mkdir(parents=True,exist_ok=True)
    receipt=report/f"{method}.json"
    if phase=="formal" and receipt.exists():
        result=read(receipt)
        if result["asset"]!=asset or sha(work/f"{method}_step8000.pt")!=result["checkpoints"]["8000"]:
            raise ValueError("Completed paired run failed integrity check")
        print(f"Already complete {scene}/seed{seed}/{method}",flush=True)
        return
    pool, arrays=draw(h,data["train"],local,scene,seed)
    schedule=work/"schedule.npz"
    if not schedule.exists():
        temp=work/"schedule.tmp.npz"
        np.savez_compressed(temp,**arrays)
        temp.replace(schedule)
    with np.load(schedule,allow_pickle=False) as saved:
        if any(not np.array_equal(saved[k],v) for k,v in arrays.items()):
            raise ValueError("Existing continuation schedule differs")
    inputs={k:torch.as_tensor(a,device=device) for k,a in arrays.items()}
    windows=h.pack(pool,data["train"]["T"].to(device))
    checkpoint_meta=dict(scene=scene,seed=seed,method=method,source_sha256=asset["actual_sha256"],
                         schedule_sha256=sha(schedule),protocol_sha256=sha(RESULTS/"protocol_lock.json"))
    history=[]
    completed=0
    clock=time.perf_counter()
    hashes={}
    for step in (6000,7000,8000) if phase=="formal" else (5100,):
        file=work/f"{method}_step{step}.pt"
        if file.exists():
            saved=torch.load(file,map_location="cpu",weights_only=True)
            if saved["identity"]!=checkpoint_meta or saved["step"]!=step:
                raise ValueError("Continuation checkpoint identity mismatch")
            model.load_state_dict(saved["model"])
            opt.load_state_dict(saved["optimizer"])
            torch.set_rng_state(saved["cpu_rng"])
            torch.cuda.set_rng_state(saved["cuda_rng"],device)
            history=saved["logs"]
            completed=step-STEP
            hashes[str(step)]=sha(file)
    geometric=geometrical_check(h,model,windows) if phase=="smoke" else {}
    for i in range(completed,limit):
        opt.zero_grad(set_to_none=True)
        batch=windows[1][inputs["adjacent_ids"][i]]
        if method=="D0":
            extra={k:windows[k][inputs[f"k{k}"][i]] for k in (2,3,5)}
            loss,parts,one,multi=h.losses(model,"C1",batch,extra,settings)
            motion=(one+multi)/2
            horizons={"k1":one,"legacy_multihorizon":multi}
        else:
            extra={k:windows[k][inputs[f"k{k}"][i]] for k in HORIZONS[1:]}
            loss,parts,motion,vals=d1_loss(model,batch,extra,settings)
            horizons={f"k{k}":v for k,v in vals.items()}
        if not torch.isfinite(loss):
            raise ValueError(f"Non-finite objective: {scene}/{seed}/{method}/{i+1}")
        loss.backward()
        gradient=torch.nn.utils.clip_grad_norm_(model.parameters(),settings["clip"],error_if_nonfinite=True)
        opt.step()
        step=STEP+i+1
        history.append(dict(step=step,loss=float(loss),motion=float(motion), gradient_before_clip=float(gradient),
                            **{k:float(parts[k]) for k in ("reconstruction","metric","variance_floor","mean_variance")},
                            **{k:float(v) for k,v in horizons.items()}))
        if (i+1)%1000==0 or i+1==limit:
            file=work/f"{method}_step{step}.pt"
            atomic_save(file,dict(step=step,identity=checkpoint_meta,model=model.state_dict(),optimizer=opt.state_dict(),
                                    logs=history,cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(device)))
            hashes[str(step)]=sha(file)
            print(f"{phase} {scene}/seed{seed}/{method} {step} loss {float(loss):.6g}",flush=True)
    tr=latent(model,data["train"])
    va=latent(model,data["val"])
    # Smoke gates use TRAIN data only. All final VAL evaluations occur after fixed checkpoint selection.
    audit=None
    if phase=="smoke":
        jac=h.jacobian_audit(model,data["train"]["T"])
        gates=dict(all_gradients_positive=all(r["gradient_before_clip"]>0 for r in history),
                   train_no_collapse=tr["trace"]>=1e-4 and tr["effective_rank"]>1.05,
                   train_jacobian_rank_six=jac["min_rank"]==6, finite_difference=jac["fd_max"]<=1e-6,
                   valid_left_action=all(v["left_endpoint_pose_max_abs"]<1e-5 and
                                         v["recursive_direct_latent_max_abs"]<1e-4 and v["windows"]>0 for v in geometric.values()))
        audit=dict(passed=all(gates.values()),gates=gates,geometric=geometric,
                   train_min_jacobian_rank=jac["min_rank"],train_jacobian_fd_max=jac["fd_max"])
        if not audit["passed"]:
            write_json(work/f"{method}_smoke.json",audit)
            raise ValueError(f"Must pass Step12A smoke: {audit}")
    table((work if phase=="smoke" else report)/f"{method}_training.csv",history)
    write_json(work/f"{method}_smoke.json" if phase=="smoke" else receipt,dict(
        asset=asset,checkpoint_meta=checkpoint_meta,checkpoints=hashes,train_latent=tr,val_latent=va,smoke=audit,
        seconds=time.perf_counter()-clock, gpu=torch.cuda.get_device_name(device),visible_gpu=os.environ.get("CUDA_VISIBLE_DEVICES")))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--history",type=Path,required=True)
    parser.add_argument("--phase",choices=["audit","smoke","formal"],required=True)
    parser.add_argument("--scene",choices=SCENES)
    parser.add_argument("--seed",type=int,choices=SEEDS)
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    if subprocess.run(["git","merge-base","--is-ancestor",BASE,"HEAD"],cwd=ROOT).returncode:
        raise ValueError("Unexpected Step9-2 base")
    h,prior=load_step6a(args.source.resolve())
    lock,data=assets()
    settings=prior["training"]
    if settings!=lock["pretrain"]:
        raise ValueError("Historical training recipe differs")
    if args.phase=="audit":
        receipts=[historical(h,settings,args,data[s],s,k)[2] for s,k in CELLS]
        write_json(RESULTS/"checkpoint_hash_audit.json",dict(checkpoints=receipts,test_access=False))
        motion_statistics(h,data)
        stable_json(RESULTS/"protocol_lock.json",dict(base=BASE,history_lock_sha256=sha(STEP9_1/"protocol_lock.json"),
            settings=settings,steps=STEPS,smoke_steps=100,checkpoint_steps=[6000,7000,8000],cells=CELLS,
            D0="Exact Step6A C1 losses. Legacy adjacent half and k2/k3/k5 half.",
            D1="Keep representation loss over same 96 historical-style adjacent pairs. Replace 0.5 L1 + 0.5 mean(L2,L3,L5) "
               "by mean(L1,L2,L3,L5,L8,L10) with 16 pairs per horizon. Total motion coefficient remains 1. "
               "All Lk are latent per-coordinate MSE, equivalent to per-pair squared L2 divided by 16, preserving historical loss units. "
               "Uses direct world-left endpoint group action for all horizons; same group product as historical recursive transport.",
            sampler="Validate the 5000 historical schedule against its archived arrays, then continue from its final PCG64 state. "
                    "Same 96 adjacent pairs for representation in D0/D1; motion horizons shared k2/k3/k5 and first 16 of the 48 shared k1 for D1. "
                    "Draw k8/k10 with separate deterministic SeedSequence([seed, office_index,12,8,10]); same motion count 96.",
            eval="Direct and recursive prediction, raw L2 trajectory macro and both centered TRAIN L2 RMS normalizations. "
                 "Fixed final step8000; no VAL tuning. Report all directions based on dominant signed body-frame axes. "
                 "Success: mean paired relative gain >=10% separately at k8/k10, degradation <=3% at k3/k5, "
                 ">=7/9 joint wins, consistent raw/fixed-scale, rank 6 and no near collapse.",
            optimizer="Restore historical Adam states for each method, paired; absent state uses historical Adam init on both.",
            precision="FP32, AMP and TF32 off; CPU FP64 diagnostics", no_pgo=True,no_3dgs=True,no_mlp=True,test_access=False))
        print("Verified nine C1 checkpoints, TRAIN windows and optimizer states.",flush=True)
        return
    selected=[(s,k) for s,k in CELLS if (not args.scene or args.scene==s) and (not args.seed or args.seed==k)]
    if args.phase=="smoke":
        selected=[CELLS[0]]
    else:
        if not read(RESULTS/"smoke_report.json")["passed"]:
            raise ValueError("Formal requires successful paired smoke")
    device=torch.device("cuda:0")
    if "A100" not in torch.cuda.get_device_name(device):
        raise ValueError("Expected an A100")
    for scene,seed in selected:
        lock_path=OUTPUTS/args.phase/scene/f"seed{seed}"/"run.lock"
        lock_path.parent.mkdir(parents=True,exist_ok=True)
        with lock_path.open("a") as handle:
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            for method in METHODS:
                optimize(h,settings,args,scene,seed,method,args.phase,data[scene],device)
    if args.phase=="smoke":
        folder=OUTPUTS/"smoke"/"office_2"/"seed401"
        receipts={m:read(folder/f"{m}_smoke.json") for m in METHODS}
        write_json(RESULTS/"smoke_report.json",dict(passed=all(v["smoke"]["passed"] for v in receipts.values()),groups=receipts))
        print("Paired 100-step Smoke passed",flush=True)


if __name__=="__main__":
    main()
