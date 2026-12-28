"""Opt-in, single-cell matched Pilot from read-only Step14A-S exports."""
import argparse
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
import torch

from step14a import assets, train
from step14a.assets import CELL, digest, read, require, sha, write
from step14a.metrics import checked, relative
from step14as.scoring import T
from . import NAME, ROOT, OLD, PREVIOUS, SOURCE, verify_archive, paired, scoring

REPLAY = {"M6":"B1", "D1":"B2", "D6":"B3"}
NEW = {"L": ("M1",), "R": paired.ARMS}


def find_run(folder, explicit, manifest):
    candidates = [explicit] if explicit is not None else sorted(folder.glob("pilot_*"))
    valid = [p for p in candidates if all((p/f).is_file() and sha(p/f) == h
                                          for f,h in manifest.items())]
    require(valid, "No matching Step14A-S Pilot exports. Use --previous-run with the original pilot_* directory")
    return valid[0]  # Byte-identical by construction if several copies exist.


def inputs(folder, split, names, manifest, scales, radius):
    """No GT. All exported B0 poses are already fixed to camera zero."""
    def load(method):
        f = folder/f"{split}_{method}.npz"
        require(sha(f) == manifest[f.name], f"Changed export {f.name}")
        with np.load(f, allow_pickle=False) as data:
            require(set(data.files) == set(names), "Unexpected trajectory IDs")
            result = {k:checked(data[k]) for k in sorted(names)}
        for x in result.values():
            np.testing.assert_allclose(x[0],np.eye(4),atol=1e-6,rtol=0)
        return result

    raw, learned = load("B0"), load("B0-L")
    l = scales[{"TRAIN":"train_oof_learned","VAL":"val_learned"}[split]]
    r = radius[split]["B0-R"]
    require(set(l) == set(r) == set(raw), "Scale IDs changed")
    simple = {}
    for k, x in raw.items():
        require(all(np.isfinite(v) and v > 0 for v in [l[k], r[k]]), "Non-positive scale")
        expected, y = x.copy(), x.copy()
        expected[:, :3, 3] *= l[k]
        y[:, :3, 3] *= r[k]
        np.testing.assert_allclose(expected, learned[k], atol=1e-8, rtol=1e-8)
        simple[k] = y
    return {"L":{"base":learned, **{m:load(old) for m,old in REPLAY.items()}},
            "R":{"base":simple}}


def check_pair(info, old, key):
    identity = info["identity"]
    keys = ["train_paths","d1_state_sha256","train_schedule_sha256"]
    if key == "L":
        keys.append("train_tensor_sha256")
    require(info["passed"] and set(info["arms"]) == set(NEW[key]), "Incomplete matched Pilot")
    require(all(identity[k] == old["identity"][k] for k in keys), "Pilot pairing failed")
    for arm,row in info["arms"].items():
        ref = old["arms"][paired.BASE[arm]]
        require(row["head_initial_sha256"] == ref["head_initial_sha256"]
                and row["parameters"] == ref["parameters"] and row["steps"] == ref["steps"],
                f"Changed initialization, parameter count or budget in {key}/{arm}")


def study(source, label, prior, old, out, figs, work, device):
    """Only TRAIN can enter either optimizer. Save all pose hashes before scoring."""
    pred = {"TRAIN":source("TRAIN")}
    train_gt = label("train")
    d1 = prior(train_gt)
    identity = old["identity"]
    require(digest(d1.state_dict()) == identity["d1_state_sha256"], "Changed Step12A initialization")
    x = train.tensor(pred["TRAIN"]["L"]["base"],device)
    y = train.tensor(train_gt,device)
    require(digest(dict(x=x,y=y)) == identity["train_tensor_sha256"], "Step14A-S TRAIN replay failed")
    models = {}
    for key, arms in NEW.items():
        print(f"TRAIN {key} {arms}",flush=True)
        models[key] = paired.train_and_freeze(d1, pred["TRAIN"][key]["base"], train_gt,
                                              out/key,work/key,device,arms=arms)
        check_pair(read(out/key/"pilot_metrics.json"),old,key)
    paired.replay_initial_gradients(d1,x,y,old,out/"L")
    pred["VAL"] = source("VAL")
    frozen, eq = {}, {}
    for split, branches in pred.items():
        eq[split] = {}
        for key, paths in branches.items():
            new, eq[split][key] = paired.predict(models[key], paths["base"],device)
            require(set(new) == set(NEW[key]) and not (set(new) & set(paths)), "Missing or duplicate arm")
            paths.update(new)
            require(set(paths) == set(scoring.ARMS), "Incomplete design")
            for arm, poses in sorted(paths.items()):
                f = work/f"{split}_{key}_{arm}.npz"
                np.savez(f,**poses)
                frozen[f.name] = sha(f)
    write(out/"frozen_pose_manifest.json",frozen)
    write(out/"new_equivariance_audit.json",eq)
    gt = {"TRAIN":train_gt, "VAL":label("val")}
    normalized = {s:{k:relative(x) for k,x in group.items()} for s,group in gt.items()}
    return scoring.evaluate(normalized,pred,out,figs)


def verify_scores(summary, out):
    """Post-freeze only. Compare to historical full precision figures, never tune."""
    import csv
    previous = read(OLD/"scoring_summary.json")
    radius = read(OLD/"per_frame_radius_replay.json")["direct_rmse_mm"]
    for s in ("TRAIN","VAL"):
        for arm,method in dict(base="B0-L",**REPLAY).items():
            for field in scoring.FIELDS:
                np.testing.assert_allclose(summary[s]["L"][arm][field],previous[s][method][field],
                                           rtol=0,atol=1e-6)
        with (out/(s.lower()+"_pose_metrics.csv")).open(newline="") as f:
            vals = {r["trajectory"]:float(r[T]) for r in csv.DictReader(f)
                    if r["scale_source"]=="R" and r["method"]=="base" and r["trajectory"]!="ALL"}
        require(set(vals)==set(radius[s]), "Missing radius replay trajectories")
        for name,value in vals.items():
            np.testing.assert_allclose(value,radius[s][name]["B0-R"],rtol=0,atol=1e-5)


def publish(work, destinations):
    files = []
    for d,ext in (("results",{".csv",".md",".json"}), ("figures",{".pdf",".png"})):
        dest = destinations[d]
        require(not dest.exists(), "No overwrites")
        for f in sorted((work/d).rglob("*")):
            require(not f.is_symlink(), "Unexpected symlink")
            if f.is_dir():
                continue
            rel = f.relative_to(work/d)
            require(f.is_file() and rel.parent in (Path("."), Path("L"), Path("R"))
                    and f.suffix in ext and rel.stem.replace("_","").isalnum(), "Unexpected publication")
            files.append((f,dest/rel))
    for src,dst in files:
        dst.parent.mkdir(parents=True,exist_ok=True)
        with src.open("rb") as a, dst.open("xb") as b:
            shutil.copyfileobj(a,b)
    return [str(dst.relative_to(ROOT.parent)) for _,dst in files]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--previous-run",type=Path,help="Exact Step14A-S pilot_* directory with exported poses")
    p.add_argument("--d1",type=Path,help="Step12A office_2/seed401 D1_step8000.pt")
    p.add_argument("--capture",type=Path,help="Step9 office_2 directory with transforms.json")
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--check-only",action="store_true",help="Check inputs without fitting or accessing VAL labels")
    args = p.parse_args()
    verify_archive()
    hist = read(OLD/"protocol.json")
    code = hist["code_sha256"]
    require(all(sha(ROOT/f)==h for f,h in code.items()), "Step14A-S code changed")
    code.update({str(f.relative_to(ROOT)):sha(f) for f in sorted(Path(__file__).parent.glob("*.py"))})
    entry, record = assets.history(ROOT)
    sibling = ROOT.parent.parent
    capture = args.capture or Path(entry["root"])
    ck = args.d1 or sibling/"LiePoseGS-step12a/6dof/outputs"/assets.D1_NAME/"formal"/CELL/"D1_step8000.pt"
    archive = sibling/"LiePoseGS-step14as/6dof/outputs"/PREVIOUS/"runs"
    manifest = read(OLD/"frozen_pose_manifest.json")
    prev = find_run(archive,args.previous_run,manifest)
    print("Verified historical exports",prev,flush=True)
    scales = read(OLD/"scale_predictions.json")
    radius = read(OLD.parent/"radius_ablation/frozen_scales.json")
    old = read(OLD/"pilot_metrics.json")
    require(old["passed"] and old["identity"]["mode"]=="metric", "Expected metric Step14A-S Pilot")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    versions = dict(torch=str(torch.__version__),numpy=np.__version__,cuda=torch.version.cuda,device=args.device)
    if args.device.startswith("cuda"):
        require(torch.cuda.is_available(),"CUDA unavailable")
        versions["gpu"] = torch.cuda.get_device_name(torch.device(args.device))

    def source(s):
        return inputs(prev,s,entry["split"][s.lower()],manifest,scales,radius)

    def label(s):
        return assets.labels(capture,entry,s)

    if args.check_only:
        g = label("train")
        prior = assets.load_d1(ck,record,g)
        inp = source("TRAIN")["L"]["base"]
        require(digest(prior.state_dict()) == old["identity"]["d1_state_sha256"] and
                digest(dict(x=train.tensor(inp,"cpu"),y=train.tensor(g,"cpu"))) ==
                old["identity"]["train_tensor_sha256"], "TRAIN preflight failed")
        print("Verified TRAIN and D1. No fitting or VAL scoring.")
        return
    dest = {d:ROOT/d/NAME/"pilot" for d in ("results","figures")}
    require(not any(t.exists() for t in dest.values()), "Already published. Keep this run read-only.")
    runs = ROOT/"outputs"/NAME/"runs"
    runs.mkdir(parents=True,exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=runs,prefix="pilot_"))
    out,figs = work/"results",work/"figures"
    print("Private work directory",work,flush=True)
    write(out/"protocol.json",dict(cell=CELL, source_commit=SOURCE, code_sha256=code, versions=versions,
                                   previous_versions=hist["versions"], trained=NEW, replayed_L=REPLAY,
                                   scales="Frozen TRAIN OOF and existing TRAIN refit for VAL",
                                   historical_pose_sha256=manifest, independent_test=False,
                                   replica_in_vggt_training=True, exploratory_after_previous_VAL=True))

    def prior(g):
        model = assets.load_d1(ck,record,g)
        write(out/"d1_receipt.json",record)
        return model

    summary = study(source,label,prior,old,out,figs,work,args.device)
    verify_scores(summary,out)
    result = dict(status="matched_pilot_complete",cell=CELL,historical_replay_passed=True,
                  expand_to_nine=False,start_3dgs=False,next="scientific review")
    write(out/"decision.json",result)
    published = publish(work,dest)
    write(work/"published.json",published)
    if os.getenv("STEP14B_PATHS"):
        Path(os.environ["STEP14B_PATHS"]).write_text("\n".join(published)+"\n")
    print(result,flush=True)


if __name__ == "__main__":
    main()
