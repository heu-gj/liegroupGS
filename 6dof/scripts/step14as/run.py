"""Run the locked office_2/401 Step14A-S study from verified Step14A output."""
import argparse
import csv
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

from step14a import assets
from step14a.assets import CELL, read, require, sha, write
from step14a.metrics import relative
from . import NAME, SOURCE, archived, cache, scale

ROOT = Path(__file__).resolve().parents[2]
HISTORY = ROOT/"results"/assets.NAME
RADIUS = ROOT/"results"/NAME/"radius_ablation"


def save_csv(path, rows):
    with path.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def paths_with_scale(raw, factors):
    require(set(raw) == set(factors), "Missing path scale")
    return {k: scale.apply_scale(v, factors[k]) for k,v in raw.items()}


def scale_arms(raw, shared, learned):
    return {"B0":paths_with_scale(raw,dict.fromkeys(raw,1.)),
            "B0-S":paths_with_scale(raw,shared), "B0-L":paths_with_scale(raw,learned)}


def check_identity(entry, split, receipt):
    require(receipt["transforms_sha256"] == entry["transforms_sha256"] and
            {k: r["frame_ids"] for k,r in receipt["paths"].items()} == entry["split"][split],
            "VGGT and Step9 frame IDs or pose source differ")


def select_scale(raw, feats, gt, entry, out):
    """Only TRAIN. This decision is locked before any VAL feature or GT access."""
    require(set(raw) == set(gt) == set(feats) == set(entry["split"]["train"]),
            "Training split mismatch")
    target = {k:scale.Target.from_paths(raw[k],gt[k]) for k in sorted(raw)}
    fits = scale.crossfit(feats, target, cache.FEATURE_NAMES, entry["split"]["train"])
    gate = scale.gate(fits,target)
    mode = "metric" if gate["passed"] else "rotation"
    gate.update(mode=mode, input_arm="B0-L" if mode=="metric" else "B0",
                rule="B0-L beats B0-S on both pooled and median OOF RMSE, else rotation only",
                radius_ablation_used_for_selection=False, validation_used=False)
    write(out/"nested_cv.json", fits)
    write(out/"frozen_scale_model.json", fits["final"])
    write(out/"train_scale_gate.json", gate)
    save_csv(out/"scale_oof.csv", [
        dict(trajectory=k, train_target=target[k].projection, shared=fits["oof_shared"][k],
             learned=fits["oof_learned"][k], alpha=fits["folds"][k]["ridge"]["alpha"],
             raw_native_as_m_mm=1000*np.sqrt(target[k].squared_error(1.)),
             shared_mm=gate["shared"]["per_path_mm"][k], learned_mm=gate["learned"]["per_path_mm"][k])
        for k in sorted(raw)])
    return fits,gate


def verify_radius(split, raw, gt, scale_poses, folder=RADIUS):
    """Independent direct frame replay of already published numbers. No fitting."""
    scores = read(folder/"radius_results.json")["scores"][split]
    locked = read(folder/"frozen_scales.json")[split]
    model = read(folder/"radius_model.json")
    result = {}
    for name, poses in raw.items():
        t = relative(poses)[:, :3, 3]
        radius = np.sqrt(np.mean(np.sum((t-t.mean(0))**2,axis=1)))
        fold = model["folds"][name] if split == "TRAIN" else model["final"]
        f = {name: {archived.COLUMNS[0]:float(np.log(radius))}}
        value = scale.predict(fold,f)[name]
        np.testing.assert_allclose(value,locked["B0-R"][name],atol=1e-9,rtol=0)
        test = {"B0":scale_poses["B0"][name],"B0-S":scale_poses["B0-S"][name],
                "B0-R":scale.apply_scale(poses,value)}
        result[name] = {}
        for m,x in test.items():
            error = x[:,:3,3]-relative(gt[name])[:,:3,3]
            rmse = float(1e3*np.sqrt(np.mean(np.sum(error**2,axis=1))))
            np.testing.assert_allclose(rmse,scores[m]["per_path_mm"][name],atol=1e-5,rtol=0)
            result[name][m] = rmse
    return result


def run_study(stage, source, label, entry, d1_loader, out, figs, work, device):
    """Only the last scoring block may access VAL GT. Cache and D1 are read-only."""
    x,feat,receipt = source("train")
    check_identity(entry,"train",receipt)
    write(out/"cache_train.json",receipt)
    gt = label("train")
    fits,gate = select_scale(x,feat,gt,entry,out)
    train = scale_arms(x,fits["oof_shared"],fits["oof_learned"])
    direct = {"TRAIN":verify_radius("TRAIN",x,gt,train)}
    print("TRAIN scale decision",gate["mode"],"B0-S",gate["shared"]["pooled_mm"],
          "B0-L",gate["learned"]["pooled_mm"],"wins",gate["wins"],flush=True)
    mode = gate["mode"] if stage=="pilot" else "scale_only"
    if stage=="pilot":
        from . import correction
        prior = d1_loader(gt)
        models = correction.train_and_freeze(prior,train[gate["input_arm"]],gt,out,work,device,mode)
    # Standalone scale predictions use the TRAIN refit. No per-VAL refitting.
    v,vfeat,vreceipt = source("val")
    check_identity(entry,"val",vreceipt)
    write(out/"cache_val.json",vreceipt)
    fitted = read(out/"frozen_scale_model.json")
    require(fitted == fits["final"], "Scale model changed after the TRAIN decision")
    val_scales = scale.predict(fitted,vfeat)
    val = scale_arms(v,dict.fromkeys(v,fitted["shared"]),val_scales)
    write(out/"scale_predictions.json",dict(train_oof_shared=fits["oof_shared"],
                                           train_oof_learned=fits["oof_learned"],
                                           val_shared=fitted["shared"],val_learned=val_scales))
    save_csv(out/"vggt_features.csv",[dict(split=s,trajectory=k,**z[k])
                                     for s,z in (("TRAIN",feat),("VAL",vfeat)) for k in sorted(z)])
    eq, frozen_files = {}, {}
    for s,p in (("TRAIN",train),("VAL",val)):
        if stage=="pilot":
            pred,eq[s] = correction.predict(models,p[gate["input_arm"]],device,mode)
            p.update({m:pred[m] for m in ("B1","B2","B3")})
        for method,paths in p.items():
            file = work/f"{s}_{method}.npz"
            np.savez(file,**paths)
            frozen_files[file.name] = sha(file)
    write(out/"frozen_pose_manifest.json",frozen_files)
    if eq:
        write(out/"equivariance_audit.json",eq)
    # Labels for VAL are read only here. Decisions and predictions have already been saved.
    vgt = label("val")
    direct["VAL"] = verify_radius("VAL",v,vgt,val)
    write(out/"per_frame_radius_replay.json",dict(direct_rmse_mm=direct,passed=True,tolerance_mm=1e-5))
    from .scoring import evaluate
    summary = evaluate({k:relative(t) for k,t in gt.items()},train,
                       {k:relative(t) for k,t in vgt.items()},val,out,figs,mode)
    for key,method in (("shared","B0-S"),("learned","B0-L")):
        np.testing.assert_allclose(summary["TRAIN"][method]["translation_rmse_mm"],
                                   gate[key]["pooled_mm"],atol=1e-5,rtol=0)
    decision = dict(status=stage+"_complete",cell=CELL,mode=mode,scale_gate_passed=gate["passed"],
                    input_arm=summary["reference"],expand_to_nine=False,start_3dgs=False,
                    next="scientific review",scope="Replica VAL only, no independent TEST")
    write(out/"decision.json",decision)
    return decision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=["pilot","scale"],default="pilot")
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--capture",type=Path,help="Step9 office_2 directory with transforms.json")
    parser.add_argument("--cache",type=Path,help="Step14A vggt folder containing office_2")
    parser.add_argument("--d1",type=Path,help="Step12A office_2/401 D1_step8000.pt")
    args = parser.parse_args()
    target,figures = [ROOT/d/NAME/args.stage for d in ("results","figures")]
    require(not target.exists() and not figures.exists(),"Already published. Use another checkout for a repeat.")
    sibling = ROOT.parent.parent
    entry,record = assets.history(ROOT)
    capture = args.capture or Path(entry["root"])
    checkpoint = args.d1 or sibling/"LiePoseGS-step12a/6dof/outputs"/assets.D1_NAME/"formal"/CELL/"D1_step8000.pt"
    old = args.cache or sibling/"LiePoseGS-step14a/6dof/outputs"/assets.NAME/"vggt"
    required = [capture/"transforms.json"] + [
        old/assets.SCENE/s/k/f for s,ids in entry["split"].items()
        for k in ids for f in ("predictions.npz","manifest.json")]
    if args.stage == "pilot":
        required.append(checkpoint)
    missing = [p for p in required if not p.is_file()]
    if missing:
        parser.error(f"{len(missing)} required inputs unavailable. Check --cache, --capture and --d1. First: {missing[0]}")
    versions = dict(numpy=np.__version__)
    if args.stage=="pilot":
        import torch
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        versions.update(torch=str(torch.__version__),cuda=torch.version.cuda,device=args.device)
        if args.device.startswith("cuda"):
            require(torch.cuda.is_available(),"CUDA unavailable")
            versions["gpu"] = torch.cuda.get_device_name(torch.device(args.device))
    runs = ROOT/"outputs"/NAME/"runs"
    runs.mkdir(parents=True,exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=runs,prefix=args.stage+"_"))
    print("Private work directory",work,flush=True)
    out,figs = work/"results",work/"figures"
    out.mkdir()
    files = sorted(Path(__file__).resolve().parent.glob("*.py"))
    files.extend(ROOT/"scripts"/"step14a"/f for f in ("assets.py","train.py","model.py","metrics.py","vggt.py"))
    files.extend(ROOT/"src"/f for f in ("cameras/se3.py","se3_deeplie_v1/representation.py","se3_deeplie_v1/losses.py"))
    write(out/"protocol.json",dict(cell=CELL,source_commit=SOURCE,stage=args.stage,versions=versions,
                                  feature_definition=cache.FEATURE_DEFINITION,
                                  code_sha256={str(f.relative_to(ROOT)):sha(f) for f in files},
                                  training_source="TRAIN OOF",test=False,replica_in_vggt_training=True))

    def load_d1(gt):
        d1 = assets.load_d1(checkpoint,record,gt)
        write(out/"d1_receipt.json",record)
        return d1

    result = run_study(args.stage,lambda s:cache.load_split(old,HISTORY,s),
                       lambda s:assets.labels(capture,entry,s),entry,load_d1,out,figs,work,args.device)
    published=[]
    for src,dst,extensions in ((out,target,{".json",".csv",".md"}),(figs,figures,{".pdf",".png"})):
        dst.mkdir(parents=True,exist_ok=False)
        for f in sorted(src.iterdir()):
            require(f.is_file() and not f.is_symlink() and f.suffix in extensions, "Unexpected publication")
            shutil.copyfile(f,dst/f.name)
            published.append(str((dst/f.name).relative_to(ROOT.parent)))
    write(work/"published.json",published)
    if os.getenv("STEP14AS_PATHS"):
        Path(os.environ["STEP14AS_PATHS"]).write_text("\n".join(published)+"\n")
    print(result,flush=True)


if __name__ == "__main__":
    main()
