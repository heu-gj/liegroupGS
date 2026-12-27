"""One fixed office_2/401 pilot. No nine-cell or 3DGS launch path."""
import argparse
import gc
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

from . import assets as a
from . import metrics, vggt
from .assets import CELL, D1_NAME, NAME, SCENE, read, require, sha, write


def protocol(out):
    from .train import BATCH, CLIP, LR, PILOT, SMOKE
    scripts = Path(__file__).resolve().parent
    six = scripts.parents[1]
    verified = sorted(scripts.glob("*.py")) + [six / "src" / path for path in (
        "cameras/se3.py", "se3_deeplie_v1/representation.py", "se3_deeplie_v1/losses.py")]
    write(out / "training_protocol.json", dict(
        code_sha256={str(f.relative_to(six)): sha(f) for f in verified},
        name=NAME, cell=CELL, branch="exp/step14a-vggt-deeplie-pose-refinement",
        capture="Step9 OpenCV c2w, SHA-locked transforms and per-frame RGB",
        splits=dict(train=14, val=3), frames_per_path=15, test=False, replica_in_vggt_training=True,
        image_input="one full path of ordered RGB only, frozen official VGGT, no GT inputs",
        smoke_inference=["train/traj_000", "val/traj_006"], independent_reference="inv(T0) @ Ti",
        scale_rule="TRAIN-only gate before any optimization. SE3 and Sim3 fits diagnostic only",
        scale_limits=dict(per_path=[.8, 1.25], median=[1/1.1, 1.1], max_q3_over_q1=1.1),
        smoke=SMOKE, pilot=PILOT, selection="fixed final step, pilot restarts from D1 after all smoke gates",
        optimizer="fresh Adam", lr=LR, clip_l2=CLIP, dtype="float32", tf32=False, batch_paths=BATCH,
        schedule="PCG64 seed 401, choose 4 distinct TRAIN IDs per step in sorted index space, paired",
        gt_policy="TRAIN for D1 checks, scale audit and supervision. VAL labels only after frozen inference",
        stop_after_pilot=True, automatic_expansion=False, renderer=False))
    write(out / "correction_model_architecture.json", dict(
        D1="Step12A kind C, step8000, 16D, original TRAIN normalizer, decoder retained",
        chart="Trans(TRAIN centroid) @ inv(T0) @ Ti", gauge="S=exp(K-K^T)",
        structured_action="S (I4 kron A g A^-1) S^T", action_input="Qj @ inv(Qi)",
        local_update="T_hat = T @ exp([rho,phi]^), first delta exactly zero",
        equivariance="Q(H T)=Q(T), invariant body twist, Correct(H T)=H Correct(T)",
        features="12 normalizer, 16 latent, 12 x (6 body, 16 predicted minus actual latent, valid mask)",
        head=[304,64,64,6], activation="SiLU", output="4 * units * tanh(logits / 4)",
        context="both signs of k=1,2,3,5,8,10, only within-trajectory",
        B0="raw VGGT, no learned update",
        B1="D1 encoder with initial S folded in, decoded as in D1, residual motion MLP 22-16-16, no group action",
        B2="structured group action, only adjacent supervision for motion and latent",
        B3="structured group action, balanced six-horizon supervision",
        train_parameters=dict(B1=36575, B2=36055, B3=36055),
        inference_parameters=dict(B1=30742, B2=30222, B3=30222)))
    write(out / "loss_definition.json", dict(
        units=dict(translation_m=.05, rotation_deg=5), horizons=list(metrics.HORIZONS),
        pose="mean normalized squared translation and SO(3) geodesic errors, omit fixed frame",
        motion="normalized squared Log(inv(h_gt) @ h_hat), h=inv(Ti) @ Tj, mean within then over k",
        latent="mean over k of mean squared latent prediction residual using GT motion only in TRAIN loss",
        corr="mean normalized squared body twist excluding the locked first frame",
        reconstruction="original D1 translation and two-column rotation reconstruction on clean TRAIN chart",
        metric="smooth L1 between squared latent and physical embedding distances on adjacent clean pairs",
        variance_floor="relu(0.01 - mean coordinate variance)",
        weights="TRAIN-only initial full-batch gradient L2 ratio ||grad(pose)||/||grad(term)||, "
                "inactive hinge shares metric coefficient. Exact norms and coefficients saved for each arm"))


def infer(adapter, groups, entry, cache, out):
    # First two calls are a one-path smoke per split with no reference labels.
    first = [(s, next(iter(groups[s]))) for s in ("train", "val")]
    paths = first + [(s, k) for s in groups for k in groups[s] if (s, k) not in first]
    raw = {"train": {}, "val": {}}
    records = {s: dict(split=s.upper(), transforms_sha256=entry["transforms_sha256"], paths={},
                       coordinate_transform="invert OpenCV w2c, use inv(c2w[0]) @ c2w independently",
                       source="frozen official VGGT, RGB only") for s in raw}
    for i, (split, key) in enumerate(paths):
        folder = cache / SCENE / split / key
        x = metrics.checked(adapter.predict(groups[split][key], folder))
        raw[split][key] = x
        receipt = read(folder / "manifest.json")
        records[split]["paths"][key] = dict(frame_ids=entry["split"][split][key],
                                            cache_manifest_sha256=sha(folder / "manifest.json"), **receipt)
        write(out / f"vggt_{split}_pose_manifest.json", records[split])
        print(f"VGGT {i+1}/{len(paths)} {split}/{key}", flush=True)
        if i == 1:
            write(out / "vggt_rgb_smoke.json", dict(paths=first, passed=True, gt_used=False))
    return raw, records


def stop(out, status, detail, **facts):
    write(out / "decision.json", dict(status=status, cell=CELL, automatic_expansion=False,
                                      start_3dgs=False, detail=detail, **facts))
    (out / "diagnosis.md").write_text(
        "# Step14A · office_2 / seed401\n\n" + detail + "\n\n"
        "历史 D1 没有专用位姿修正头。正式实验必须从核验过的权重开始，"
        "先审计 TRAIN 尺度，再依次运行 100 步 Smoke 和独立初始化的 1000 步 Pilot。"
        "本次没有完成四组真实位姿比较，不能判断修正收益、等变误差或下游价值。\n\n"
        "VGGT 训练数据包含 Replica，具体帧重叠未知。本实验只报告 TRAIN 和 VAL，"
        "不声称独立 TEST 或零样本泛化。\n", encoding="utf-8")


def execute(args, root, out, figs, work):
    protocol(out)
    entry, archive = a.history(root)
    capture = args.capture or Path(entry["root"])
    checkpoint = args.d1 or root.parent.parent / "LiePoseGS-step12a" / "6dof/outputs" / D1_NAME / "formal" / CELL / "D1_step8000.pt"
    errors = []
    groups = d1 = gt = None
    try:
        groups = a.capture_paths(capture, entry)
        gt = a.labels(capture, entry, "train")
    except Exception as exc:
        errors.append("Step9 capture: " + (str(exc) if not isinstance(exc, FileNotFoundError)
                                         else "missing frozen office_2 transforms or RGB"))
    try:
        if not checkpoint.is_file():
            errors.append("Step12A: D1_step8000.pt unavailable")
        elif gt is not None:
            d1 = a.load_d1(checkpoint, archive, gt)
        else:
            archive["observed_checkpoint_sha256"] = sha(checkpoint)
            require(archive["observed_checkpoint_sha256"] == archive["matched_archived_records"][CELL]["checkpoint_sha256"],
                    "D1 SHA-256 mismatch")
    except Exception as exc:
        archive["load_error"] = str(exc)
        errors.append("Step12A: " + str(exc))
    write(out / "checkpoint_manifest.json", archive)
    try:
        adapter = vggt.preflight(args.vggt_repo, args.weights, out, args.device)
    except Exception as exc:
        errors.append(str(exc))
    write(out / "preflight.json", dict(cell=CELL, matched_archived_pairs=9, expected_split=entry["split"],
                                      expected_transforms_sha256=entry["transforms_sha256"],
                                      capture_verified=groups is not None, d1_verified=archive["file_verified"],
                                      blockers=errors))
    if errors:
        stop(out, "blocked_preflight", "预检未通过，真实 VGGT 推理和修正训练尚未启动。\n\n" +
             "\n".join("- " + e for e in errors), real_inference=False, training_started=False)
        return 2
    if args.preflight_only:
        stop(out, "ready", "服务器预检已通过，本次只核验资产和运行环境。", real_inference=False, training_started=False)
        return 0

    import torch
    from . import train
    from .plots import make_figures
    from .report import diagnose
    raw, records = infer(adapter, groups, entry, args.cache or root / "outputs" / NAME / "vggt", out)
    del adapter
    gc.collect()
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()
    a.export_labels(work / "gt" / "train", records["train"], gt)
    write(out / "vggt_train_pose_manifest.json", records["train"])
    gate = metrics.scale_audit(gt, raw["train"], out)
    if not gate["allow_training"]:
        from .scale_review import diagnose_scale
        review = diagnose_scale(gt, raw["train"], out)
        # B0 is the only frozen model at this stop. No fit is fed back to any method.
        vgt = a.labels(capture, entry, "val")
        a.export_labels(work / "gt" / "val", records["val"], vgt)
        write(out / "vggt_val_pose_manifest.json", records["val"])
        audit = metrics.scale_audit(gt, raw["train"], out, val_gt=vgt, val_raw=raw["val"])
        from .plots import baseline_report
        baseline_report(gt, vgt, raw, out, figs)
        val = list(audit["VAL"].values())
        t, r = [float(np.sqrt(np.mean([row["raw"][k]**2 for row in val])))
                for k in ("translation_rmse_mm", "rotation_rmse_deg")]
        stop(out, "pause_for_scale_review",
             f"TRAIN 尺度超出预设范围，已暂停六自由度训练。B0 在 VAL 上按每单位 1 米比较，"
             f"首帧归一化后的平移 RMSE 为 {t:.3f} mm，旋转 RMSE 为 {r:.4f}°。"
             "尺度不明时前者只表示数值偏差。逐轨迹刚体和 Sim(3) 拟合仅作诊断。\n\n"
             + "\n".join("- " + reason for reason in gate["reasons"]) +
             "\n\n" + review + "若轨迹间变化明显，"
             "单独评估 RGB 尺度预测或仅旋转修正。禁止逐条用 VAL GT 校准。",
             real_inference=True, training_started=False, train_scale_statistics=gate["train_scale_statistics"],
             val_b0_one_unit_as_meter_rmse_mm=t, val_b0_rmse_deg=r)
        return 3
    ck = work / "checkpoints"
    result = train.train(d1, raw["train"], gt, out, ck, args.device)
    archive["new_checkpoints"] = {phase: {m: {k: v[k] for k in ("checkpoint","sha256","model_sha256")}
                                           for m, v in info["arms"].items()} for phase, info in result.items()}
    write(out / "checkpoint_manifest.json", archive)
    models = train.frozen(d1, result, ck, args.device)
    preds, eq = {}, {}
    for s in ("train", "val"):
        preds[s], eq[s.upper()] = train.predict(models, raw[s], args.device)
        for m, paths in preds[s].items():
            np.savez(work / f"{s}_{m}_c2w.npz", **paths)
    write(out / "equivariance_audit.json", eq)
    vgt = a.labels(capture, entry, "val")
    a.export_labels(work / "gt" / "val", records["val"], vgt)
    write(out / "vggt_val_pose_manifest.json", records["val"])
    metrics.scale_audit(gt, raw["train"], out, val_gt=vgt, val_raw=raw["val"])
    summary = metrics.evaluate(gt, preds["train"], vgt, preds["val"], out)
    make_figures(vgt, preds["val"], figs)
    decision = diagnose(out, summary)
    decision.update(status="pilot_complete", cell=CELL, automatic_expansion=False, start_3dgs=False)
    write(out / "decision.json", decision)
    return 0


def main():
    base = Path.home() / ".cache/lieposegs"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--vggt-repo", type=Path, default=os.getenv("VGGT_REPO", base / "vggt"))
    parser.add_argument("--weights", type=Path, default=os.getenv("VGGT_WEIGHTS", base / "model.safetensors"))
    parser.add_argument("--capture", type=Path, help="Directory with the exact frozen Step9 transforms.json")
    parser.add_argument("--d1", type=Path, help="Step12A D1_step8000.pt for office_2/401")
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    target, figures = root / "results" / NAME, root / "figures" / NAME
    if args.preflight_only:
        target /= "preflight"
    previous = target / "decision.json"
    if previous.exists() and read(previous)["status"] == "pilot_complete":
        raise RuntimeError("Completed pilot already archived. Use a separate worktree for replication.")
    import torch
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    run_dir = root / "outputs" / NAME / "runs"
    run_dir.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=run_dir, prefix="office_2_seed401_"))
    out, figs = work / "results", work / "figures"
    out.mkdir()
    print(f"Local run directory: {work}", flush=True)
    try:
        status = execute(args, root, out, figs, work)
    except Exception as exc:
        stop(out, "failed", f"程序中止。{type(exc).__name__}，请查阅服务器运行日志。")
        raise
    # Keep local errors isolated. A failed retry must not mix new and stale results.
    if status in (0, 3):
        target.mkdir(parents=True, exist_ok=True)
        # Copy only small published products, never caches, checkpoints or raw observations.
        files = []
        for src, dst, types in ((out, target, {".csv",".json",".md"}), (figs, figures, {".pdf",".png"})):
            for f in sorted(src.glob("*")):
                if f.is_file() and f.suffix in types:
                    dst.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(f, dst / f.name)
                    files.append(str((dst / f.name).relative_to(root.parent)))
        write(work / "published.json", files)
        if os.getenv("STEP14A_PATHS"):
            Path(os.environ["STEP14A_PATHS"]).write_text("\n".join(files) + "\n")
    print(read(out / "decision.json"), flush=True)
    return status


if __name__ == "__main__":
    sys.exit(main())
