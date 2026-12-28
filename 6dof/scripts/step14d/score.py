"""Independent known-camera NVS evaluator. No gradients, fitting or checkpoint search."""

import time
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import torch
from PIL import Image
from .common import W, OUT, RUNS, Path, read, write, split, sha, require, digest
from .collect import sealed
from .initialize import artifact
from .train import gaussian, render_gaussians
from src.gs.losses import psnr, ssim
from src.gs.perceptual import make_lpips
from .pose import evaluate


def capture():
    sealed()
    s = split()
    root = Path(s["root"])
    path = root / "transforms.json"
    require(sha(path) == s["transforms_sha256"], "Changed target camera file")
    m = read(path)
    frames = {f["frame_id"]: f for f in m["frames"]}
    K = np.array(m["K"])
    assert "OpenCV" in m["coordinate_convention"] and K.shape == (3, 3)
    gt = {}
    rows = []
    val = []
    for part in ("train", "val"):
        poses = []
        for n, ids in sorted(s["split"][part].items()):
            for j, i in enumerate(ids):
                f = frames[i]
                assert (f["trajectory_id"], f["split"], f["trajectory_frame"]) == (
                    n,
                    part,
                    j,
                )
                poses.append(f["T_c2w"])
                if part == "val":
                    p = root / f["rgb"]
                    assert sha(p) == f["rgb_sha256"]
                    val.append(np.array(Image.open(p).convert("RGB")))
                    rows.append(dict(index=len(rows), trajectory=n, frame=i, within=j))
        gt[part] = np.array(poses, dtype=np.float64)
    assert len(rows) == 45 and len(gt["train"]) == 210
    base = np.linalg.inv(gt["train"][0])
    return (
        base @ gt["train"],
        base @ gt["val"],
        K,
        np.array(val).astype("f") / 255,
        rows,
    )


def baseline(p):
    return float(np.mean(np.sum((p[:15, :3, 3] - p[0, :3, 3]) ** 2, axis=1)) ** 0.5)


def score_views(pred, target, metric):
    return dict(
        psnr=float(psnr(pred, target)),
        ssim=float(ssim(pred, target)),
        lpips=float(
            metric(
                pred.permute(0, 3, 1, 2) * 2 - 1, target.permute(0, 3, 1, 2) * 2 - 1
            ).mean()
        ),
    )


def cuda(x):
    return torch.as_tensor(x, dtype=torch.float32, device="cuda")


@torch.no_grad()
def main():
    frozen = sealed()
    now = datetime.now(timezone.utc).isoformat()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    train, query, K, images, rows = capture()
    scene = np.load(W / "scene.npz")
    calib = {g: baseline(scene[g + "0"]) / baseline(train) for g in "AB"}
    assert all(0 < a < 100 for a in calib.values())
    print("TRAIN ratio units/m", calib, "GT K", K, flush=True)
    evaluate(train, K)
    metric, provenance = make_lpips(
        "cuda", Path.home() / ".cache/torch/hub/checkpoints/vgg16-397923af.pth"
    )
    rgb = cuda(images)
    k = cuda(K)
    results = dict(primary=[], sensitivity=[])
    renders = {"GT": images}
    for name in RUNS:
        state = torch.load(
            frozen["runs"][name]["path"], map_location="cuda", weights_only=True
        )
        model = gaussian(state["gaussians"]).eval().requires_grad_(False)
        values = model.values()
        for mode, factor in [("primary", 1.0), ("sensitivity", calib[name[2]])]:
            q = query.copy()
            q[:, :3, 3] *= factor
            cameras = cuda(q)
            out = []
            for i, row in enumerate(rows):
                info = dict(method=name, **row, units_per_m=factor)
                try:
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    pred, alpha, _ = render_gaussians(values, cameras[i], k, 160, 120)
                    torch.cuda.synchronize()
                    ms = (time.perf_counter() - start) * 1000
                    pred = pred.clamp(0, 1)
                    scores = score_views(pred, rgb[i : i + 1], metric)
                    require(
                        all(np.isfinite(x) for x in scores.values())
                        and torch.isfinite(alpha).all(),
                        "Nonfinite render or metric",
                    )
                    info.update(
                        status="ok",
                        **scores,
                        alpha_mean=float(alpha.mean()),
                        alpha_gt_half=float((alpha > 0.5).float().mean()),
                        render_ms=ms,
                        error=""
                    )
                    out.append(pred[0].cpu().numpy())
                except Exception as exc:
                    info.update(status="failed", error=repr(exc))
                results[mode].append(info)
            if mode == "primary":
                renders[name] = np.array(out)
        print(name, len(out), flush=True)
    for mode, records in results.items():
        frame = pd.DataFrame(records)
        path = "per_view_nvs" if mode == "primary" else "sensitivity_views"
        frame.to_csv(OUT / (path + ".csv"), index=False)
    failed = [x for r in results.values() for x in r if x["status"] != "ok"]
    write(
        OUT / "score_audit.json",
        dict(
            start_utc=now,
            seal_sha256=sha(OUT / "frozen_manifest.json"),
            K=K.tolist(),
            sensitivity_units_per_m=calib,
            train_anchor_RMS_m=baseline(train),
            gt_query_sha=digest(query),
            val_image_sha=digest(images),
            metric=provenance,
            failures=failed,
            targets=len(rows),
            runs=len(RUNS),
            scoring_only=True,
            query_refinement=False,
            train_gt_in_mapper=False,
        ),
    )
    require(not failed, "Failures in score ledger, no selective averaging")
    np.savez(W / "renders.npz", **renders)
    write(OUT / "render_manifest.json", artifact(W / "renders.npz"))
    sealed()


if __name__ == "__main__":
    main()
