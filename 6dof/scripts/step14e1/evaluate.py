"""Frozen, known-camera reconstruction diagnostics. Never import this module in a trainer."""

import argparse
import functools
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

# The root checkout also contains a 3DoF src.gs namespace.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.gs.gaussian_model import GaussianModel
from src.gs.losses import psnr, ssim
from src.gs.perceptual import make_lpips
from src.gs.renderer_6dof import render_gaussians
from step14a.assets import read, require, sha, write
from step14a.metrics import errors
from .history_audit import anchor_rms, train_reference
from .paths import DR, R, W, exclusive
from .sim3 import Similarity, fit, pose_metrics


PROTOCOLS = ("P0", "P1", "P2", "P2_shared")


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


def cuda(array):
    return torch.as_tensor(array, device="cuda", dtype=torch.float32)


@functools.lru_cache(maxsize=1)
def _metric():
    metric, provenance = make_lpips("cuda", Path.home() / ".cache/torch/hub/checkpoints/vgg16-397923af.pth")
    archived = read(DR / "score_audit.json")["metric"]
    for key in ("vgg_sha256", "lpips_sha256"):
        require(provenance[key] == archived[key], f"Perceptual weights changed: {key}")
    return metric, provenance


@functools.lru_cache(maxsize=1)
def _reference():
    """All access to reference RGB and query metadata is confined to frozen diagnostics."""
    split, frames, ids, tracks, world_train, k = train_reference()
    metadata, rgb = {}, {}
    for part in ("train", "val"):
        rows, images = [], []
        for name, seq in sorted(split["split"][part].items()):
            for j, frame in enumerate(seq):
                f = frames[frame]
                require((f["split"], f["trajectory_id"], f["trajectory_frame"]) == (part, name, j), "Order changed")
                rows.append(dict(index=len(rows), trajectory=name, frame=frame, within=j))
                image = Path(split["root"]) / f["rgb"]
                require(sha(image) == f["rgb_sha256"], f"Changed capture {image.name}")
                with Image.open(image) as im:
                    images.append(np.asarray(im.convert("RGB")))
        metadata[part] = rows
        rgb[part] = np.stack(images)
    world_query = np.asarray([frames[row["frame"]]["T_c2w"] for row in metadata["val"]])
    base = np.linalg.inv(world_train[0])
    gt, query = base @ world_train, base @ world_query
    audit = read(DR / "score_audit.json")
    require(digest(query) == audit["gt_query_sha"], "Changed query pose ordering")
    require(digest(rgb["val"].astype("f") / 255) == audit["val_image_sha"], "Changed VAL references")
    return ids, tracks, gt, query, k, rgb, metadata


def gauges(gt, endpoint, shared, tracks):
    """Fit exclusively on 210 TRAIN centres. Return mappings from model to GT."""
    require(gt.shape == endpoint.shape == shared.shape == (210, 4, 4), "Expected 210 TRAIN cameras")
    p1 = anchor_rms(gt, tracks) / anchor_rms(shared, tracks)
    return {
        "P0": Similarity(1.0, np.eye(3), np.zeros(3)),
        "P1": Similarity(p1, np.eye(3), np.zeros(3)),
        "P2": fit(endpoint[:, :3, 3], gt[:, :3, 3]),
        "P2_shared": fit(shared[:, :3, 3], gt[:, :3, 3]),
    }


def _pose_records(name, initial, endpoint, gt, tracks, ids, maps):
    overall, cases, records = {}, [], []
    for protocol, transform in maps.items():
        cams = transform.poses(endpoint)
        aligned_init = transform.poses(initial)
        absolute = pose_metrics(cams, gt, tracks)
        overall[protocol] = dict(**absolute, units_per_m=1.0 / transform.scale)
        t, r = errors(gt, cams)
        dt, dr = errors(aligned_init, cams)
        for track in list(dict.fromkeys(tracks)):
            mask = tracks == track
            cases.append(dict(method=name, protocol=protocol, trajectory=track,
                              **pose_metrics(cams[mask], gt[mask], tracks[mask])))
        for idx, frame in enumerate(ids):
            records.append(dict(method=name, protocol=protocol, frame=frame, trajectory=tracks[idx],
                                centre_error=t[idx], rotation_error_deg=r[idx], change_t=dt[idx], change_r_deg=dr[idx],
                                x=cams[idx, 0, 3], y=cams[idx, 1, 3], z=cams[idx, 2, 3]))
    return overall, cases, records


def _images(render_batch, metric, poses, k, images, identities, part, protocol, method, dest):
    n, h, w, channels = images.shape
    require(len(poses) == len(identities) == n and channels == 3 and images.dtype == np.uint8, "RGB mismatch")
    if k.shape == (3, 3):
        k = np.repeat(k[None], n, axis=0)
    require(k.shape == (n, 3, 3), "Expected per-view K")
    poses_gpu, intrinsics = cuda(poses), cuda(k)
    rows = []
    chunk = 2 if w > 160 else 12
    # Render individual views identically to Step14D. Batch only the VGG feature extractor.
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        target = cuda(images[start:end]) / 255
        batch, scores, indices = [], [], []
        for i in range(start, end):
            row = dict(method=method, protocol=protocol, resolution=f"{w}x{h}", split=part, **identities[i])
            rows.append(row)
            try:
                torch.cuda.synchronize()
                tick = time.perf_counter()
                pred, alpha = render_batch(poses_gpu[i:i + 1], intrinsics[i:i + 1], w, h)
                torch.cuda.synchronize()
                row["render_ms"] = 1000 * (time.perf_counter() - tick)
                require(pred.shape == (1, h, w, 3) and alpha.numel() == h * w, "Render resolution mismatch")
                require(bool(torch.isfinite(pred).all() & torch.isfinite(alpha).all()), "Nonfinite render")
                pred = pred.clamp(0, 1)
                obs = target[i - start:i - start + 1]
                scores.append(torch.stack([psnr(pred, obs), ssim(pred, obs), alpha.mean(),
                                           (alpha > 0.5).float().mean(), alpha.max()]))
                batch.append(pred)
                indices.append(i)
            except Exception as exc:
                row.update(status="failed", error=repr(exc))
        if not batch:
            continue
        x = torch.cat(batch)
        y = target[[i - start for i in indices]]
        if dest is not None:
            dest[indices] = x.cpu().numpy()
        try:
            perceptual = metric(x.permute(0, 3, 1, 2) * 2 - 1, y.permute(0, 3, 1, 2) * 2 - 1).reshape(len(batch))
            out = torch.cat([torch.stack(scores), perceptual[:, None]], dim=1).cpu().numpy()
            for i, (peak, structural, mean, fraction, high, lp) in zip(indices, out):
                if np.isfinite([peak, structural, mean, fraction, high, lp]).all():
                    rows[i].update(status="ok", error="", psnr=float(peak), ssim=float(structural), lpips=float(lp),
                                   alpha_mean=float(mean), alpha_gt_half=float(fraction), blank=bool(high == 0),
                                   low=bool(mean < 0.1))
                else:
                    rows[i].update(status="failed", error="Nonfinite image score")
        except Exception as exc:
            for i in indices:
                rows[i].update(status="failed", error=repr(exc))
    return rows


def _means(rows):
    # Never report a mean over a subset of successful images.
    failures = sum(row["status"] != "ok" for row in rows)
    out = dict(views=len(rows), failures=failures)
    if failures == 0:
        for key in ("psnr", "ssim", "lpips", "alpha_mean", "alpha_gt_half", "render_ms"):
            out[key] = float(np.mean([row[key] for row in rows]))
        for key in ("blank", "low"):
            out[key] = sum(row[key] for row in rows)
        out["nonempty_fraction"] = 1 - out["blank"] / len(rows)
        out["covered_fraction"] = 1 - out["low"] / len(rows)
    return out


def _trajectories(rows):
    return [dict(method=rows[0]["method"], split=rows[0]["split"], protocol=rows[0]["protocol"],
                 resolution=rows[0]["resolution"], trajectory=track,
                 **_means([r for r in rows if r["trajectory"] == track]))
            for track in dict.fromkeys(r["trajectory"] for r in rows)]


def _resolutions(k, train_rgb, highres_val, gt_k, rgb, metadata, protocols):
    h, w = train_rgb.shape[1:3]
    if (h, w) == (120, 160):
        np.testing.assert_array_equal(train_rgb, rgb["train"])
    else:
        require((h, w) == (480, 640), "Unsupported native resolution")
    rescale = np.diag([160 / w, 120 / h, 1])
    yield "160x120", rescale @ k, gt_k, rgb["train"], rgb["val"], protocols
    if highres_val is not None:
        with np.load(Path(highres_val).with_name("highres_train.npz"), allow_pickle=False) as source:
            np.testing.assert_array_equal(source["ids"].ravel(), [r["frame"] for r in metadata["train"]])
            high_train = source["rgb"]
        require(high_train.shape == (210, 480, 640, 3), "Expected native TRAIN references")
        if w == 640:
            np.testing.assert_array_equal(high_train, train_rgb)
        with np.load(highres_val, allow_pickle=False) as source:
            np.testing.assert_array_equal(source["ids"].ravel(), [r["frame"] for r in metadata["val"]])
            images = source["rgb"]
            val_k = source["K"]
        require(images.shape == (45, 480, 640, 3), "Native VAL image mismatch")
        native = np.diag([4., 4., 1.])
        np.testing.assert_allclose(val_k, np.broadcast_to(native @ gt_k, val_k.shape), rtol=1e-5, atol=1e-5)
        yield "640x480", native @ rescale @ k, val_k, high_train, images, ("P2", "P2_shared")


@torch.no_grad()
def evaluate(name, render_batch, c2w, initial, shared, K, train_rgb, *, highres_val=None, ids=None,
             protocols=PROTOCOLS, prefix=None, provenance=None):
    """The renderer receives CUDA FP32 C2W and K arrays and returns NHWC RGB and alpha."""
    prefix = prefix or name
    if Path(prefix).name != prefix or (R / f"{prefix}_audit.json").exists():
        raise FileExistsError(f"Unsafe or completed evaluation {prefix}")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.cuda.reset_peak_memory_stats()
    tick = time.perf_counter()
    metric, metric_info = _metric()
    train_ids, tracks, gt, query, gt_k, rgb, metadata = _reference()
    if ids is not None:
        np.testing.assert_array_equal(np.asarray(ids).ravel(), train_ids)
    require(np.isfinite(K).all() and np.shape(K) in ((3, 3), (210, 3, 3)), "Invalid K")
    for cams in (c2w, initial, shared):
        require(cams.shape == gt.shape and np.isfinite(cams).all(), "Expected all TRAIN C2W")
        np.testing.assert_allclose(cams[:, 3], np.tile([0, 0, 0, 1], (len(gt), 1)), atol=1e-5)
        np.testing.assert_allclose(np.linalg.det(cams[:, :3, :3]), 1, atol=1e-4)
    mapping = gauges(gt, c2w, shared, tracks)
    overall, pose_traj, pose_frames = _pose_records(name, initial, c2w, gt, tracks, train_ids, mapping)
    frames, trajectories, summary, files = [], [], [], {}
    for res, train_k, val_k, train_img, val_img, modes in _resolutions(
        K, train_rgb, highres_val, gt_k, rgb, metadata, protocols
    ):
        train = _images(render_batch, metric, c2w, train_k, train_img, metadata["train"], "train", "TRAIN", name, None)
        frames.extend(train)
        trajectories.extend(_trajectories(train))
        train_scores = _means(train)
        captures = {"GT": val_img.astype("f") / 255, "ids": np.array([r["frame"] for r in metadata["val"]])}
        for protocol in modes:
            transform = mapping[protocol]
            poses = transform.inverse().poses(query)
            np.testing.assert_allclose(transform.poses(poses), query, rtol=1e-9, atol=1e-9)
            captures[protocol] = np.full(val_img.shape, np.nan, dtype=np.float32)
            val = _images(render_batch, metric, poses, val_k, val_img, metadata["val"], "val", protocol,
                          name, captures[protocol])
            frames.extend(val)
            trajectories.extend(_trajectories(val))
            scores = _means(val)
            row = dict(method=name, resolution=res, protocol=protocol, **scores,
                       **{"train_" + k: v for k, v in train_scores.items()}, **overall[protocol])
            if not scores["failures"] and not train_scores["failures"]:
                for key in ("psnr", "ssim", "lpips"):
                    row[f"gap_{key}"] = train_scores[key] - scores[key]
            summary.append(row)
            print(name, res, protocol, "train", train_scores.get("psnr"), "val", scores.get("psnr"),
                  "SSIM", scores.get("ssim"), "LPIPS", scores.get("lpips"), "empty", scores.get("blank"), flush=True)
        path = W / f"{prefix}_val_{res}.npz"
        if res == "640x480":
            # Keep all scores at FP32. Only the saved visualization cache is compressed to half.
            captures = {key: image if key == "ids" else image.astype(np.float16)
                        for key, image in captures.items()}
        exclusive(path, **captures)
        files[res] = dict(path=str(path), sha256=sha(path), bytes=path.stat().st_size,
                          display_dtype=str(captures["GT"].dtype))
    tables = dict(summary=summary, frames=frames, trajectory=trajectories, pose=pose_frames, pose_trajectory=pose_traj)
    for kind, rows in tables.items():
        pd.DataFrame(rows).to_csv(R / f"{prefix}_{kind}.csv", index=False, mode="x")
    failures = [r for r in frames if r["status"] != "ok"]
    audit = dict(method=name, gpu=torch.cuda.get_device_name(), inputs=provenance, metric=metric_info,
                 frozen=True, fitting="TRAIN only, prediction to GT, inverse to query", transforms={
                     p: m.as_dict() for p, m in mapping.items()
                 }, shared_centres_sha256=digest(shared[:, :3, 3]), train_ids_sha256=digest(train_ids),
                 endpoint_sha256=digest(c2w), query_sha256=digest(query), validation_images_sha256=digest(rgb["val"]),
                 rows=len(frames), failures=failures, renders=files, duration_s=time.perf_counter() - tick,
                 peak_mib=torch.cuda.max_memory_allocated() / 2**20)
    write(R / f"{prefix}_audit.json", audit)
    require(not failures, f"Render failure, retained ledger in {prefix}_frames.csv")
    return tables


def frozen_renderer(state):
    if "adaptive" in state:
        from .adaptive import restore_values
        values = restore_values(state["adaptive"], state["step"])
    else:
        params = state["gaussians"]
        model = GaussianModel(params["xyz"], params["color"].sigmoid(), params["log_scale"].exp())
        model.load_state_dict(params, strict=True)
        model.eval().requires_grad_(False)
        values = model.values()

    def render(cameras, k, width, height):
        return render_gaussians(values, cameras, k, width, height)[:2]

    return render


def _main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--name", required=True)
    args.add_argument("--checkpoint", required=True, type=Path)
    args.add_argument("--scene", required=True, type=Path)
    args.add_argument("--shared", type=Path, help="Scene NPZ supplying the common initial camera centres")
    args.add_argument("--native", type=Path, help="Native 640x480 held-out archive")
    opt = args.parse_args()
    sources = [opt.scene, opt.checkpoint, opt.shared, opt.native]
    if opt.native is not None:
        sources.append(opt.native.with_name("highres_train.npz"))
    hashes = {str(path): sha(path) for path in sources if path is not None}
    state = torch.load(opt.checkpoint, map_location="cuda", weights_only=True)
    with np.load(opt.scene, allow_pickle=False) as scene:
        ids, initial, k, rgb = [scene[key] for key in ("ids", "c2w", "K", "rgb")]
    shared = initial
    if opt.shared is not None:
        with np.load(opt.shared, allow_pickle=False) as family:
            np.testing.assert_array_equal(family["ids"], ids)
            shared = family["c2w"]
    evaluate(opt.name, frozen_renderer(state), state["c2w"].cpu().numpy(), initial, shared,
             k, rgb, highres_val=opt.native, ids=ids, provenance=hashes)
    for path, check in hashes.items():
        require(sha(path) == check, f"Input drift during evaluation: {path}")


if __name__ == "__main__":
    _main()
