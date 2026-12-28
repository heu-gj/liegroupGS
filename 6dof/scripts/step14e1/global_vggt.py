"""One official VGGT forward per scene, variable-length, TRAIN RGB only."""
import argparse
import gc
import os
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from step14a.assets import read, sha, write
from step14a.vggt import preflight, to_c2w
from .vggt_audit import REPO, WEIGHTS, OUT, W, input_rows, resize_k


def rgb_files(level, rows, stage):
    ids = np.array([r[1] for r in rows])
    paths = [r[2] for r in rows]
    if level == "high":
        if sha(W / "highres_train.npz") != read(OUT / "highres_capture.json")["output"]["train"]["sha256"]:
            raise ValueError("High resolution TRAIN digest changed")
        with np.load(W / "highres_train.npz") as z:
            np.testing.assert_array_equal(z["ids"], ids)
            rgb = z["rgb"]
        assert rgb.shape == (len(ids), 480, 640, 3) and rgb.dtype == np.uint8
        stage.mkdir(parents=True)
        paths = []
        for number, image in zip(ids, rgb, strict=True):
            p = stage / f"{number:06d}.png"
            Image.fromarray(image).save(p, compress_level=1)
            paths.append(p)
    else:
        rgb = np.stack([np.asarray(Image.open(p).convert("RGB")) for p in paths])
    return ids, rgb, paths


def memory():
    free, total = torch.cuda.mem_get_info()
    return dict(free=free, total=total, peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved())


class GlobalVGGT:
    """Input order is supplied by the caller. S does not depend on trajectory length."""

    def __init__(self, frozen):
        self.adapter = frozen
        self.observed = []

    @torch.inference_mode()
    def predict(self, paths):
        n = len(paths)
        if n < 1 or n != len(set(map(Path.resolve, paths))):
            raise ValueError("need distinct paths")
        a = self.adapter
        x = a.preprocess([str(p) for p in paths], mode="crop")
        if x.shape != (n, 3, 392, 518) or x.min() < 0 or x.max() > 1:
            raise ValueError("expected unpadded 4:3 images under the official crop mode")
        x = x.to(a.device)
        model = a.model
        if model.training or any(p.requires_grad for p in model.parameters()):
            raise RuntimeError("VGGT is not frozen")
        handles = []

        def trace(block, args, kwargs):
            n_tokens = args[0].shape[1]
            if n_tokens != n * ((518 // 14) * (392 // 14) + model.aggregator.patch_start_idx):
                raise RuntimeError("incomplete global attention")
            self.observed.append(dict(layer=len(self.observed), tokens=n_tokens, **memory()))
            print(f"global layer {len(self.observed)} / {len(model.aggregator.global_blocks)}",
                  n_tokens, "tokens", flush=True)

        self.observed.clear()
        for block in model.aggregator.global_blocks:
            handles.append(block.register_forward_pre_hook(trace, with_kwargs=True))
        try:
            torch.cuda.synchronize()
            start = time.perf_counter()
            # The pinned aggregator keeps four selected layers. Its DPT heads only
            # split the spatial decoders in batches of 8 after the global attention.
            with torch.autocast("cuda", dtype=a.precision):
                pred = model(x)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
        finally:
            for handle in handles:
                handle.remove()
        if len(self.observed) != len(model.aggregator.global_blocks):
            raise RuntimeError("missing attention layers")
        w2c, k = a.codec.pose_encoding_to_extri_intri(pred["pose_enc"].float(), x.shape[-2:])
        keys = ("pose_enc", "depth", "depth_conf", "world_points", "world_points_conf")
        tensors = {k: pred[k] for k in keys}
        tensors.update(w2c=w2c, K=k)
        del x, pred
        arrays = {key: value[0].float().cpu().numpy() for key, value in tensors.items()}
        del tensors
        shapes = dict(pose_enc=(n, 9), depth=(n, 392, 518, 1), depth_conf=(n, 392, 518),
                      world_points=(n, 392, 518, 3), world_points_conf=(n, 392, 518),
                      w2c=(n, 3, 4), K=(n, 3, 3))
        for key, shape in shapes.items():
            if arrays[key].shape != shape or not np.isfinite(arrays[key]).all():
                raise ValueError(f"invalid output {key}")
        if arrays["depth"].min() <= 0 or arrays["K"][:, (0, 1), (0, 1)].min() <= 0:
            raise ValueError("invalid depth or focal")
        arrays["c2w"] = to_c2w(arrays["w2c"])
        return arrays, elapsed


def save_summary(dst, arrays, ids, rgb):
    """All dense predictions and K use the same sampling map on the target raster."""
    h, w = rgb.shape[1:3]
    data = dict(rgb=rgb, ids=ids, c2w=arrays["c2w"], K=resize_k(arrays["K"], w, h))
    for k in ("depth", "depth_conf", "world_points", "world_points_conf"):
        data[k] = np.stack([cv2.resize(v, (w, h), interpolation=cv2.INTER_LINEAR) for v in arrays[k]])
    temp = dst.with_suffix(".part.npz")
    np.savez(temp, **data)
    temp.rename(dst)
    return sha(dst)


def main(level):
    cv2.setNumThreads(1)
    stem = f"vggt_{level}"
    raw = W / (stem + "_raw")
    report = OUT / (stem + ".json")
    if report.exists() or (W / (stem + ".npz")).exists() or raw.exists():
        raise RuntimeError("prior run exists, archive first")
    rows = input_rows()
    if len(rows) != 210:
        raise ValueError("unexpected TRAIN count")
    raw.mkdir(parents=True)
    t0 = time.perf_counter()
    ids, rgb, paths = rgb_files(level, rows, W / "vggt_high_rgb")
    torch.cuda.set_per_process_memory_fraction(0.60)  # reserve >=32 GiB for other users on an A100-80GB
    torch.cuda.reset_peak_memory_stats()
    m = dict(input=level, gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), device=torch.cuda.get_device_name(),
             start=memory(), input_shape=list(rgb.shape), model_shape=[len(paths), 3, 392, 518],
             inputs=[dict(id=int(i), path=p.name, sha256=sha(p)) for i, p in zip(ids, paths, strict=True)],
             split="TRAIN", script_sha256=sha(__file__), pid=os.getpid(),
             gpu_context_start=subprocess.check_output(
                 ["nvidia-smi", "--query-gpu=index,memory.total,memory.used,utilization.gpu", "--format=csv"], text=True))
    write(raw / "start.json", m)
    print("start", m["gpu"], m["start"], flush=True)
    try:
        t1 = time.perf_counter()
        frozen = preflight(REPO, WEIGHTS, OUT / (stem + "_preflight"), "cuda:0")
        model = GlobalVGGT(frozen)
        m["preflight_s"] = time.perf_counter() - t1
        m["identity"] = frozen.identity
        print("loaded frozen VGGT", m["preflight_s"], flush=True)
        ready = time.perf_counter()
        arrays, m["forward_s"] = model.predict(paths)
        m.update(preprocess_forward_transfer_checks_s=time.perf_counter() - ready, finish=memory(),
                 global_attention=model.observed, scene_forwards=1, overlap_registration=False,
                 inference_mode=True, gt_extrinsics=False, gt_depth=False, input_K=False,
                 native_center="gsplat pixel centers (x+0.5, y+0.5)", dense_interpolation="bilinear",
                 normalization="native VGGT coordinate system; no pose or depth normalization",
                 decoder_batch=frozen.model.depth_head.forward.__defaults__[-1])
        print("forward succeeded", m["forward_s"], m["finish"], flush=True)
        del model, frozen
        gc.collect()
        torch.cuda.empty_cache()
        m["files"] = {}
        for start in range(0, len(ids), 8):
            dest = raw / f"part_{start:03d}.npz"
            selection = slice(start, start+8)
            np.savez(dest, ids=ids[selection], **{k: v[selection] for k, v in arrays.items()})
            m["files"][str(dest.relative_to(W))] = sha(dest)
        dest = W / f"{stem}.npz"
        m["files"][dest.name] = save_summary(dest, arrays, ids, rgb)
        if level == "high":
            low_rgb = np.stack([np.asarray(Image.open(r[2]).convert("RGB")) for r in rows])
            dest = W / "vggt_high160.npz"
            m["files"][dest.name] = save_summary(dest, arrays, ids, low_rgb)
        m["total_s"] = time.perf_counter() - t0
        m["status"] = "complete"
        write(report, m)
        print("complete", report, flush=True)
    except Exception as exc:
        m.update(status="failure", error=repr(exc), finish=memory(), total_s=time.perf_counter()-t0)
        write(OUT / (stem + "_failure.json"), m)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("level", choices=("low", "high"))
    main(parser.parse_args().level)
