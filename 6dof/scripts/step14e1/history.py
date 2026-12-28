"""Replay all 16 Step14D terminal checkpoints, then compare every legacy VAL frame."""

import numpy as np
import pandas as pd
import torch

from step14a.assets import read, require, sha, write
from .evaluate import evaluate, frozen_renderer, digest
from .history_audit import SEAL, sealed
from .paths import D, DR, R


def replay(tables):
    frames = tables["frames"]
    checks = {}
    for mode, filename in (("P0", "per_view_nvs"), ("P1", "sensitivity_views"), ("TRAIN", "train_view_diagnostics")):
        old = pd.read_csv(DR / f"{filename}.csv")
        current = frames.loc[frames.protocol == mode]
        keys = ["method", "trajectory", "frame", "index"]
        merged = current.merge(old, on=keys, suffixes=("", "_old"), validate="one_to_one")
        require(len(current) == len(merged) == len(old), f"Replay row loss {mode}")
        checks[mode] = {}
        for field in ("psnr", "ssim", "alpha_mean", "alpha_gt_half", "lpips"):
            if field + "_old" in merged:
                diff = np.abs(merged[field] - merged[field + "_old"])
                checks[mode][field] = dict(max=float(diff.max()), mean=float(diff.mean()))
        checks[mode]["rows"] = len(merged)
    audit = dict(seal_sha256=SEAL, comparisons=checks, frozen_checkpoints=16,
                 per_endpoint_train_views=210, per_endpoint_val_views_each_protocol=45,
                 P2_shared="F-A0 or F-B0 endpoints, common across F and J within the same family.",
                 no_val_fitting=True, all_finite=bool((frames.status == "ok").all()))
    write(R / "history_replay.json", audit)
    for mode in checks.values():
        for field in ("psnr", "ssim", "alpha_mean", "lpips", "alpha_gt_half"):
            if field in mode:
                require(mode[field]["max"] < 1e-4, f"Historical metric disagreement for {field}")
    print(checks, flush=True)


def main():
    frozen = sealed()
    parts = {}
    with np.load(D / "scene.npz") as scene, np.load(D / "endpoints.npz") as endpoints:
        k, rgb, ids = (scene[key] for key in ("K", "rgb", "ids"))
        for method, entry in frozen["runs"].items():
            prefix = "history_" + method
            state = torch.load(entry["path"], map_location="cuda", weights_only=True)
            c2w = state["c2w"].cpu().numpy()
            require(state["step"] == 3000 and state["run"] == method and digest(c2w) == entry["c2w"], method)
            np.testing.assert_array_equal(c2w, endpoints[method])
            # P1 uses the exact historical float64 scene array. This casts exactly to F-A0/B0 FP32.
            group = method[2] + "0"
            np.testing.assert_array_equal(scene[group].astype("f"), endpoints["F-" + group])
            stamp = R / f"{prefix}_audit.json"
            if stamp.exists():
                meta = read(stamp)
                require(meta["inputs"] == entry and not meta["failures"], "Unexpected previous run")
                require(sha(meta["renders"]["160x120"]["path"]) == meta["renders"]["160x120"]["sha256"],
                        "Stored RGB mismatch")
                tables = {key: pd.read_csv(R / f"{prefix}_{key}.csv")
                          for key in ("summary", "frames", "trajectory", "pose", "pose_trajectory")}
            else:
                run = evaluate(method, frozen_renderer(state), c2w, scene[method[2:]], scene[group], k, rgb,
                               ids=ids, prefix=prefix, provenance=entry)
                tables = {key: pd.DataFrame(rows) for key, rows in run.items()}
            for key, data in tables.items():
                parts.setdefault(key, []).append(data)
            del state
    sealed()
    tables = {key: pd.concat(chunks, ignore_index=True) for key, chunks in parts.items()}
    require(len(tables["summary"]) == 16 * 4 and len(tables["frames"]) == 16 * (210 + 45 * 4), "Ledger length")
    for key, data in tables.items():
        data.to_csv(R / f"history_{key}.csv", index=False)
    replay(tables)


if __name__ == "__main__":
    main()
