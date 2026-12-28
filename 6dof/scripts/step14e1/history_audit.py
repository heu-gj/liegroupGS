"""Verify the frozen Step14D ledger and calibration without reading VAL RGB."""

from pathlib import Path

import numpy as np

from step14a.assets import LOCK, SPLIT, read, require, sha, write
from .history_test import check_geometry
from .sim3 import pose_metrics


ROOT = Path(__file__).resolve().parents[2]
RESULT = ROOT / "results/step14E1"
OLD = ROOT / "results/step14D_vggt_deeplie_3dgs_v1"
SEAL = "36724c673e66c15f4a50ae298969dbcc6fa0a7b3ff21c47d3b7dfdd6456f6c42"


def anchor_rms(cameras, tracks):
    track = cameras[np.asarray(tracks) == tracks[0]]
    d = track[:, :3, 3] - track[0, :3, 3]
    return float(np.sqrt(np.mean(np.sum(d * d, axis=-1))))


def sealed():
    path = OLD / "frozen_manifest.json"
    require(sha(path) == SEAL, "Step14D seal changed")
    manifest = read(path)
    runs = manifest["runs"]
    require(len(runs) == 16 and manifest["steps"] == 48000, "Missing Step14D runs")
    entries = manifest["inputs"] + list(runs.values()) + [r["log"] for r in runs.values()]
    for item in entries:
        require(sha(item["path"]) == item["sha256"], f"Step14D asset mismatch {item['path']}")
    return manifest


def train_reference():
    split_path = ROOT / "results" / SPLIT
    require(sha(split_path) == LOCK, "Step9 split changed")
    s = read(split_path)["scenes"]["office_2"]
    meta = Path(s["root"]) / "transforms.json"
    require(sha(meta) == s["transforms_sha256"], "Capture metadata changed")
    source = read(meta)
    frames = {f["frame_id"]: f for f in source["frames"]}
    require("OpenCV" in source["coordinate_convention"], "Coordinate system changed")
    ids, tracks, train = [], [], []
    for name, seq in sorted(s["split"]["train"].items()):
        for j, i in enumerate(seq):
            f = frames[i]
            require((f["split"], f["trajectory_id"], f["trajectory_frame"]) == ("train", name, j), "Bad split")
            ids.append(i)
            train.append(f["T_c2w"])
            tracks.append(name)
    val_ids = sum(s["split"]["val"].values(), [])
    require(len(ids) == len(set(ids)) == 210 and len(val_ids) == len(set(val_ids)) == 45, "Wrong split sizes")
    require(set(ids).isdisjoint(val_ids), "TRAIN/VAL overlap")
    return s, frames, np.asarray(ids), np.asarray(tracks), np.asarray(train), np.asarray(source["K"])


def audit():
    m = sealed()
    _, _, ids, tracks, world, k = train_reference()
    gt = np.linalg.inv(world[0]) @ world
    old_score = read(OLD / "score_audit.json")
    source = next(item for item in m["inputs"] if item["path"].endswith("/scene.npz"))
    targets = next(item for item in m["inputs"] if item["path"].endswith("/endpoints.npz"))
    with np.load(source["path"]) as scene, np.load(targets["path"]) as endpoints:
        np.testing.assert_array_equal(scene["ids"].ravel(), ids)
        ratios = {g: anchor_rms(scene[g + "0"], tracks) / anchor_rms(gt, tracks) for g in "AB"}
        for g, ratio in ratios.items():
            np.testing.assert_allclose(ratio, old_score["sensitivity_units_per_m"][g], atol=1e-12)
            np.testing.assert_array_equal(scene[g + "0"].astype("f"), endpoints["F-" + g + "0"])
        np.testing.assert_array_equal(k, old_score["K"])
        metrics = pose_metrics(endpoints["J-A0"], gt, tracks)
    write(RESULT / "history_protocol.json", dict(
        office_2_seed401=True, split_sha256=LOCK, frozen_manifest_sha256=SEAL, checked_runs=len(m["runs"]),
        checked_inputs=len(m["inputs"]), checked_training_logs=len(m["runs"]), unique_train=len(ids),
        train_tracks=len(set(tracks)), train_val_disjoint=True, training_rgb_only=True,
        evaluation_name="Exploratory evaluation on all 45 office_2 VAL views. No query optimization.",
        P0="Historical unit-ratio query. inv(GT_train[0]) @ GT_val, GT K, background 0.03.",
        P1="Multiply P0 query centres by first TRACK RMS ratio from initial family baseline over TRAIN GT.",
        P1_units_per_m=ratios, P1_train_reference_rms_m=anchor_rms(gt, tracks),
        P2="Fit one Umeyama mapping on all 210 frozen model centres into TRAIN GT, evaluate via inverse query.",
        P2_shared="Fit once per family on F-A0 or F-B0; use identical mapping for every family endpoint.",
        geometry="Absolute and trajectory-local RMSE; lag 1/5/10 within-track pairs only. Translation in m "
                 "after gauge conversion. P0 assumes one model unit per metre.",
        coverage="Empty iff max alpha == 0. Low iff mean alpha < 0.1 inclusive of empty. "
                 "Also report pixel fraction alpha > 0.5 and fraction of nonempty views.",
        j_a0_unaligned_train_check=metrics, synthetic=check_geometry(),
    ))
    print("Checked", len(m["runs"]), "runs, anchor ratios", ratios, "unaligned J-A0", metrics)


if __name__ == "__main__":
    audit()
