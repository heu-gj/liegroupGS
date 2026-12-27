"""Verify the exact Step13B models and frozen split before independent TEST scoring."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "step13b"))
from campaign13b import (BASE_REPORT, METHODS, ROOT, SCALES, SCENES, SEEDS,
                        STEP12A, STEP12B, WORK, read, require, sha, state_digest)

BASE = "c96854607f2ef3b5ef32ff527977282034f5a1d7"
SPLIT_SHA = "696dfe10b95d39432eb8575047719f7634e3a4a2e3d56646c2408bfbe281e755"
NAME = "step13B_test_only_nvs_evaluation_v1"


def verify_gaussian(path, scene, seed, level, method, group, noise, prior, legacy):
    status = group["asset_audit"]["status"]
    expected = group["asset_audit"]["checkpoint_sha256"]
    actual = sha(path)
    require(actual == expected, "Checkpoint SHA-256 differs from completion receipt")
    historical = level == "N10" and method != "N0"
    require(status == ("REUSED" if historical else "TRAINED"), "Unexpected checkpoint provenance")
    label = METHODS[method] if historical else method
    suffix = (scene, f"seed{seed}", label) if historical else (scene, f"seed{seed}", level, method)
    require(path.parent.parts[-len(suffix):] == suffix, "Checkpoint path identity differs")
    require(path.name == "checkpoint_003000.pt", "Checkpoint filename differs")
    if level == "N10":
        require((legacy["checkpoint"], legacy["checkpoint_sha256"]) == (str(path), actual),
                "Checkpoint is not the archived Step13B 1× asset")
    protocol = read(path.parent / "protocol.json")
    config = read(path.parent / "config.json")
    require(config["method"] == label and config["seed"] == seed, "Wrong method or seed")
    require(config["translation_noise_rms_m"] == .05 * SCALES[level] and
            config["rotation_noise_rms_deg"] == 5 * SCALES[level], "Wrong training noise")
    require(protocol["initial_cameras_sha256"] == noise["camera_sha256"] and
            protocol["initial_gaussian_digest"] == noise["initial_gaussian_sha256"] and
            protocol["train_schedule_sha256"] == prior["train_schedule_sha256"] and
            protocol["selection"] == "fixed final step" and protocol["val_counts"] == 0,
            "Checkpoint training provenance differs")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    require(payload["step"] == group["steps"] == 3000 and
            payload["config"] == {k: v for k, v in config.items() if k != "method"} and
            payload["initial_gaussian_digest"] == noise["initial_gaussian_sha256"], "Checkpoint metadata differs")
    state = payload["gaussians"]
    require(state["xyz"].shape == (24000, 3) and
            all(v.dtype == torch.float32 and torch.isfinite(v).all() for v in state.values()),
            "Unexpected Gaussian count or nonfinite state")
    map_sha = state_digest(state)
    if historical:
        require(map_sha == legacy["gaussian_sha256"], "Historical Gaussian state differs")
    if method in ("N2", "N3"):
        require(config["frozen_prior_sha256"] == prior["frozen_priors"][METHODS[method]]["model_sha256"],
                "Frozen DeepLie receipt differs")
    return {"status": "PASS", "source": status, "checkpoint_step": 3000, "gaussian_count": 24000,
            "checkpoint_sha256": actual, "gaussian_sha256": map_sha}


def captures(split):
    rows = {}
    for scene in SCENES:
        cell = split["scenes"][scene]
        path = Path(cell["root"]) / "transforms.json"
        capture_sha = sha(path)
        require(capture_sha == cell["transforms_sha256"], f"Frozen capture digest differs for {scene}")
        capture = read(path)
        cfg_path = path.parents[2] / "capture" / scene / "config.json"
        cfg = read(cfg_path)
        counts = Counter(f["split"] for f in capture["frames"])
        groups = {}
        for f in capture["frames"]:
            groups.setdefault(f["split"], {}).setdefault(f["trajectory_id"], []).append(f["frame_id"])
        for partition in ("train", "val"):
            require(groups[partition] == cell["split"][partition], f"{scene} {partition} membership differs")
        rows[scene] = {
            "frozen_capture": str(path), "frozen_capture_sha256": capture_sha,
            "frozen_manifest_partitions": sorted(cell["split"]),
            "capture_config": str(cfg_path), "configured_trajectory_counts": cfg["split_trajectory_counts"],
            "capture_frame_counts": dict(counts), "captured_test_frames": counts["test"],
            "captured_test_trajectories": len(groups.get("test", {})),
            "frozen_test_trajectories": len(cell["split"].get("test", {})),
        }
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step13b", type=Path, default=ROOT.parents[1] / "LiePoseGS-step13b")
    parser.add_argument("--step12a", type=Path, default=ROOT.parents[1] / "LiePoseGS-step12a")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / NAME)
    args = parser.parse_args()
    torch.set_num_threads(2)
    require(subprocess.check_output(["git", "-C", str(args.step13b), "rev-parse", "HEAD"],
                                    text=True).strip() == BASE, "Unexpected Step13B source checkout")
    require(sha(BASE_REPORT) == SPLIT_SHA, "Frozen Step9 split manifest SHA-256 changed")
    split = read(BASE_REPORT)
    dataset = captures(split)
    parent = ROOT / "results" / WORK.name
    source_names = ("asset_hash_audit.json", "noise_manifest.json", "protocol_lock.json",
                    "reused_1x_asset_audit.json", "diagnosis.md", "decision.json", "nvs_render_metrics.csv")
    assets, noises, reuse = (read(parent / p) for p in
                             ("asset_hash_audit.json", "noise_manifest.json", "reused_1x_asset_audit.json"))
    require(read(parent / "decision.json")["completed_method_runs"] == 108, "Step13B source is incomplete")
    rows, priors = [], []
    receipts = {}
    for scene in SCENES:
        for seed in SEEDS:
            part = Path(scene) / f"seed{seed}"
            key = str(part)
            asset = assets[key]
            require((asset["scene"], asset["seed"]) == (scene, seed), "Step13B asset identity differs")
            for label, row in asset["frozen_priors"].items():
                file = args.step12a / "6dof/outputs" / STEP12A / "formal" / part / f"{label}_step8000.pt"
                found = sha(file) if file.is_file() else None
                priors.append({"scene": scene, "seed": seed, "method": label, "checkpoint": str(file),
                               "expected_sha256": row["checkpoint_sha256"], "actual_sha256": found,
                               "status": "PASS" if found == row["checkpoint_sha256"] else "BLOCKED"})
            for level in SCALES:
                path = args.step13b / "6dof/outputs" / WORK.name / "formal" / part / level / "completion.json"
                receipt = None
                if path.is_file():
                    receipts[f"{key}/{level}"] = sha(path)
                for method in METHODS:
                    record = {"scene": scene, "seed": seed, "noise_level": level, "method": method}
                    try:
                        if receipt is None:
                            receipt = read(path)
                        require((receipt["scene"], receipt["seed"], receipt["level"], receipt["phase"]) ==
                                (scene, seed, level, "formal"), "Wrong Step13B completion receipt")
                        group = receipt["groups"][method]
                        ckpt = Path(group["checkpoint"])
                        record.update(checkpoint=str(ckpt), expected_sha256=group["asset_audit"]["checkpoint_sha256"])
                        record.update(verify_gaussian(ckpt, scene, seed, level, method, group, noises[key][level],
                                                      asset, reuse[key][method] if level == "N10" else None))
                    except (OSError, RuntimeError, KeyError, ValueError) as exc:
                        record.update(status="BLOCKED", reason=str(exc))
                    rows.append(record)
    lpips = read(ROOT / "results" / STEP12B / "lpips_receipt.json")
    weights = {}
    for kind, field in (("vgg", "local_vgg_weights"), ("lpips", "lpips_weights")):
        file = Path(lpips[field])
        found = sha(file) if file.is_file() else None
        weights[kind] = {"sha256": found, "matches_step12b": found == lpips[f"{kind}_sha256"]}
    audit = {"step13b_base": BASE, "source_receipts_sha256": {p: sha(parent / p) for p in source_names},
             "formal_completion_sha256": receipts, "split_manifest_sha256": SPLIT_SHA,
             "manifest_test_generated_or_read": split["test_generated_or_read"],
             "dataset": dataset, "gaussian_checkpoints": rows, "priors_hash_only": priors,
             "lpips_weights": weights, "test_rgb_opened": 0, "test_renders": 0}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "test_asset_audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    print("Gaussian checkpoints", dict(Counter(r["status"] for r in rows)))
    print("DeepLie priors", dict(Counter(r["status"] for r in priors)))
    print("Frozen TEST frames", {s: r["captured_test_frames"] for s, r in dataset.items()})
    for r in rows:
        if r["status"] != "PASS":
            print(r)


if __name__ == "__main__":
    main()
