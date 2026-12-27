"""Pinned historical manifests, split isolation, and read-only D1 replay."""
import hashlib
import json
from pathlib import Path

import numpy as np

from .metrics import checked, relative

NAME = "step14A_vggt_deeplie_pose_refinement_v1"
D1_NAME = "step12A_deeplie_long_horizon_refinement_v1"
SPLIT = "step9_preflight_replica_recovery_v1/train_val_split_manifest.json"
LOCK = "696dfe10b95d39432eb8575047719f7634e3a4a2e3d56646c2408bfbe281e755"
D1_COMMIT = "6aeae08118240e8fbd5d00ee3f2cad1d837e9e53"
BASE = "c96854607f2ef3b5ef32ff527977282034f5a1d7"
SCENE, SEED = "office_2", 401
CELL = f"{SCENE}/seed{SEED}"


def sha(path):
    with Path(path).open("rb") as f:
        h = hashlib.sha256()
        for part in iter(lambda: f.read(2**20), b""):
            h.update(part)
        return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def history(root):
    r = root / "results"
    require(sha(r / SPLIT) == LOCK, "Frozen Step9 split manifest changed")
    scenes = read(r / SPLIT)["scenes"]
    archive = read(r / "step13B_replica_pose_noise_nvs_v1/asset_hash_audit.json")
    cells = {}
    for scene in ("office_2", "office_3", "office_4"):
        capture = scenes[scene]
        split = capture["split"]
        require(set(split) == {"train", "val"} and len(split["train"]) == 14
                and len(split["val"]) == 3 and set(split["train"]).isdisjoint(split["val"]),
                f"Invalid split {scene}")
        paths = [ids for group in split.values() for ids in group.values()]
        require(all(len(ids) == 15 for ids in paths)
                and sorted(sum(paths, [])) == list(range(255)), "Invalid frame IDs")
        for seed in (401, 502, 603):
            key = f"{scene}/seed{seed}"
            a = read(r / D1_NAME / "cells" / key / "D1.json")
            b = archive[key]["frozen_priors"]["D1"]
            meta = a["checkpoint_meta"]
            require((meta["scene"], meta["seed"], meta["method"]) == (scene, seed, "D1")
                    and (b["scene"], b["seed"], b["step"], b["latent_dim"]) == (scene, seed, 8000, 16)
                    and b["checkpoint_sha256"] == a["checkpoints"]["8000"]
                    and b["parameter_counts"] == a["asset"]["parameter_counts"]
                    and b["center"] == a["asset"]["normalizer"]["center"]
                    and b["sigma"] == a["asset"]["normalizer"]["scale"]
                    and b["train_latent_rms"] == a["train_latent"]["rms"]
                    and archive[key]["train_pose_manifest_sha256"] == capture["transforms_sha256"],
                    f"Step12A and Step13B disagree for {key}")
            cells[key] = dict(**b, identity=meta)
    require(cells[CELL]["checkpoint_sha256"] ==
            "88820bfcc387a8aecbfecb4c151b0f70a8f7c425357101068687bfd1d1fc2f82",
            "Pilot D1 hash mismatch")
    return scenes[SCENE], dict(step12a=D1_COMMIT, step13b=BASE, split_sha256=LOCK,
                              matched_archived_records=cells, file_verified=False)


def capture_paths(root, entry):
    """Verify IDs and image bytes. Do not extract GT or consult depth or intrinsics."""
    f = root / "transforms.json"
    require(sha(f) == entry["transforms_sha256"], "Unexpected transforms.json digest")
    manifest = read(f)
    require(manifest["scene_id"] == SCENE and "OpenCV" in manifest["coordinate_convention"],
            "Expected the historical OpenCV capture")
    groups = {"train": {}, "val": {}}
    actual = {"train": {}, "val": {}}
    for frame in manifest["frames"]:
        s, t = frame["split"], frame["trajectory_id"]
        require(s in groups and t in entry["split"][s], "Out-of-split path")
        ids = actual[s].setdefault(t, [])
        require(frame["trajectory_frame"] == len(ids), "Frame order changed")
        ids.append(frame["frame_id"])
        p = root / frame["rgb"]
        require(p.resolve().is_relative_to(root.resolve()) and sha(p) == frame["rgb_sha256"],
                f"RGB integrity failure at {t}/{ids[-1]}")
        groups[s].setdefault(t, []).append(p)
    require(actual == entry["split"], "TRAIN/VAL trajectory order or membership changed")
    return groups


def labels(root, entry, split):
    """Call for TRAIN supervision or after all VAL predictions have been frozen."""
    require(split in {"train", "val"}, "Unsupported split")
    f = root / "transforms.json"
    require(sha(f) == entry["transforms_sha256"], "Capture changed since preflight")
    rows = {t: [] for t in entry["split"][split]}
    for frame in read(f)["frames"]:
        if frame["split"] != split:
            continue
        t = frame["trajectory_id"]
        require(entry["split"][split][t][len(rows[t])] == frame["frame_id"], "Wrong label order")
        x = np.array(frame["T_c2w"], dtype=np.float64)
        np.testing.assert_allclose(x @ frame["T_w2c"], np.eye(4), atol=1e-6)
        np.testing.assert_allclose(x, np.array(frame["T_c2w_habitat_opengl"]) @ np.diag([1,-1,-1,1]),
                                   atol=1e-6)
        rows[t].append(x)
    return {k: checked(v) for k, v in rows.items()}


def export_labels(work, manifest, gt):
    work.mkdir(parents=True, exist_ok=True)
    for name, poses in gt.items():
        dest = work / f"{name}.npz"
        np.savez(dest, c2w=poses, relative=relative(poses))
        manifest["paths"][name]["gt_npz_sha256"] = sha(dest)


def digest(state):
    h = hashlib.sha256()
    for k, v in sorted(state.items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def load_d1(path, archive, train_gt):
    import torch
    from src.se3_deeplie_v1.representation import PoseRepresentation

    ref = archive["matched_archived_records"][CELL]
    archive["observed_checkpoint_sha256"] = sha(path)
    require(archive["observed_checkpoint_sha256"] == ref["checkpoint_sha256"], "D1 file SHA-256 differs")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    require(ck["identity"] == ref["identity"] and ck["step"] == 8000, "D1 metadata differs")
    poses = torch.as_tensor(np.concatenate(list(train_gt.values())), dtype=torch.float32)
    center = poses[:, :3, 3].mean(0)
    scale = (poses[:, :3, 3] - center).square().sum(1).mean().sqrt()
    model = PoseRepresentation("C", center.clone(), scale.clone())
    model.load_state_dict(ck["model"], strict=True)
    require(model.parameter_counts() == ref["parameter_counts"] and model.latent_dim == 16
            and digest(model.state_dict()) == ref["model_sha256"], "D1 parameter mismatch")
    require(torch.allclose(model.normalizer.center, center, atol=1e-6, rtol=0)
            and torch.allclose(model.normalizer.scale, scale, atol=1e-6, rtol=0)
            and model.normalizer.center.tolist() == ref["center"] and float(model.normalizer.scale) == ref["sigma"], "TRAIN normalizer mismatch")
    opt = ck["optimizer"]
    ids = [p for g in opt["param_groups"] for p in g["params"]]
    require(len(ids) == len(list(model.parameters())) and set(ids) == set(opt["state"])
            and all(int(s["step"]) == 8000 and torch.isfinite(s["exp_avg"]).all()
                    and torch.isfinite(s["exp_avg_sq"]).all() for s in opt["state"].values()),
            "D1 Adam state differs")
    with torch.no_grad():
        z = model(poses).double()
        rms = float((z-z.mean(0)).square().sum(-1).mean().sqrt())
        require(abs(rms - ref["train_latent_rms"]) < 3e-6, "D1 TRAIN latent RMS replay failed")
        S = model.gauge()
        orth = float((S.T @ S - torch.eye(16)).abs().max())
        g = poses[1] @ torch.linalg.inv(poses[0])
        error = float((model.action(g, z[0].float()) - model.motion_matrix(g) @ z[0].float()).abs().max())
        require(orth < 1e-5 and error < 1e-5, "D1 gauge or motion matrix mismatch")
    archive.update(file_verified=True, strict_load=True, train_rms_replayed=rms,
                   optimizer="Adam step 8000 verified, new paired optimizers for the changed objective",
                   orthogonality_max_abs=orth, action_matrix_max_abs=error,
                   model_sha256=ref["model_sha256"], native_correction_head=False)
    return model
