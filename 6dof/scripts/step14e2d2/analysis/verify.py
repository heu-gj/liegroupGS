"""Independent CPU audit of the five sealed runs. Reads only saved artifacts.

Run from 6dof after run.sh succeeds:
    python scripts/step14e2d2/analysis/verify.py
No training or evaluator imports, no source camera or image files.
"""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
S = ROOT / "scripts/step14e2d2"
R = ROOT / "results/step14E2D2/gpu"
W = ROOT / "outputs/step14E2D2"
H = ROOT / "results/step14D_vggt_deeplie_3dgs_v1"
GROUPS = ("G0", "G1", "G2", "G3", "G4")
MODES = ("P2_shared", "P2")
CONTRASTS = "G2-G1 G3-G2 G3-G1 G2-G0 G3-G0 G4-G0 G3-G4 G1-G0".split()
METRICS = ("psnr", "ssim", "lpips")
PSNR_TOL_DB = 2e-5  # FP64 CPU vs FP32 GPU reduction and log10


def read(p):
    return json.loads(p.read_text())


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def checked(p, expected):
    if sha(p) != expected:
        raise ValueError(f"SHA256 mismatch: {p}")
    return p


def rows(p, n):
    with (R / p).open(newline="") as f:
        data = list(csv.DictReader(f))
    assert len(data) == n, (p, len(data), n)
    return data


def keyed(data, *keys):
    table = {tuple(row[k] for k in keys): row for row in data}
    assert len(table) == len(data), f"Duplicate key in {keys}"
    return table


def close(row, key, expected):
    actual = float(row[key])
    assert np.isfinite(actual) and abs(actual - expected) <= 1e-10, (
        key,
        actual,
        expected,
    )


def manifests():
    complete = read(R / "complete.json")
    files = complete["results"]
    assert set(files) == {p.name for p in R.iterdir() if p.is_file()} - {
        "complete.json"
    }
    for name, expected in files.items():
        checked(R / name, expected)
    checked(W / "preview.png", complete["preview_sha"])
    seal = read(R / "sealed.json")
    assert set(seal["endpoints"]) == set(GROUPS)
    pre = read(checked(R / "preflight.json", seal["preflight"]))
    checked(W / "clouds.npz", pre["clouds"])
    for name, expected in pre["scripts"].items():
        checked(S / name, expected)
    checked(ROOT / "scripts/step14e1/fit.py", pre["trainer"])
    checked(ROOT / "scripts/step14e1/evaluate.py", pre["evaluator"])
    base = read(ROOT / "results/step14E1/E5a_init.json")
    preds = read(ROOT / "results/step14E2D1/prediction_seal.json")
    assert pre["inputs"] == dict(
        E5a=base["scene_sha"],
        init=base["init_sha"],
        scale=base["scale"],
        sample_indices=base["sample_indices_sha"],
        schedule=base["schedule_sha"],
        predictions=preds["predictions"]["sha256"],
        R4=preds["arrays"]["A_R4_1000"],
    )
    return pre, seal, len(files)


def load(p):
    return torch.load(p, map_location="cpu", weights_only=True)


def training(g, pre, endpoint, clouds, common):
    name = g + "-F"
    init = read(checked(R / f"{g}_init.json", pre["init_records"][g]))
    fit = read(R / f"{name}_fit.json")
    assert init["group"] == fit["scene"] == g and fit["method"] == name
    assert (
        "A100" in fit["gpu_name"] and fit["steps"] == 3000 and fit["gaussians"] == 24000
    )
    assert fit["cfg"] == common["cfg"] and fit["source_sha"] == pre["trainer"]
    assert fit["init_sha"] == init["init_sha"] and fit["scene_sha"] == init["scene_sha"]
    assert (
        fit["schedule_sha"] == pre["inputs"]["schedule"] == digest(common["schedule"])
    )
    assert not any(fit["movement"].values()) and not fit["events"]
    assert len(init["smoke_grad_norms"]) == 10 and max(init["smoke_grad_norms"]) > 0
    assert np.isfinite([init["mean_initial_loss"], *init["smoke_grad_norms"]]).all()

    with np.load(
        checked(W / f"{g}.npz", init["scene_sha"]), allow_pickle=False
    ) as scene:
        for k in ("ids", "schedule", "rgb", "K"):
            assert digest(scene[k]) == common.setdefault(k + "_sha", digest(scene[k]))
        ids, cam = scene["ids"], scene["c2w"]
        assert len(np.unique(ids)) == 210 and cam.shape == (210, 4, 4)
        np.testing.assert_array_equal(scene["schedule"], common["schedule"])
        family = "raw" if g in ("G0", "G4") else "corrected"
        assert (
            init["camera_sha"] == digest(cam) == common.setdefault(family, digest(cam))
        )
        if g == "G0":
            common["centres"] = digest(cam[:, :3, 3])
    state = load(checked(W / f"{g}_init.pt", init["init_sha"]))
    xyz = state["xyz"].numpy()
    assert xyz.shape == (24000, 3) and digest(xyz) == init["xyz_sha"] == digest(
        clouds[g]
    )
    for k, t in state.items():
        assert torch.isfinite(t).all()
        if k != "xyz":
            assert digest(t.numpy()) == common.setdefault(
                k + "_init", digest(t.numpy())
            )

    curve = rows(name + "_curve.csv", 3000)
    assert np.isfinite(np.array([list(r.values()) for r in curve], dtype=float)).all()
    for step, (row, index) in enumerate(zip(curve, common["schedule"]), 1):
        assert int(row["step"]) == step and int(row["idx"]) == index
        assert (
            int(row["joint"]) == int(row["sh_degree"]) == 0
            and int(row["gaussians"]) == 24000
        )
    close(curve[-1], "loss", fit["last_loss"])
    norms = np.array([float(r["gradient"]) for r in curve])
    assert norms.min() >= 0 and norms.max() > 0
    assert set(fit["snapshots"]) == {"600", "1500", "3000"}
    assert fit["checkpoint_sha"] == fit["snapshots"]["3000"]["sha256"] == endpoint
    for step in (600, 1500, 3000):
        record = fit["snapshots"][str(step)]
        path = name + (".pt" if step == 3000 else f"_s{step}.pt")
        assert record["path"] == path and record["gaussians"] == 24000
        checkpoint = load(checked(W / path, record["sha256"]))
        assert checkpoint["step"] == step and checkpoint["run"] == name
        assert torch.count_nonzero(checkpoint["delta"]) == 0
        np.testing.assert_array_equal(checkpoint["c2w"].numpy(), cam.astype("f"))
        params = checkpoint["gaussians"]
        assert set(params) == set(state) and not torch.equal(
            params["xyz"], state["xyz"]
        )
        for k, t in params.items():
            assert t.shape == state[k].shape and torch.isfinite(t).all()
    return (
        ids,
        digest(cam.astype("f")),
        dict(
            fixed_steps=len(curve),
            snapshots=[600, 1500, 3000],
            gradient_max=float(norms.max()),
            nonzero_gradient_steps=int((norms > 0).sum()),
            initial_blank=len(init["initial_empty_train"]),
        ),
    )


def means(row, data, prefix=""):
    close(row, prefix + "views", len(data))
    close(row, prefix + "failures", 0)
    for k in (*METRICS, "alpha_mean", "alpha_gt_half", "render_ms"):
        close(row, prefix + k, np.mean([float(r[k]) for r in data]))
    for k, frac in (("blank", "nonempty_fraction"), ("low", "covered_fraction")):
        assert all(r[k] in ("True", "False") for r in data)
        n = sum(r[k] == "True" for r in data)
        close(row, prefix + k, n)
        close(row, prefix + frac, 1 - n / len(data))


def evaluation(g, endpoint, ids, cam_sha, common, summary, record):
    name = g + "-F"
    audit = read(R / f"{name}_audit.json")
    assert (
        audit["method"] == name
        and audit["frozen"]
        and audit["rows"] == 300
        and not audit["failures"]
    )
    assert audit["inputs"] == {"checkpoint": endpoint, "seal": sha(R / "sealed.json")}
    assert (
        audit["endpoint_sha256"] == cam_sha
        and audit["shared_centres_sha256"] == common["centres"]
    )
    for field in ("query_sha256", "validation_images_sha256", "train_ids_sha256"):
        assert audit[field] == common.setdefault(field, audit[field])
    shared = audit["transforms"]["P2_shared"]
    assert shared == common.setdefault("P2_shared", shared)
    for key in ("lpips_sha256", "vgg_sha256"):
        assert audit["metric"][key] == common["metric"][key]
    data = rows(name + "_frames.csv", 300)
    assert all(
        r["method"] == name
        and r["status"] == "ok"
        and not r["error"]
        and r["resolution"] == "160x120"
        for r in data
    )
    by_mode = {m: [r for r in data if r["protocol"] == m] for m in ("TRAIN", *MODES)}
    train = by_mode["TRAIN"]
    np.testing.assert_array_equal([int(r["frame"]) for r in train], ids.ravel())
    trajectories = keyed(rows(name + "_trajectory.csv", 20), "protocol", "trajectory")
    for m, views in by_mode.items():
        n = 210 if m == "TRAIN" else 45
        assert len(views) == n and len({r["frame"] for r in views}) == n
        assert [int(r["index"]) for r in views] == list(range(n))
        assert all(r["split"] == ("train" if m == "TRAIN" else "val") for r in views)
        for track in {r["trajectory"] for r in views}:
            subset = [r for r in views if r["trajectory"] == track]
            assert [int(r["within"]) for r in subset] == list(range(15))
            means(trajectories[m, track], subset)

    cache = audit["renders"]["160x120"]
    path = checked(W / f"{name}_val_160x120.npz", cache["sha256"])
    assert path.stat().st_size == cache["bytes"]
    record["cache_sha256"] = cache["sha256"]
    record["psnr_max_abs_error_db"] = {}
    with np.load(path, allow_pickle=False) as saved:
        gt, val_ids = saved["GT"], saved["ids"]
        assert digest(gt) == common.setdefault("gt", digest(gt))
        assert digest(val_ids) == common.setdefault("val_ids", digest(val_ids))
        assert not set(ids.ravel()) & set(val_ids) and gt.shape == (45, 120, 160, 3)
        assert gt.dtype == np.float32 and gt.min() >= 0 and gt.max() <= 1
        for m in MODES:
            val = by_mode[m]
            np.testing.assert_array_equal([int(r["frame"]) for r in val], val_ids)
            images = saved[m]
            assert images.shape == gt.shape and images.dtype == gt.dtype
            assert images.min() >= 0 and images.max() <= 1
            mse = np.mean(np.square(images.astype(float) - gt), axis=(1, 2, 3))
            psnr = -10 * np.log10(np.maximum(mse, 1e-8))
            gap = np.abs(psnr - [float(r["psnr"]) for r in val])
            assert gap.max() <= PSNR_TOL_DB, (g, m, gap.max())
            record["psnr_max_abs_error_db"][m] = float(gap.max())
            row = summary[name, m]
            local = keyed(rows(name + "_summary.csv", 2), "protocol")[m,]
            assert row == local and row["resolution"] == "160x120"
            means(row, train, "train_")
            means(row, val)
            for k in METRICS:
                close(row, "gap_" + k, float(row["train_" + k]) - float(row[k]))
    return {m: keyed(by_mode[m], "trajectory", "frame") for m in MODES}


def pairs(frames):
    table = keyed(rows("paired.csv", 64), "protocol", "contrast", "trajectory")
    for m in MODES:
        keys = set(frames["G0"][m])
        assert all(set(frames[g][m]) == keys for g in GROUPS)
        tracks = sorted({track for track, _ in keys})
        assert len(tracks) == 3
        for contrast in CONTRASTS:
            a, b = contrast.split("-")
            for t in ["all", *tracks]:
                row = table[m, contrast, t]
                subset = sorted(i for i in keys if t == "all" or t == i[0])
                assert len(subset) == int(row["pairs"]) == (45 if t == "all" else 15)
                for k in METRICS:
                    d = np.array(
                        [
                            float(frames[a][m][i][k]) - float(frames[b][m][i][k])
                            for i in subset
                        ]
                    )
                    close(row, "delta_" + k, d.mean())
                    close(
                        row,
                        "wins_" + k,
                        int(np.count_nonzero(d < 0 if k == "lpips" else d > 0)),
                    )
    return len(table)


def main():
    if not __debug__:
        raise RuntimeError("Run without Python optimization")
    torch.set_num_threads(1)
    pre, seal, count = manifests()
    stream = read(H / "experiment_protocol.json")["streams"]
    schedule = np.random.default_rng(stream["images"]).integers(0, 210, size=3000)
    assert digest(schedule) == stream["sha256"]
    cfg = read(ROOT / "results/step14E1/E5a-F_fit.json")["cfg"]
    assert cfg["seed"] == 401 and cfg["iterations"] == 3000 and not cfg["densification"]
    common = dict(
        schedule=schedule, cfg=cfg, metric=read(H / "score_audit.json")["metric"]
    )
    summary = keyed(rows("summary.csv", 10), "method", "protocol")
    reports, frames, cameras = {}, {}, {}
    with np.load(W / "clouds.npz", allow_pickle=False) as clouds:
        np.testing.assert_array_equal(clouds["G0"], clouds["G1"])
        for a, b in (("G2", "G1"), ("G3", "G2"), ("G4", "G0")):
            assert not np.array_equal(clouds[a], clouds[b])
        for g, endpoint in seal["endpoints"].items():
            ids, camera, reports[g] = training(g, pre, endpoint, clouds, common)
            cameras[g] = (ids, camera)
    assert common["raw"] != common["corrected"]
    for g, endpoint in seal["endpoints"].items():
        frames[g] = evaluation(g, endpoint, *cameras[g], common, summary, reports[g])
    report = dict(
        passed=True,
        verifier_sha256=sha(Path(__file__)),
        complete_sha256=sha(R / "complete.json"),
        sealed_result_files=count,
        fixed_steps=sum(x["fixed_steps"] for x in reports.values()),
        snapshots_checked=15,
        train_rows=1050,
        val_rows=450,
        trajectory_summaries=100,
        summary_rows=len(summary),
        paired_rows=pairs(frames),
        P2_shared=common["P2_shared"],
        psnr_tolerance_db=PSNR_TOL_DB,
        groups=reports,
        scope="CPU FP64 VAL PSNR from sealed FP32 render caches. SSIM and LPIPS reaggregated from "
        "frame scores, no feature inference, original reference files or training.",
    )
    path = R.parent / "verification.json"
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if path.exists():
        assert path.read_text() == text, "Existing verification differs"
    else:
        with path.open("x") as f:
            f.write(text)
    print(text)


if __name__ == "__main__":
    main()
