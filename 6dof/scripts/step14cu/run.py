"""Step14C-U. Pinned raw VGGT poses, independent TRAIN calibration, no scaling."""

import ast, csv, hashlib, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from direct14b import run as b
from direct14b.model import geometry
from step14a import train, assets
from step14a.assets import read, write, sha, digest
from step14a.metrics import checked, relative
from step14as.cache import verified_manifest, to_c2w
from step14c.run import calibration, losses, probe, schedule

NAME = "step14CU_optimized_direct_refinement_v1"
OUT, W, F = [b.ROOT / x / NAME for x in ("results", "outputs", "figures")]
OLD = b.OUT
RROOT = OLD.parent / "step14C_latent_lie_pose_optimization_v1"
H = Path(read(OLD / "experiment_protocol.json")["work"])
DEV = "cuda"
BASE = "b56634aaa758646c533f47d9782e046dfc6cd639"
DIRECT = "b67b1be68430ee9d9d3848a55b4154e9db71f709"
U_SHA = {
    "TRAIN": "cb6a346ed0dc4fc960d779d8a1dbcea1e2587e165dd19b35f9e8fb9b11c7bfe8",
    "VAL": "0af4d4fa11315d286ba88647f45cd2c58bc2f160e051420fdbceadf02ce5b6c4",
}
MAIN = ARMS = [f"U-{k}1-V{i}" for i in range(6) for k in "GMD"]
V0 = ARMS[:3]


def source(s):
    path = H / f"{s}_U.npz"
    assert (
        sha(path)
        == U_SHA[s]
        == read(OLD / "experiment_protocol.json")["files"][path.name]
    )
    with np.load(path, allow_pickle=False) as z:
        return {n: checked(z[n]) for n in sorted(z.files)}


def model(name, d):
    assert name in ARMS
    return b.create(name[:4], d, DEV)


def tensor_sha(x):
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def audit_archive():
    b.verify_archive()
    inventory = {}
    for root in [
        *(
            b.ROOT / "scripts" / n
            for n in ["step14a", "step14as", "step14b", "direct14b", "step14c"]
        ),
        b.ROOT / "src/se3_deeplie_v1",
        OLD,
        RROOT,
    ]:
        for f in sorted(root.rglob("*")):
            if not f.is_file() or "__pycache__" in f.parts:
                continue
            row = dict(sha256=sha(f))
            if f.suffix == ".py":
                row["definitions"] = [
                    n.name
                    for n in ast.parse(f.read_text()).body
                    if isinstance(n, (ast.FunctionDef, ast.ClassDef))
                ]
            elif f.suffix == ".csv":
                with f.open() as stream:
                    reader = csv.reader(stream)
                    row["columns"] = next(reader)
                    row["rows"] = sum(1 for _ in reader)
            elif f.suffix == ".json":
                read(f)
            elif f.suffix in {".md", ".sh", ".tex"}:
                row["lines"] = len(f.read_text().splitlines())
            inventory[str(f.relative_to(b.ROOT))] = row
    for k, h in read(RROOT / "historical_audit.json")["hashes"].items():
        assert sha(b.ROOT / k) == h
    local = {}
    for r in read(OLD / "checkpoint_manifest.json").values():
        local[r["checkpoint"]] = r["sha256"]
    for phase in read(RROOT / "checkpoint_manifest.json").values():
        for r in phase.values():
            local[r["path"]] = r["sha"]
    assert len(local) == 76
    for folder, items in [
        (H, read(OLD / "frozen.json")["files"]),
        (
            Path(read(RROOT / "experiment_protocol.json")["work"]),
            read(RROOT / "frozen_prediction_manifest.json")["files"],
        ),
    ]:
        for name, h in items.items():
            local[str(folder / name)] = h
    assert len(local) == 184
    env = read(OLD / "environment.json")
    local[str(b.CK)] = env["sha256"]
    local[str(H / "schedule.npy")] = read(OLD / "experiment_protocol.json")["files"][
        "schedule.npy"
    ]
    for path, h in local.items():
        assert sha(path) == h, path
    assert read(RROOT / "historical_audit.json")["base"] == DIRECT
    old = pd.read_csv(OLD / "val_pose_metrics.csv").set_index("method")
    r = pd.read_csv(RROOT / "val_pose_metrics.csv").set_index("method")
    ref = {}
    for n, t, a in [
        ("U0", 445.60, 4.5551),
        ("U-G1", 419.70, 4.6629),
        ("U-M1", 413.27, 4.5404),
        ("U-D1", 418.80, 4.6653),
        ("U-D6", 417.79, 4.2480),
        ("R-G1-V4", 178.84, 4.1830),
        ("R-M1-V4", 161.15, 3.9602),
        ("R-D1-V4", 142.93, 3.8829),
    ]:
        item = (old if n.startswith("U") else r).loc[n]
        assert (
            abs(item.translation_rmse_mm - t) < 0.0051
            and abs(item.rotation_rmse_deg - a) < 0.000051
        ), n
        ref[n] = {
            k: float(item[k])
            for k in [
                "translation_rmse_mm",
                "rotation_rmse_deg",
                "shape_rmse",
                "motion_rmse_mm",
                "motion_rmse_deg",
                "motion_shape_rmse",
            ]
        }
    write(
        OUT / "historical_audit.json",
        dict(
            step14b=DIRECT,
            step14c=BASE,
            files=inventory,
            local=local,
            prior_VAL_summaries=ref,
            historical_checkpoints=76,
            historical_frozen_files=108,
        ),
    )
    return env


def identity(env, entry):
    out = {}
    for split in U_SHA:
        s = split.lower()
        paths = source(split)
        m = verified_manifest(b.ROOT / "results" / assets.NAME, s)
        assert set(paths) == set(m["paths"]) == set(entry["split"][s])
        prev = Path(env["previous"]) / f"{split}_B0.npz"
        assert sha(prev) == U_SHA[split]
        records = {}
        for name, y in paths.items():
            row = m["paths"][name]
            f = Path(env["cache"]) / assets.SCENE / s / name / "predictions.npz"
            assert (
                sha(f) == row["sha256"]
                and sha(f.with_name("manifest.json")) == row["cache_manifest_sha256"]
            )
            assert row["frame_ids"] == entry["split"][s][name]
            assert row["identity"]["weights_sha256"] == env["vggt_sha"]
            with np.load(f) as z:
                native = checked(z["c2w"])
                np.testing.assert_allclose(native, to_c2w(z["w2c"]), rtol=0, atol=1e-10)
                q = relative(native)
                before = float(np.abs(q[0] - np.eye(4)).max())
                assert before < 1e-12
                q[0] = np.eye(4)
                np.testing.assert_array_equal(y, q)
                np.testing.assert_allclose(y, z["c2w_rel"], rtol=0, atol=1e-10)
            records[name] = dict(
                cache=str(f),
                sha256=row["sha256"],
                frame_ids=row["frame_ids"],
                first_c2w=native[0].tolist(),
                inverse_roundoff_frame0=before,
                max_abs_vs_anchored_relative=0.0,
                translation_sha256=hashlib.sha256(y[:, :3, 3].tobytes()).hexdigest(),
            )
        out[split] = dict(
            path=str(H / f"{split}_U.npz"),
            sha256=U_SHA[split],
            identical_B0=str(prev),
            tensor_fp32_sha256=tensor_sha(train.tensor(paths, "cpu")),
            order=sorted(paths),
            paths=records,
        )
    write(
        OUT / "input_identity_audit.json",
        dict(
            c2w="OpenCV inv(C0) @ Ci per sequence, first frame set to exact identity",
            explicit_scale_recovery=False,
            raw_unit="VGGT native. U0 position scores assume one native unit equals one metre for diagnostics.",
            splits=out,
        ),
    )


def prepare():
    assert not W.exists()
    env = audit_archive()
    entry, g, d = b.data()
    assert digest(d.state_dict()) == env["prior"]
    assets.capture_paths(Path(entry["root"]), entry)
    identity(env, entry)
    ids = schedule()
    assert tuple(ids.shape) == (1000, 4)
    x = train.tensor(source("TRAIN"), DEV)
    y = train.tensor(g, DEV)
    cfg, cals, weights = {}, {}, {}
    for name in ARMS:
        m = model(name, d)
        k = name[2]
        if k not in weights:
            weights[k] = train.calibrate(m, x, y)["weights"]
            assert (
                weights[k]
                == read(OLD / "pilot_metrics.json")[name[:4]]["calibration"]["weights"]
            )
        cals[name] = calibration(m, x, y, weights[k], int(name[-1]))
        old = read(OLD / "model_config.json")[name[:4]]
        rc = read(RROOT / "model_config.json")["R" + name[1:]]
        assert digest(m.state_dict()) == old["initial"] == rc["initial"]
        assert digest(m.head.state_dict()) == old["head"] == rc["head"]
        assert m.horizons == (1,) and not m.h0
        assert sum(v.numel() for v in m.parameters()) == rc["params"]
        cfg[name] = dict(
            **rc, architecture=name[:4], trainable=True, explicit_scale_recovery=False
        )
    write(OUT / "model_config.json", cfg)
    write(OUT / "gradient_calibration.json", cals)
    write(
        OUT / "loss_configuration.json",
        dict(
            base=weights,
            variants=read(RROOT / "loss_configuration.json")["variants"],
            P1="Same Step14C calibration() on the full U TRAIN, frozen once. Correction multipliers applied last.",
        ),
    )
    write(
        OUT / "environment.json",
        dict(
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            python=sys.version,
            numpy=np.__version__,
            gpu=subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=index,uuid,name,driver_version,memory.total,memory.free,utilization.gpu",
                    "--format=csv",
                ],
                text=True,
            ),
        ),
    )
    write(
        OUT / "experiment_protocol.json",
        dict(
            base=BASE,
            scene="office_2",
            seed=401,
            models=ARMS,
            baseline="U0",
            input="frozen VGGT, OpenCV first-frame C2W, no scale correction",
            train_paths=14,
            val_paths=3,
            frames_per_path=15,
            adam=dict(lr=0.0003, batch=4, clip=1),
            steps=[100, 1000],
            restart=True,
            context=list(b.HORIZONS),
            supervision=[1],
            head="H1 right local, anchor fixed",
            explicit_scale_recovery=False,
            train_order_file_sha256=sha(H / "schedule.npy"),
            schedule_tensor_sha256=tensor_sha(ids),
            train_tensor_sha256=tensor_sha(x),
            D1_sha256=sha(b.CK),
            D1_state=env["prior"],
            prior=str(b.CK),
            work=str(W),
            contrasts=[
                "vs U0",
                "M-G",
                "D-G",
                "D-M",
                "P1-P0",
                "C1-C0",
                "C2-C0",
                "C2-C1",
                "vs V0",
                "matched R vs U, all 18",
                "raw vs radius baselines",
            ],
            exploratory_previously_observed_VAL=True,
            selection="none, only final step",
            locked={
                n: sha(OUT / n)
                for n in [
                    "model_config.json",
                    "gradient_calibration.json",
                    "input_identity_audit.json",
                    "loss_configuration.json",
                ]
            },
        ),
    )
    W.mkdir(parents=True)
    print("Locked U only", len(ARMS), "arms")


if __name__ == "__main__":
    prepare()
