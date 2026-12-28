"""Evaluate training integrity without importing any evaluator or label reader."""

import sys
import pandas as pd
import torch
from .common import *


def record(m):
    info = read(R / (m + "_fit.json"))
    path = R / (m + "_curve.csv")
    assert sha(path) == info["curve_sha"] and info["trainer_sha"] == sha(
        ROOT / "scripts/step14e2/fit.py"
    )
    x = pd.read_csv(path)
    cfg = read(HR / "E5a-F_fit.json")
    assert info["config"] == cfg["cfg"] and info["schedule_sha"] == cfg["schedule_sha"]
    if m not in ["smoke", "boundary"]:
        assert len(x) == 3000 and sorted(map(int, info["steps"])) == STEPS
        assert digest(x.idx.to_numpy()) == cfg["schedule_sha"]
        if m.endswith("-J"):
            assert (
                not x.joint[:600].any()
                and x.joint[600:].all()
                and info["first_change"] == 601
            )
            ref = read(R / (m[:2] + "-F_fit.json"))
            for k in ["initial_cameras", "scene_sha", "init_sha", "schedule_sha"]:
                assert info[k] == ref[k]
        else:
            assert not x.joint.any() and all(
                q["camera_sha"] == info["initial_cameras"]
                for q in info["steps"].values()
            )
    assert (
        np.isfinite(
            x[["loss", "psnr", "alpha", "gradient", "pose_grad_t", "pose_grad_r"]]
        )
        .all()
        .all()
    )
    for step, item in info["steps"].items():
        checked_artifact(item)
        assert item["gaussians"] == 24000
    return info, x


def reproduction():
    rep, x = record("replay-F")
    h = pd.read_csv(HR / "E5a-F_curve.csv")
    info = read(HR / "E5a-F_fit.json")
    assert all(info[k] == rep[k] for k in ["scene_sha", "init_sha", "schedule_sha"])
    np.testing.assert_array_equal(h.idx, x.idx)

    def load(path):
        return torch.load(path, map_location="cpu", weights_only=True)

    a = load(H / "E5a-F.pt")
    b = load(W / "replay-F/3000.pt")
    assert torch.equal(a["c2w"], b["c2w"])
    q = dict(
        same_cameras=True,
        same_init=True,
        same_schedule=True,
        first_loss_delta=float(x.loss.iloc[0] - h.loss.iloc[0]),
        loss_mae=float(abs(x.loss - h.loss).mean()),
        last500_loss_delta=float(x.loss.tail(500).mean() - h.loss.tail(500).mean()),
        sampled_psnr_last500_delta=float(
            x.psnr.tail(500).mean() - h.psnr.tail(500).mean()
        ),
        endpoint_mean_abs={
            k: float((v - b["gaussians"][k]).abs().mean())
            for k, v in a["gaussians"].items()
        },
        reference=artifact(H / "E5a-F.pt"),
        replay=rep["steps"]["3000"],
        note="Independent 3000-step replication using E5a initialization. Checkpoints never feed main training. GPU reductions may differ. Full NVS comparison is deferred to the common post-seal reader.",
    )
    write(R / "reproduction.json", q)
    print(q)


def smoke():
    a, b = [record(n)[0] for n in ["smoke", "boundary"]]
    assert (
        a["movement"]["changed_cameras"] == 0
        and b["first_gradient"] == b["first_change"] == 601
    )
    assert (
        b["checks"]["601"]["xyz_changed"]
        and b["checks"]["600"]["camera_sha"] == a["initial_cameras"]
    )
    write(
        R / "preflight.json",
        dict(
            fixed=30,
            boundary=602,
            first_gradient=601,
            first_change=601,
            reference_fixed=True,
            smoke_checkpoints=[a["steps"], b["steps"]],
        ),
    )


def collect(mode):
    items = {}
    rows = []
    names = RUNS[:6] if mode == "F" else RUNS
    for m in ["replay-F", *names]:
        info, x = record(m)
        items[m] = dict(steps=info["steps"], curve=info["curve_sha"])
        rows.append(
            dict(
                run=m,
                steps=len(x),
                train_s=info["train_s"],
                peak_mib=info["peak_mib"],
                blank=info["blank_steps"],
                loss_first100=x.loss[:100].mean(),
                loss_last500=x.loss[-500:].mean(),
                mean_loss=x.loss.mean(),
                zero_gradient_steps=info["zero_grad_updates"],
                **info["movement"],
            )
        )
    table("train_status.csv", rows)
    if mode == "F":
        write(R / "fixed.json", items)
    else:
        assert all(items[k] == v for k, v in read(R / "fixed.json").items())
        assert not (R / "frozen_manifest.json").exists()
        paths = [
            H / "E5a.npz",
            R / "pose_seal.json",
            R / "protocol.md",
            R / "inputs.json",
            R / "weights.json",
            R / "initialization_audit.json",
        ]
        for i in range(6):
            paths.extend([W / f"S{i}.npz", W / f"S{i}_init.pt"])
        assert sha(H / "E5a.npz") == read(R / "inputs.json")["files"]["E5a.npz"]
        write(
            R / "frozen_manifest.json",
            dict(
                runs=items,
                inputs=[artifact(f) for f in paths],
                main_steps=36000,
                independent_reproduction=3000,
                selection="Always step 3000",
                diagnostic_steps=STEPS,
            ),
        )
        sealed()


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "preflight":
        smoke()
    elif mode == "replay":
        reproduction()
    elif mode in ["F", "J"]:
        collect(mode)
    else:
        raise ValueError(mode)
