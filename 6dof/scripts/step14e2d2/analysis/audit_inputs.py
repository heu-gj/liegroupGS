"""Independent TRAIN-only audit of the real historical inputs, before run.sh."""

from importlib.metadata import version
from pathlib import Path
import os

import numpy as np
import torch

from step14e2d2.run import (
    D1,
    E1,
    DR,
    ROOT,
    checked,
    read_inputs,
    read,
    write,
    initialize,
)
from step14e2d2.experiment import digest
from step14e1.paths import SPLIT_FILE, sha


def audit():
    assert __debug__
    info = read(E1 / "E5a_init.json")
    src = read(D1 / "sources.json")["sources"]["A"]["poses"]
    seal = read(D1 / "prediction_seal.json")
    checked(D1 / "frozen.json", seal["frozen_sha"])
    assert read(D1 / "frozen.json")["main"] == 1000
    scene, state, cams, idx, inputs = read_inputs()
    cache = (
        Path(os.getenv("E5A_DIR", str(Path(src["path"]).parent))) / "vggt_high160.npz"
    )
    predictions = Path(os.getenv("D1_PREDICTIONS", seal["predictions"]["path"]))
    equal = np.testing.assert_array_equal
    with np.load(checked(cache, src["sha256"]), allow_pickle=False) as high, np.load(
        predictions, allow_pickle=False
    ) as bank:
        raw, corrected = bank["A_R0_0"], bank["A_R4_1000"]
        for k in ("ids", "K", "rgb"):
            equal(scene[k], high[k])
        equal(high["c2w"], raw)
        equal(corrected[::15], raw[::15])
        s = float(2.0 / np.median(high["depth"][high["depth"] > 0]))
        assert s == info["scale"]
        equal(scene["depth"], (high["depth"] * s).astype("f"))
    for source, target in ((raw, scene["c2w"]), (corrected, cams)):
        check = np.linalg.solve(np.broadcast_to(raw[0], source.shape), source)
        check[:, :3, 3] *= s
        np.testing.assert_allclose(check, target, atol=1e-10, rtol=0)
    assert all(np.isfinite(scene[k]).all() for k in ("K", "depth", "c2w"))
    assert all(torch.isfinite(v).all() for v in state.values())
    streams = read(DR / "experiment_protocol.json")["streams"]
    equal(
        np.random.default_rng(streams["images"]).integers(0, 210, 3000),
        scene["schedule"],
    )
    i, y, x = idx
    grid_id = i * 768 + ((y - 2) // 5) * 32 + (x - 2) // 5
    assert (
        len(np.unique(grid_id)) == 24000
        and digest(grid_id) == info["sample_indices_sha"]
    )
    rgb = torch.as_tensor(scene["rgb"][idx] / 255.0, dtype=torch.float32)
    equal(state["color"].numpy(), torch.logit(rgb.clamp(0.01, 0.99)).numpy())
    orig = state["xyz"].numpy()
    xyz, details, _ = initialize(scene, cams, orig, idx)
    motion = cams @ np.linalg.inv(scene["c2w"])
    transported = np.einsum(
        "nij,nj->ni", motion[i], np.column_stack((orig, np.ones(len(i))))
    )
    err = float(np.max(abs(transported[:, :3] - xyz["G2"])))
    assert err < 2e-6
    equal(xyz["G0"], xyz["G1"])
    report = dict(
        start_commit="8000ea50e5a9a182f557a8295de45314c4383fa2",
        train_only=True,
        source_frames=len(np.unique(i)),
        anchors=len(raw[::15]),
        original_points=len(orig),
        input_sha256=inputs,
        split_sha256=sha(SPLIT_FILE),
        vggt_high160_sha256=src["sha256"],
        predictions_keys=["A_R0_0", "A_R4_1000"],
        raw_sha256=digest(raw),
        frozen_sha256=seal["frozen_sha"],
        exact_matches=[
            "ids",
            "K",
            "rgb",
            "raw",
            "anchor_poses",
            "depth_scaled_once",
            "scene_scale",
            "source_ids",
            "initial_color",
            "schedule",
            "G0=G1 XYZ",
        ],
        G2_transport_abs_max=err,
        cloud_sha256={g: v["xyz_sha"] for g, v in details.items()},
        versions={
            p: version(p) for p in ["torch", "numpy", "gsplat", "lpips", "torchvision"]
        },
    )
    return report


if __name__ == "__main__":
    doc = audit()
    dest = ROOT / "results/step14E2D2/input_audit.json"
    if dest.exists():
        assert read(dest) == doc
    else:
        write(dest, doc)
    print(doc, flush=True)
