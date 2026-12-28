"""Read-only replay of the TRAIN VGGT inputs and the official geometry conventions."""
import os
import sys
from pathlib import Path

import cv2
import numpy as np

from step14a.assets import LOCK, SPLIT, read, sha, write
from step14a.vggt import COMMIT, OFFICIAL_WEIGHTS, _source, roundtrip, to_c2w

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
OUT = RES / "step14E1"
W = ROOT / "outputs/step14E1"
FIG = ROOT / "figures/step14E1"
REPO = Path(os.environ.get("VGGT_REPO", Path.home() / "projects/vggt-step14a"))
WEIGHTS = Path(os.environ.get("VGGT_WEIGHTS", Path.home() / ".cache/vggt/model.pt"))
D = next(RES.glob("step14D_*/input_manifest.json"))
A = next(RES.glob("step14A_*/vggt_train_pose_manifest.json"))


def input_rows():
    """Use order, IDs and digests only. Do not open VAL images or capture poses."""
    if sha(RES / SPLIT) != LOCK:
        raise ValueError("unexpected split")
    s = read(RES / SPLIT)["scenes"]["office_2"]
    m = read(D)
    rows = []
    for name, part in sorted(s["split"]["train"].items()):
        rec = m["train"][name]
        if rec["frame_ids"] != part:
            raise ValueError("order")
        for i, spec in zip(part, rec["rgb"], strict=True):
            if spec["name"] != f"{i:06d}.png":
                raise ValueError("identity")
            file = Path(m["source"]) / "rgb" / spec["name"]
            if sha(file) != spec["sha256"]:
                raise ValueError(f"unexpected image {file}")
            rows.append((name, i, file, spec["sha256"]))
    ids = [r[1] for r in rows]
    if ids != sorted(set(ids)) or not set(ids).isdisjoint(sum(s["split"]["val"].values(), [])):
        raise ValueError("TRAIN/VAL isolation")
    return rows


def resize_k(K, w, h):
    """VGGT integer pixel centers to gsplat half-pixel centers, with no padding."""
    return np.array([[w/518, 0, w/1036], [0, h/392, h/784], [0, 0, 1.]]) @ K


def audit():
    check = {}
    _source(REPO, check)
    digest = sha(WEIGHTS)
    assert digest in OFFICIAL_WEIGHTS.values()
    sys.path.insert(0, str(REPO))
    from vggt.utils import pose_enc, geometry
    from vggt.utils.load_fn import load_and_preprocess_images
    check["weights_sha256"] = digest
    check["codec_test"] = roundtrip(pose_enc)
    rows = input_rows()
    check["ids"] = [r[1] for r in rows]
    check["split"] = LOCK
    assert len(rows) == 210
    rgb = [cv2.imread(str(r[2]), cv2.IMREAD_COLOR) for r in rows]
    assert all(x.shape == (120, 160, 3) for x in rgb)
    sample = load_and_preprocess_images([str(rows[i][2]) for i in [0, 2, 80, 199]], mode="crop")
    assert list(sample.shape) == [4, 3, 392, 518]
    check["preprocess_test"] = list(sample.shape)
    check["cache_sha256"] = {}
    archive = read(A)["paths"]
    err = []
    Kall = []
    for name, rec in read(D)["train"].items():
        p = Path(rec["cache"])
        check["cache_sha256"][name] = sha(p)
        assert check["cache_sha256"][name] == rec["sha256"] == archive[name]["sha256"]
        assert archive[name]["identity"]["weights_sha256"] == digest
        assert archive[name]["identity"]["revision"] == COMMIT
        assert archive[name]["frame_ids"] == rec["frame_ids"]
        assert archive[name]["identity"]["frames"] == rec["rgb"]
        with np.load(p) as z:
            np.testing.assert_allclose(to_c2w(z["w2c"]), z["c2w"], rtol=0, atol=1e-12)
            assert z["depth"].shape == (len(rec["frame_ids"]), 392, 518, 1)
            assert (z["depth"] > 0).all() and np.isfinite(z["depth"]).all()
            Kall.extend(resize_k(z["K"], 160, 120))
            # Test inverse resize and unprojection against the source implementation.
            k = z["K"][0].astype(float)
            d = z["depth"][0, :, :, 0]
            pts = geometry.depth_to_cam_coords_points(d, k)
            v, u = np.mgrid[:392, :518]
            target = np.stack(((u+.5)*160/518, (v+.5)*120/392, np.ones_like(u)), -1)
            cam = (target @ np.linalg.inv(resize_k(k, 160, 120)).T) * d[..., None]
            err.append(np.max(np.abs(pts - cam)))
    check["ray_test_max_abs"] = float(max(err))
    assert max(err) < 2e-6
    check["mean_K160"] = np.array(Kall).mean(0).tolist()
    write(OUT / "audit_vggt.json", check)
    print(check["mean_K160"], check["codec_test"], max(err))


if __name__ == "__main__":
    audit()
