"""Only TRAIN images and frozen TRAIN predictions. No access to capture metadata."""

import cv2
import numpy as np
import torch
import time
from step14a.metrics import relative, checked
from step14cu.inference import load_pose_corrector
from .common import (
    RES,
    CU,
    C,
    OUT,
    W,
    read,
    write,
    table,
    require,
    digest,
    sha,
    split,
    Path,
)


def resize(K):
    k = K.astype(float).copy()
    k[0:2, 2] += 0.5
    k[0] *= 160 / 518
    k[1] *= 120 / 392
    return k


def verify_pixels(K, k):
    y, x = np.mgrid[:120, :160]
    p = np.stack([x.ravel() + 0.5, y.ravel() + 0.5, np.ones(x.size)])
    ray = np.linalg.inv(k) @ p
    p2 = K @ ray
    p2[:2] += 0.5
    p2[:2] *= np.array([[160 / 518], [120 / 392]])
    e = np.abs(p - p2).max()
    require(e < 1.0e-9, "Round trip")
    return e


def prepare():
    require(not (W / "vision.npz").exists(), "Existing run")
    torch.backends.cuda.matmul.allow_tf32 = False
    s = split()
    rows = read(CU / "input_identity_audit.json")["splits"]["TRAIN"]["paths"]
    m = read(next(RES.glob("step14A_*/vggt_train_pose_manifest.json")))["paths"]
    names = sorted(s["split"]["train"])
    assert (
        len(names) == 14
        and names[0] == "traj_000"
        and names == sorted(m) == sorted(rows)
    )
    ids = np.array([s["split"]["train"][n] for n in names])
    assert ids.shape == (14, 15) and set(ids.flatten()).isdisjoint(
        sum(s["split"]["val"].values(), [])
    )
    rgb = []
    kin = []
    native = []
    depth = []
    intr = []
    sources = {}
    for name, seq in zip(names, ids):
        path = rows[name]["cache"]
        ident = m[name]["identity"]
        assert rows[name]["frame_ids"] == seq.tolist() == m[name]["frame_ids"]
        assert sha(path) == rows[name]["sha256"] == m[name]["sha256"]
        with np.load(path) as z:
            p = checked(z["c2w"])
            np.testing.assert_allclose(np.linalg.inv(p)[:, :3], z["w2c"], atol=1e-6)
            native.append(p)
            assert z["depth"].shape == (15, 392, 518, 1)
            for i, a, K, d in zip(seq, ident["frames"], z["K"], z["depth"]):
                f = Path(s["root"]) / "rgb" / f"{i:06d}.png"
                assert f.name == a["name"] and sha(f) == a["sha256"]
                rgb.append(cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB))
                depth.append(cv2.resize(d, (160, 120), interpolation=cv2.INTER_LINEAR))
                k = resize(K)
                kin.append(k)
                intr.append(
                    dict(
                        trajectory=name,
                        frame=i,
                        fx518=K[0, 0],
                        fy392=K[1, 1],
                        cx518=K[0, 2],
                        cy392=K[1, 2],
                        fx=k[0, 0],
                        fy=k[1, 1],
                        cx=k[0, 2],
                        cy=k[1, 2],
                        roundtrip_max_px=verify_pixels(K, k),
                    )
                )
        sources[name] = dict(
            cache=path, sha256=sha(path), frame_ids=seq.tolist(), rgb=ident["frames"]
        )
    native = np.stack(native)
    assert np.shape(rgb) == (210, 120, 160, 3)
    table("intrinsics_audit.csv", intr)
    r = read(next(RES.glob("step14AS_*/radius_ablation/frozen_scales.json")))["TRAIN"][
        "B0-R"
    ]
    scale = np.array([r[n] for n in names])
    p0 = np.stack([relative(v) for v in native])
    p0[:, 0] = np.eye(4)
    info = {}
    poses = {}
    for prefix, group, folder in [("U", "A", CU), ("R", "B", C)]:
        meta = read(folder / "frozen_prediction_manifest.json")
        cp = folder / "checkpoint_manifest.json"
        assert sha(cp) == meta["checkpoint_sha"]
        for i, key in enumerate(
            [prefix + "0"] + [prefix + "-" + k + "1-V4" for k in "GMD"]
        ):
            tag = group + str(i)
            file = Path(meta["directory"]) / f"TRAIN_{key}.npz"
            assert sha(file) == meta["files"][file.name]
            with np.load(file) as z:
                assert sorted(z.files) == names
                expected = np.stack([z[n] for n in names])
            rec = dict(
                method=key,
                file=str(file),
                sha256=sha(file),
                frozen_array_sha256=digest(expected),
                source_input_sha256=digest(
                    native if group == "A" else poses["B0"] if i else p0
                ),
            )
            if i:
                chk = read(cp)["pilot"][key]
                assert (
                    chk["method"] == key
                    and chk["steps"] == 1000
                    and chk["sha"] == sha(chk["path"])
                )
                rec.update(
                    checkpoint=chk["path"],
                    checkpoint_sha256=chk["sha"],
                    historical_costs=meta["costs"][key],
                )
            if prefix == "U" and i:
                item = read(CU / "inference_manifest.json")["models"][key]
                assert item["source_sha256"] == chk["sha"] and item["sha256"] == sha(
                    item["checkpoint"]
                )
                cor = load_pose_corrector(item["checkpoint"], dict(item, device="cuda"))
                assert (
                    cor.method == key
                    and not cor._model.training
                    and not any(p.requires_grad for p in cor._model.parameters())
                )
                torch.cuda.synchronize()
                t = time.perf_counter()
                actual = cor.refine_poses(native, frame="first")
                torch.cuda.synchronize()
                rec.update(
                    bundle=item,
                    forward_batch_s=time.perf_counter() - t,
                    trainable_parameters=0,
                )
            elif prefix == "U":
                actual = p0
            else:
                actual = expected.copy()
                if not i:
                    test = p0.copy()
                    test[:, :, :3, 3] *= scale[:, None, None]
                    np.testing.assert_allclose(test, actual, rtol=0, atol=1e-12)
            np.testing.assert_array_equal(actual, expected)
            for p in actual:
                checked(p)
                np.testing.assert_array_equal(p[0], np.eye(4))
            poses[tag] = actual
            info[tag] = dict(
                **rec,
                max_abs_diff=float(np.max(abs(actual - expected))),
                first_identity=True,
                valid_se3=True,
            )
    np.savez(
        W / "vision.npz",
        rgb=np.array(rgb).reshape(14, 15, 120, 160, 3),
        K=np.array(kin).reshape(14, 15, 3, 3),
        depth=np.array(depth).reshape(14, 15, 120, 160),
        native=native,
        **poses,
        names=names,
        ids=ids,
        r_scale=scale,
    )
    write(
        OUT / "input_manifest.json",
        dict(
            source=s["root"],
            train=sources,
            cache_identity={k: v for k, v in ident.items() if k != "frames"},
            crop_pad_px=0,
            convention="K160 = diag(160/518,120/392,1) @ shift(+0.5,+0.5) @ K518, bilinear depth, pixel centers j+.5,i+.5",
            vision=str(W / "vision.npz"),
            sha256=sha(W / "vision.npz"),
        ),
    )
    write(
        OUT / "camera_initialization.json",
        dict(
            local=info,
            r_depth_scale=r,
            noise=False,
            gt_initialized=False,
            first="traj_000",
            axes="OpenCV C2W",
        ),
    )
    print(
        "TRAIN",
        ids.shape,
        "focal",
        np.percentile(np.array(kin)[:, 0, 0], [0, 50, 100]),
        "depth",
        np.percentile(depth, [0, 50, 100]),
        "R_scale",
        scale,
    )


if __name__ == "__main__":
    prepare()
