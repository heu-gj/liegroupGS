"""Frozen-only checkpoint reader. Use unmodified Step14E-1 VAL metrics."""

import sys, time, json
import torch
from step14e1.evaluate import (
    _metric,
    _reference,
    gauges,
    frozen_renderer,
    _images,
    _means,
    _resolutions,
    PROTOCOLS,
    cuda,
    _pose_records,
)
from .common import *
from .pose import aligned_stats


def train_scores(render, pose, k, images, ids):
    n, h, w, _ = images.shape
    p = cuda(pose)
    K = cuda(np.broadcast_to(k, (n, 3, 3)).copy())
    chunk = 10 if w == 160 else 4
    rows = []
    for j in range(0, n, chunk):
        sl = slice(j, j + chunk)
        rgb, alpha = render(p[sl], K[sl], w, h)
        err = (rgb.clamp(0, 1) - cuda(images[sl]) / 255).square().mean((1, 2, 3))
        a = alpha.flatten(1)
        scores = (
            torch.stack(
                [-10 * torch.log10(err.clamp_min(1e-8)), a.mean(1), a.amax(1)], 1
            )
            .cpu()
            .numpy()
        )
        assert np.isfinite(scores).all()
        rows.extend(
            dict(
                **id_,
                width=w,
                psnr=float(v),
                alpha_mean=float(m),
                blank=bool(mx == 0),
                low=bool(m < 0.1),
            )
            for id_, (v, m, mx) in zip(ids[sl], scores)
        )
    assert len(rows) == 210
    return rows


@torch.no_grad()
def score(runs):
    archive = sealed()
    assert set(runs) <= set(archive["runs"]) and len(set(runs)) == len(runs)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    for item in read(HR / "highres_capture.json")["output"].values():
        assert sha(H / item["name"]) == item["sha256"]
    path = W / "scores"
    path.mkdir(exist_ok=True)
    ids, tracks, gt, query, gt_k, rgb, meta = _reference()
    metric, mp = _metric()
    with np.load(H / "E5a.npz") as z:
        shared = z["c2w"]
        caches = list(
            _resolutions(
                z["K"], z["rgb"], H / "highres_val.npz", gt_k, rgb, meta, PROTOCOLS
            )
        )
    sh = digest(shared[:, :3, 3])
    assert sh == read(R / "inputs.json")["shared_centres_sha256"]
    provenance = dict(
        shared_centres_sha256=sh,
        query_sha256=digest(query),
        val_rgb_sha=digest(rgb["val"]),
        native_val_rgb_sha=digest(caches[1][4]),
        metric=mp,
        script=sha(Path(__file__)),
        manifest=sha(R / "frozen_manifest.json"),
    )
    for step in [3000, *STEPS[:-1]]:
        for run in runs:
            tick = time.perf_counter()
            ck = archive["runs"][run]["steps"][str(step)]
            target = path / f"{run}_{step}.json"
            if target.exists():
                old = read(target)
                assert old["sha"] == ck["sha256"] and old["provenance"] == provenance
                if step == 3000:
                    checked_artifact(old["image"])
                continue
            with np.load(
                H / "E5a.npz" if run == "replay-F" else W / f"{run[:2]}.npz"
            ) as z:
                np.testing.assert_array_equal(z["ids"].ravel(), ids)
                np.testing.assert_array_equal(z["rgb"], rgb["train"])
                initial, K = z["c2w"], z["K"]
            state = torch.load(ck["path"], map_location="cuda", weights_only=True)
            assert (state["run"], state["step"]) == (run, step)
            render = frozen_renderer(state)
            end = state["c2w"].cpu().numpy()
            assert digest(end) == ck["camera_sha"]
            maps = gauges(gt, end, shared, tracks)
            before = gauges(gt, initial, shared, tracks)
            _, pt, pf = _pose_records(run, initial, end, gt, tracks, ids, maps)
            rec = dict(
                run=run,
                step=step,
                sha=ck["sha256"],
                provenance=provenance,
                transforms={p: m.as_dict() for p, m in maps.items()},
                queries={},
                summary=[],
                val=[],
                train=[],
                pose=pf if step == 3000 else [],
                pose_traj=pt if step == 3000 else [],
            )
            geo = {}
            for p, m in maps.items():
                a = aligned_stats(m.poses(end), gt, tracks)
                b = aligned_stats(before[p].poses(initial), gt, tracks)
                geo[p] = dict(
                    ate_m=a["ate"],
                    rot_deg=a["rot_rmse"],
                    initial_ate_m=b["ate"],
                    initial_rot_deg=b["rot_rmse"],
                    **a,
                )
            for res, _, vk, tr, va, _ in caches:
                width = tr.shape[2]
                tk = np.diag([width / 160, width / 160, 1.0]) @ K
                train = train_scores(render, end, tk, tr, meta["train"])
                rec["train"] += train
                tpsnr = float(np.mean([q["psnr"] for q in train]))
                for p in PROTOCOLS:
                    q = maps[p].inverse().poses(query)
                    rec["queries"][p] = digest(q)
                    dest = (
                        np.empty(va.shape, np.float32)
                        if step == 3000 and width == 160 and p == "P2_shared"
                        else None
                    )
                    rows = _images(
                        render, metric, q, vk, va, meta["val"], "val", p, run, dest
                    )
                    scores = _means(rows)
                    assert scores["views"] == 45 and not scores["failures"], [
                        row for row in rows if row["status"] != "ok"
                    ]
                    if dest is not None:
                        image = path / (run + ".npy")
                        np.save(image, dest)
                        rec["image"] = artifact(image)
                    rec["val"] += [dict(width=width, **row) for row in rows]
                    rec["summary"].append(
                        dict(
                            protocol=p,
                            width=width,
                            height=va.shape[1],
                            **scores,
                            train_psnr=tpsnr,
                            gap_db=tpsnr - scores["psnr"],
                            train_blank=sum(q["blank"] for q in train),
                            train_low=sum(q["low"] for q in train),
                            **geo[p],
                        )
                    )
            rec["seconds"] = time.perf_counter() - tick
            write(
                target,
                json.loads(
                    json.dumps(rec, default=lambda x: x.item(), allow_nan=False)
                ),
            )
            print(
                run,
                step,
                "shared db",
                round(rec["summary"][3]["psnr"], 5),
                "seconds",
                round(rec["seconds"], 2),
                flush=True,
            )


if __name__ == "__main__":
    score(sys.argv[1:])
