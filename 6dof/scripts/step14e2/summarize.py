"""Integrity checks and reproducible reduction of checkpoint ledgers."""

import sys
import pandas as pd
from .common import *
from .paired import costs


def broken_support(frozen):
    summary = []
    rows = []
    src = pd.read_csv(R / "initial_source_frames.csv").set_index(["method", "frame"])
    for run in RUNS:
        path = R / (run + "_curve.csv")
        assert sha(path) == frozen["runs"][run]["curve"]
        x = pd.read_csv(path)
        x["zero_pose_grad"] = (x.joint == 1) & (x.pose_grad_t + x.pose_grad_r == 0)
        x["unexplained_zero"] = x.zero_pose_grad & (x.idx != 0) & (x.blank == 0)
        for fid, g in x.groupby("frame"):
            m = src.loc[run[:2], fid]
            rows.append(
                dict(
                    run=run,
                    frame=fid,
                    idx=g.idx.iloc[0],
                    initial_source_error_px=m.median_px,
                    steps=len(g),
                    updates=g.joint.sum(),
                    blank=g.blank.sum(),
                    zero_pose_grad=g.zero_pose_grad.sum(),
                    unexplained=g.unexplained_zero.sum(),
                    min_alpha=g.alpha.min(),
                    max_alpha=g.alpha.max(),
                )
            )
        summary.append(
            dict(
                run=run,
                blank=x.blank.sum(),
                blank_cameras=x[x.blank == 1].frame.nunique(),
                always_blank=(x.groupby("frame").blank.mean() == 1).sum(),
                zero_pose_grad=x.zero_pose_grad.sum(),
                fixed_anchor=(x.zero_pose_grad & (x.idx == 0)).sum(),
                other_blank=(x.zero_pose_grad & (x.idx != 0) & (x.blank == 1)).sum(),
                unexplained_zero=x.unexplained_zero.sum(),
            )
        )
    table("train_support.csv", rows)
    table("train_exceptions.csv", summary)


def reduce_scores(endpoints=False):
    archive = sealed()
    from step14e1.evaluate import _reference, _means

    _, _, _, _, _, rgb, metadata = _reference()
    ids = [r["frame"] for r in metadata["val"]]
    assert sorted(ids) == ids
    all_runs = RUNS + ["replay-F"]
    provenance = read(W / "scores/S0-F_3000.json")["provenance"]
    assert provenance["script"] == sha(
        Path(__file__).with_name("score.py")
    ) and provenance["manifest"] == sha(R / "frozen_manifest.json")
    assert (
        provenance["shared_centres_sha256"]
        == read(R / "inputs.json")["shared_centres_sha256"]
    )
    ep, views, trains, traj, convergence, intermediate, rep, pose, pt = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    images = dict(GT=rgb["val"].astype("f") / 255)
    ledger = []
    for run in all_runs:
        for step in ([3000] if endpoints else STEPS):
            fp = W / f"scores/{run}_{step}.json"
            rec = read(fp)
            assert rec["provenance"] == provenance
            assert (rec["run"], rec["step"], rec["sha"]) == (
                run,
                step,
                archive["runs"][run]["steps"][str(step)]["sha256"],
            )
            tag = dict(run=run, step=step)
            ledger.append(
                dict(
                    **tag,
                    checkpoint=rec["sha"],
                    ledger_sha=sha(fp),
                    seconds=rec["seconds"],
                    transforms=rec["transforms"],
                    queries=rec["queries"],
                    shared_centres_sha256=provenance["shared_centres_sha256"],
                )
            )
            assert (
                len(rec["summary"]) == 8
                and len(rec["val"]) == 360
                and len(rec["train"]) == 420
            )
            for x in rec["summary"]:
                q = [
                    z
                    for z in rec["val"]
                    if z["protocol"] == x["protocol"] and z["width"] == x["width"]
                ]
                assert [r["frame"] for r in q] == ids and x["failures"] == 0
                for k, v in _means(q).items():
                    assert x[k] == v
                primary = run in RUNS
                for t in sorted(set(z["trajectory"] for z in q)):
                    block = [z for z in q if z["trajectory"] == t]
                    assert len(block) == 15
                    traj.append(
                        dict(
                            **tag,
                            width=x["width"],
                            protocol=x["protocol"],
                            trajectory=t,
                            **_means(block),
                        )
                    )
                (convergence if primary else rep).append(dict(**tag, **x))
                if step == 3000 and primary:
                    ep.append(dict(**tag, **x))
            for v in rec["val"]:
                (views if step == 3000 and primary else intermediate).append(
                    dict(**tag, **v)
                )
            trains.extend(dict(**tag, **v) for v in rec["train"])
            if step == 3000:
                checked_artifact(rec["image"])
                if primary:
                    images[run] = np.load(rec["image"]["path"])
                pose.extend(dict(**tag, **v) for v in rec["pose"])
                pt.extend(dict(**tag, **v) for v in rec["pose_traj"])
    assert len({x["queries"]["P2_shared"] for x in ledger}) == 1
    assert len(ep) == 96 and len(views) == 4320
    target = W / "renders.npz"
    if not target.exists():
        np.savez(target, **images)
    with np.load(target) as data:
        for key in images:
            np.testing.assert_array_equal(data[key], images[key])
    table("summary.csv", ep)
    table("per_view.csv", views)
    table(
        "per_trajectory.csv",
        [r for r in traj if r["step"] == 3000 and r["run"] in RUNS],
    )
    table("final_pose_frames.csv", pose)
    table("final_pose_trajectories.csv", pt)
    table(
        "efficiency.csv",
        [
            dict(run=k, inference_ms=v["correction_ms"], **v)
            for k, v in costs(archive).items()
        ],
    )
    broken_support(archive)
    ref = pd.read_csv(HR / "E5a-F_summary.csv")
    comparisons = []
    for s in rep + ep:
        if s["run"] not in ("replay-F", "S0-F") or s["step"] != 3000:
            continue
        hist = ref[
            (ref.resolution == f"{s['width']}x{s['height']}")
            & (ref.protocol == s["protocol"])
        ]
        if not len(hist):
            continue
        rec = {k: s[k] for k in ["run", "width", "protocol"]}
        for k in ["psnr", "ssim", "lpips", "train_psnr", "ate", "rot_rmse"]:
            rec[k] = s[k]
            rec["historical_" + k] = hist.iloc[0][k]
            rec["delta_" + k] = s[k] - hist.iloc[0][k]
        comparisons.append(rec)
    table("replication.csv", comparisons)
    if endpoints:
        return
    assert len(convergence) == 768 and len(rep) == 64
    table("convergence.csv", convergence)
    table("replay.csv", rep)
    table("other_views.csv", intermediate)
    table(
        "other_trajectories.csv",
        [r for r in traj if r["step"] != 3000 or r["run"] == "replay-F"],
    )
    table("train_views.csv", trains)
    write(
        R / "score_audit.json",
        dict(
            provenance=provenance,
            records=ledger,
            render_bank=artifact(target),
            train_renders=len(trains),
            val_renders=len(views) + len(intermediate),
            failures=0,
        ),
    )


if __name__ == "__main__":
    reduce_scores("--endpoints" in sys.argv)
