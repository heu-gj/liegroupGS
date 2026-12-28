"""Read-only numerical and file checks on the fully scored server run."""

from PIL import Image
import pandas as pd
from .common import *

MODES = {"P0", "P1", "P2", "P2_shared"}


def csvdata(name, count=None):
    x = pd.read_csv(R / (name + ".csv"))
    if count is not None:
        assert len(x) == count, (name, len(x), count)
    return x


def check():
    frozen = sealed()
    p = pose_seal()
    assert p["protocol_sha"] == sha(R / "protocol.md")
    with np.load(W / "poses.npz") as z:
        for k, h in p["arrays"].items():
            assert digest(z[k]) == h
            np.testing.assert_allclose(z[k][::15], z["R0"][::15], atol=1e-6)
    w = read(R / "weights.json")
    checked_artifact(w["d1"])
    for k in MODELS:
        item = w["models"][k]
        checked_artifact(item["pilot"])
        assert sha(item["checkpoint"]) == item["sha256"]
    ref = read(R / "inputs.json")
    checked_artifact(ref["VGGT"])
    for key, h in ref["files"].items():
        assert sha(H / key) == h, key
    for h in read(HR / "highres_capture.json")["output"].values():
        assert sha(H / h["name"]) == h["sha256"]
    for path, h in csvdata("history")[["source", "sha"]].values:
        assert sha(ROOT / path) == h
    scores = read(R / "score_audit.json")
    checked_artifact(scores["render_bank"])
    assert (
        scores["render_bank"]["sha256"]
        == read(R / "region_audit.json")["renders_sha256"]
    )
    assert scores["provenance"]["script"] == sha(Path(__file__).with_name("score.py"))
    assert scores["provenance"]["manifest"] == sha(R / "frozen_manifest.json")
    assert (
        scores["train_renders"] == 43680
        and scores["val_renders"] == 37440
        and scores["failures"] == 0
    )
    ledger = scores["records"]
    assert len(ledger) == 104
    assert {q["shared_centres_sha256"] for q in ledger} == {
        ref["shared_centres_sha256"]
    }
    assert len({q["queries"]["P2_shared"] for q in ledger}) == 1
    assert len({(q["run"], q["step"]) for q in ledger}) == 104
    for r in ledger:
        key = r["run"]
        assert sha(W / f"scores/{key}_{r['step']}.json") == r["ledger_sha"]
        assert frozen["runs"][key]["steps"][str(r["step"])]["sha256"] == r["checkpoint"]
        assert r["transforms"]["P2_shared"] == ledger[0]["transforms"]["P2_shared"]
    for k, meta in frozen["runs"].items():
        assert sha(R / (k + "_curve.csv")) == meta["curve"]
        x = csvdata(k + "_curve", 3000)
        assert digest(x.idx.to_numpy()) == ref["schedule_sha"]
        assert np.isfinite(x.drop(columns="run")).all().all()
        np.testing.assert_array_equal(x.joint, (x.step > 600) & k.endswith("-J"))
    assert csvdata("train_exceptions", 12).unexplained_zero.sum() == 0
    assert csvdata("step0_checks", 12).max_train_psnr_diff.max() < 0.001
    pose = csvdata("pose_summary", 40)
    frames = csvdata("pose_frames", 8400)
    for q in pose.itertuples():
        f = frames[(frames.method == q.method) & (frames.protocol == q.protocol)]
        assert f.frame.nunique() == len(f) == 210
        actual = np.sqrt((f[["t_mm", "r_deg"]] ** 2).mean())
        np.testing.assert_allclose(actual, [q.t_mm, q.r_deg], atol=1e-6)
    csvdata("pose_trajectory", 560)
    csvdata("pose_subsets", 720)
    x = csvdata("pose_rpe", 3600)
    g = x[x.subset == "all210"]
    np.testing.assert_array_equal(g.pairs, 14 * (15 - g.k))
    full = pd.concat([csvdata("convergence", 768), csvdata("replay", 64)])
    ep = csvdata("summary", 96)
    ids = ["run", "step", "protocol", "width"]
    assert (
        set(full.protocol) == MODES
        and set(full.width) == {160, 640}
        and set(full.step) == set(STEPS)
    )
    assert set(full.run) == set(frozen["runs"])
    assert not full.duplicated(ids).any()
    last = full[(full.step == 3000) & (full.run != "replay-F")]
    pd.testing.assert_frame_equal(last.reset_index(drop=True), ep, check_dtype=False)
    v = pd.concat([csvdata("per_view", 4320), csvdata("other_views", 33120)])
    assert not v.duplicated(ids + ["frame"]).any() and (v.status == "ok").all()
    assert (
        v.frame.nunique() == 45 and (v.groupby(ids + ["trajectory"]).size() == 15).all()
    )
    cols = ["psnr", "ssim", "lpips", "alpha_mean", "alpha_gt_half"]
    means = v.groupby(ids)[cols].mean().sort_index()
    np.testing.assert_allclose(means, full.set_index(ids).sort_index()[cols], atol=1e-9)
    tracks = pd.concat(
        [csvdata("per_trajectory", 288), csvdata("other_trajectories", 2208)]
    )
    np.testing.assert_allclose(
        v.groupby(ids + ["trajectory"])[cols].mean().sort_index(),
        tracks.set_index(ids + ["trajectory"]).sort_index()[cols],
        atol=1e-9,
    )
    tr = csvdata("train_views", 43680)
    assert tr.frame.nunique() == 210 and not set(tr.frame) & set(v.frame)
    idx = ["run", "step", "width"]
    assert not tr.duplicated(idx + ["frame"]).any()
    np.testing.assert_allclose(
        tr.groupby(idx).psnr.mean().sort_index(),
        full.groupby(idx).train_psnr.mean().sort_index(),
        atol=1e-9,
    )
    np.testing.assert_allclose(full.gap_db, full.train_psnr - full.psnr, atol=1e-9)
    endpoints = ep.set_index(["run", "protocol", "width"])
    for row in csvdata("paired", 144).itertuples():
        a, b = [
            endpoints.loc[(k, row.protocol, row.width)]
            for k in (row.candidate, row.reference)
        ]
        for key in ["psnr", "ssim", "lpips", "ate_m", "rot_deg"]:
            np.testing.assert_allclose(
                a[key] - b[key], getattr(row, "delta_" + key), atol=1e-9
            )
    for name, n in [
        ("paired_trajectories", 432),
        ("paired_views", 6480),
        ("paired_checkpoints", 1152),
        ("paired_interactions", 48),
        ("region_frames", 3780),
    ]:
        csvdata(name, n)
    png = {q.stem for q in FIG.glob("*.png")}
    assert png == {q.stem for q in FIG.glob("*.pdf")}
    assert len(png) >= 27 and {int(n[:2]) for n in png} == set(range(1, 28))
    for n in sorted(png):
        with Image.open(FIG / (n + ".png")) as im:
            im.verify()
        buf = (FIG / (n + ".pdf")).read_bytes()
        assert buf.startswith(b"%PDF") and buf.strip().endswith(b"%%EOF")
    tx = (R / "tables.tex").read_text()
    assert tx.count(r"\begin{table*}") == tx.count(r"\end{table*}") == 6
    for part in tx.split(r"\begin{tabular}")[1:]:
        lines = [l for l in part.split(r"\end{tabular}")[0].splitlines() if "&" in l]
        assert len({l.count("&") for l in lines}) == 1 and all(
            l.endswith(r"\\") for l in lines
        )
    print(
        f"Verified 10 poses, 104 checkpoints, {len(v)} validation renders, {len(tr)} mapping renders, 144 contrasts and {len(png)} figure pairs."
    )


if __name__ == "__main__":
    check()
