"""Independent read-only verification. No training or Sim(3) fit."""

import sys
import pandas as pd
from .common import *
from .freeze import verify
from .train import batches
from .objective import mapping
from step14a.metrics import errors


def df(stem):
    return pd.read_csv(R / (stem + ".csv"))


def main():
    if not __debug__:
        raise RuntimeError("run with checks enabled")
    plan = read(R / "plan.json")
    assert plan["protocol"] == sha(R / "protocol.md") and plan["steps"] == STEPS
    route = read(R / "routes.json")
    sources = read(R / "sources.json")
    assert sources["manifest"] == sha(R / "routes.json") and sources["frames"] == sha(
        R / "frame_manifest.csv"
    )
    checked(sources["train"])
    for f, h in route["files"].items():
        assert sha((S if f.endswith("py") else R) / f) == h
    for k in ["B", "Dev", "C"]:
        vg = read(R / f"vggt_{k}.json")
        assert vg["scene_forwards"] == 1 and len(vg["attention"]) == 24
        assert all(row["tokens"] == 1041 * 15 * SETS[k] for row in vg["attention"])
        assert (
            vg["input"] == route["sets"][k]["rgb"]
            and sources["sources"][k]["reference"] == route["sets"][k]["gt"]
        )
        checked(vg["input"])
        checked(vg["output"])
    sealed = read(R / "prediction_seal.json")
    assert sealed["frozen_sha"] == sha(R / "frozen.json")
    verify(read(R / "frozen.json"))
    for stage, n in [("smoke", 100), ("pilot", 1000)]:
        info = read(R / (stage + ".json"))
        prefix = "smoke_" if stage == "smoke" else ""
        assert info["passed"] and info["curves"] == sha(R / (prefix + "curves.csv"))
        assert info["trend"] == sha(R / (prefix + "trend.csv"))
        curves = df(prefix + "curves")
        assert (
            np.isfinite(curves.drop(columns="method")).all().all()
            and curves.grad.min() > 0
        )
        for m, item in info["models"].items():
            assert item["steps"] == n and item["batch_sha"] == digest(
                batches(MODELS[m][1], n)
            )
            for ck in item["checkpoints"]:
                checked(ck)
            np.testing.assert_array_equal(
                curves.loc[curves.method == m, "step"], np.arange(1, n + 1)
            )
    audit = read(R / "pose_audit.json")
    assert audit["alignment_sha256"] == sha(R / "pose_alignment.json")
    for k, v in audit["files"].items():
        assert sha(R / k) == v["sha256"]
    t = df("pose_summary")
    frames = df("pose_frames")
    tracks = df("pose_trajectory")
    keys = ["dataset", "method", "step"]
    assert len(frames) == 24150 and len(t) == 140 and len(tracks) == 1610
    for group, cols, n in [(t, keys, None), (tracks, keys + ["trajectory"], 15)]:
        out = group.set_index(cols).sort_index()
        by = frames.groupby(cols)
        pd.testing.assert_index_equal(out.index, by.size().index)
        if n:
            assert by.size().eq(n).all()
        for metric in ["t_mm", "r_deg", "oracle_mm"]:
            x = np.sqrt(frames.assign(sq=frames[metric] ** 2).groupby(cols).sq.mean())
            np.testing.assert_allclose(x, out[metric], rtol=1e-8, atol=1e-7)
    maps = read(R / "pose_alignment.json")["maps"]
    with np.load(checked(sealed["predictions"])) as z:
        assert len(z.files) == len(sealed["arrays"]) == 116
        for k, v in sources["sources"].items():
            g = np.load(checked(v["reference"]))["c2w"]
            p0 = z[k + "_R0_0"]
            raw = np.load(checked(v["poses"]))["c2w"]
            np.testing.assert_array_equal(raw, p0)
            m = mapping(maps[k])
            for rec in t[t.dataset == k].itertuples():
                key = f'{k}_{rec.method}_{0 if rec.method=="R0" else rec.step}'
                p = z[key]
                assert digest(p) == sealed["arrays"][key]
                np.testing.assert_array_equal(p[::15], p0[::15])
                d, a = errors(g, m.poses(p))
                out = frames[
                    (frames.dataset == k)
                    & (frames.method == rec.method)
                    & (frames.step == rec.step)
                ]
                np.testing.assert_allclose(out.t_mm, d * 1e3, atol=1e-6)
                np.testing.assert_allclose(out.r_deg, a, atol=1e-6)
                assert rec.oracle_mm <= min(rec.initial_t_mm, rec.t_mm) + 1e-6
    gen = df("generalization").merge(
        df("trend"), on=["method", "step"], suffixes=["", "_trend"]
    )
    assert len(gen) == 28
    for part in ["train_mm", "train_deg", "dev_mm", "dev_deg"]:
        np.testing.assert_allclose(
            gen[part], gen[part + "_trend"], rtol=1e-5, atol=1e-4
        )
    local = df("local_direction")
    joined = t[t.step == 1000].merge(
        local, on=["dataset", "method"], suffixes=["", "_local"]
    )
    assert len(joined) == 20
    for col in ["local_mm", "local_deg"]:
        np.testing.assert_allclose(joined[col], joined[col + "_local"], atol=1e-6)
    pairs = df("paired_summary")
    assert len(pairs) == 32 and len(df("paired_rpe")) == 192
    print(
        "Verified raw inputs, models, prediction bank, RMS for all 140 groups and 1610 trajectories, 24150 frame scores and 28 checkpoint trends"
    )
    return dict(
        frames=len(frames),
        summaries=len(t),
        trajectories=len(tracks),
        pairs=len(pairs),
        checkpoints=len(df("model_sha256")),
        predictions=len(sealed["arrays"]),
    )


def presentation(counts):
    pngs = sorted(FIG.glob("*.png"))
    assert len(pngs) == len(list(FIG.glob("*.pdf"))) == 15
    for p in pngs:
        assert p.read_bytes().startswith(b"\x89PNG") and p.with_suffix(
            ".pdf"
        ).read_bytes().startswith(b"%PDF")
    assert (R / "tables.tex").read_text().count("\\label{") >= 1
    print("All 15 pairs and LaTeX source present")
    if "--publish" in sys.argv:
        files = {
            str(p.relative_to(ROOT)): sha(p)
            for loc in [S, R, FIG]
            for p in sorted(loc.iterdir())
            if p.is_file() and p.name != "verification.json"
        }
        write(R / "verification.json", dict(files=files, **counts))
    elif (R / "verification.json").exists():
        for name, h in read(R / "verification.json")["files"].items():
            assert sha(ROOT / name) == h, name


if __name__ == "__main__":
    presentation(main())
