"""Read-only checks on all private files and recomputation of released RMSEs."""

from .common import *
import pandas as pd


def main():
    if not __debug__:
        raise RuntimeError("Checks require python without -O")

    def df(name):
        return pd.read_csv(R / (name + ".csv"))

    def check(item):
        p = Path(item["path"])
        assert p.stat().st_size == item["bytes"] and sha(p) == item["sha256"], str(p)

    def compare(mapping, base=R):
        for k, h in mapping.items():
            assert sha(base / k) == h, k

    history = read(R / "history.json")
    assert history["base"] == BASE
    compare(history["files"])
    data = read(R / "data.json")
    check(data["file"])
    assert data["held_gt_nan_invariance"] and data["right_log_exp_max"] < 1e-5
    compare({k + ".json": data[k] for k in ("plan", "folds")})
    plan = read(R / "plan.json")
    folds = plan["folds"]
    for x in read(R / "folds.json"):
        if x["phase"] == "full":
            continue
        assert set(x["training"]).isdisjoint(x["test"])
        assert sorted(x["training"] + x["test"]) == list(range(14))
        assert (
            x["test"]
            == np.flatnonzero(np.array(folds[x["phase"]]) == x["fold"]).tolist()
        )
    assert folds["mix"] == folds["oof"] == list(range(14))
    assert all(
        a["other_fold_gradients_zero"] for a in read(R / "isolation.json").values()
    )
    review = read(R / "pilot_review.json")
    compare(review["inputs"], ROOT)
    compare({"pilot_core.csv": review["csv"]})
    for item in read(R / "numerical.json")["models"].values():
        assert item["initial_zero"] and min(item["grad_second"].values()) > 0
    weights = []
    counts = {}
    for section in ("smoke", "pilotD", "pilotE", "oof", "mix", "full"):
        records = read(R / ("weights_" + section + ".json"))
        runs = df("training_" + section)
        assert set(runs.method) == set(records)
        assert runs.min_grad.min() > 0 and np.isfinite(runs.max_grad).all()
        counts[section] = dict(models=len(runs), updates=int(runs.steps.sum()))
        for method, r in records.items():
            assert r["data"] == sha(R / "data.json")
            compare(r["scripts"], Path(__file__).parent)
            check(r["record"])
            check(r["curve"])
            assert list(runs[runs.method == method].fold) == r["folds"]
            a = np.load(r["curve"]["path"])
            assert a.shape == (r["steps"], len(r["folds"]), 15) and np.isfinite(a).all()
            if section in ("oof", "mix"):
                assert r["held"] == [[i] for i in range(14)]
            for item in r["checkpoints"]:
                check(item)
                weights.append(
                    dict(stage=section, method=method, folds=len(r["folds"]), **item)
                )
    assert sum(x["models"] for x in counts.values()) == 680
    assert sum(x["updates"] for x in counts.values()) == 702700
    exports = read(R / "exports.json")["models"]
    assert set(exports) == set(plan["config"])
    for item in exports.values():
        check(item)
    models = df("efficiency").set_index("method")
    for a, b in [
        ("A3", "A4"),
        ("F2", "F3"),
        ("D1M", "D1"),
        ("G2M", "C2"),
        ("V1", "C5"),
        ("N2", "N3"),
    ]:
        assert models.at[a, "trainable"] == models.at[b, "trainable"]
        assert plan["config"][a] == dict(plan["config"][b], kind="M")
    with np.load(W / "data.npz") as z:
        raw = z["pose"].reshape(3, 210, 4, 4)
        ids = z["ids"]
    np.testing.assert_array_equal(ids, history["train_ids"])
    sealed = read(R / "prediction_seal.json")
    check(sealed)
    assert sealed["training_data"] == sha(R / "data.json") and sealed["prior"] == sha(
        ER / "weights.json"
    )
    meta = []
    with np.load(sealed["path"]) as z:
        for name in ("outer", "mix", "full"):
            block = read(R / (name + "_seal.json"))
            check(block)
            meta += block["rows"]
            with np.load(block["path"]) as sub:
                for k in sub:
                    np.testing.assert_array_equal(z[k], sub[k])
        assert meta == sealed["rows"] and len(meta) == 136 and len(z.files) == 408
        for row in meta:
            k = row["key"]
            p, g, f = (z[k + "__" + key] for key in ("pose", "gate", "fold"))
            assert digest(p) == row["pose_sha"] and digest(g) == row["gate_sha"]
            assert (
                p.shape == (210, 4, 4) and g.shape == (210, 2) and np.isfinite(p).all()
            )
            assert g.min() >= 0 and g.max() <= 1
            labels = folds["oof" if row["phase"] == "stability" else row["phase"]]
            np.testing.assert_array_equal(f, np.repeat(labels, 15))
            np.testing.assert_allclose(np.linalg.det(p[:, :3, :3]), 1, atol=1e-5)
            b = raw[DOMAINS.index(row["domain"])]
            if row["method"] != "S5":
                np.testing.assert_array_equal(p[::15], b[::15])
            if row["method"] in ("D1", "D1M"):
                np.testing.assert_array_equal(p[:, :3, 3], b[:, :3, 3])
            if row["method"] == "D2":
                np.testing.assert_array_equal(p[:, :3, :3], b[:, :3, :3])
    audit = read(R / "pose_audit.json")
    paired = read(R / "paired_audit.json")
    assert audit["prediction_bank_sha256"] == paired["predictions"] == sealed["sha256"]
    assert audit["data_sha256"] == data["file"]["sha256"]
    compare({k: v["sha256"] for k, v in audit["files"].items()})
    compare(paired["outputs"])
    compare(paired["source"])
    assert sha(Path(__file__).with_name("pairs.py")) == paired["script_sha256"]
    frames = df("pose_frames")
    stats = df("pose_summary")
    keys = ["phase", "domain", "method", "step", "protocol"]
    for summary, index, n in [
        (stats, keys, 210),
        (df("pose_trajectory"), keys + ["trajectory"], 15),
    ]:
        groups = frames.groupby(index)
        assert groups.size().eq(n).all() and groups.frame.nunique().eq(n).all()
        for field in ["t_mm", "r_deg"]:
            rms = (
                frames[field].pow(2).groupby([frames[x] for x in index]).mean().pow(0.5)
            )
            ref = summary.set_index(index)[field].sort_index()
            pd.testing.assert_series_equal(
                rms.sort_index(), ref, check_exact=False, atol=1e-7, rtol=1e-8
            )
    for name, stage in [("pilot_core", "pilot"), ("stability", "oof")]:
        sub = df(name)
        if stage == "pilot":
            sub = (
                sub[(sub.fold == "all") & (sub.part == "held")]
                .rename(columns={"t_mm": "held_mm", "r_deg": "held_deg"})
                .assign(step=1000)
            )
        for r in sub.itertuples():
            s = stats[
                (stats.method == r.method)
                & (stats.step == r.step)
                & (stats.protocol == "fold_train")
                & (stats.phase == (stage if r.step == 1000 else "stability"))
            ]
            assert len(s) == 1
            np.testing.assert_allclose(
                s[["t_mm", "r_deg"]].values[0], [r.held_mm, r.held_deg], rtol=1e-7
            )
    figs = sorted(FIG.glob("*.png"))
    assert len(figs) == 29 and len(list(FIG.glob("*.pdf"))) == 29
    for p in figs:
        assert p.read_bytes().startswith(b"\x89PNG") and p.with_suffix(
            ".pdf"
        ).read_bytes().startswith(b"%PDF")
    assert (R / "tables.tex").read_text().count("\\label{") == 9
    print(
        "Verified",
        len(history["files"]),
        "historical files,",
        len(weights),
        "checkpoint files,",
        len(exports),
        "exports,",
        len(meta),
        "states,",
        len(frames),
        "frames,",
        len(stats),
        "summaries,",
        len(df("paired_summary")),
        "contrasts",
    )
    print(counts)
    return weights, counts


if __name__ == "__main__":
    import sys

    weights, counts = main()
    if "--publish" in sys.argv:
        table("model_sha256.csv", weights)
        files = {
            str(p.relative_to(ROOT)): sha(p)
            for folder in [R, FIG, Path(__file__).parent]
            for p in sorted(folder.iterdir())
            if p.is_file() and p.name != "verification.json"
        }
        write(R / "verification.json", dict(counts=counts, files=files))
    elif (R / "verification.json").exists():
        for name, h in read(R / "verification.json")["files"].items():
            assert sha(ROOT / name) == h, name
