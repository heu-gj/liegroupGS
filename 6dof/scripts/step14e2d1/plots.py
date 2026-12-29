"""Produce all 15 figure pairs and eight LaTeX tables, only from sealed results.

Run python -m step14e2d1.plots from 6dof after the independent evaluation.
Run pdflatex twice on tables_ieee.tex in the result directory to preview the tables.
"""

from .common import R, ROOT, read, sha
from .plot_style import *
from . import plot_training as train, plot_test as test, plot_tables as tables


def verify():
    if not __debug__:
        raise RuntimeError("Enable assertions to check the score files")
    audit = read(R / "pose_audit.json")
    assert sha(R / "pose_alignment.json") == audit["alignment_sha256"]
    for name, entry in audit["files"].items():
        assert sha(R / name) == entry["sha256"], name
    assert sha(W / "train.npz") == read(R / "sources.json")["train"]["sha256"]
    assert sha(R / "routes.json") == read(R / "sources.json")["manifest"]
    assert (
        sha(R / "routes_tracks.csv")
        == read(R / "routes.json")["files"]["routes_tracks.csv"]
    )
    frozen = read(R / "frozen.json")
    assert frozen["main"] == 1000
    for name in ("trend.csv", "sources.json"):
        assert sha(R / name) == frozen["files"][str((R / name).relative_to(ROOT))]
    trend = csv("trend").set_index(["method", "step"]).sort_index()
    replay = (
        csv("generalization")
        .query('method!="R0"')
        .set_index(["method", "step"])
        .sort_index()
    )
    assert len(trend) == 28 and trend.index.equals(replay.index)
    for key in ("train_mm", "train_deg", "dev_mm", "dev_deg"):
        np.testing.assert_allclose(trend[key], replay[key], atol=1e-4, rtol=1e-6)
    d = final()
    rows = scores("pose_frames")
    g = final(name="generalization")
    for method in MODELS:
        block = rows[rows.method.eq(method)].sort_values("frame")
        assert len(block) == 210 and block.trajectory.nunique() == 14
        np.testing.assert_array_equal(block.within, np.tile(np.arange(15), 14))
        np.testing.assert_array_equal(block.anchor, block.within == 0)
        xyz = lambda prefix: block[[prefix + j for j in "xyz"]].to_numpy()
        np.testing.assert_allclose(
            np.linalg.norm(xyz("") - xyz("gt_"), axis=1) * 1e3, block.t_mm, atol=1e-7
        )
        for field, unit in [("t_mm", "mm"), ("r_deg", "deg")]:
            v = np.sqrt(np.mean(block[field] ** 2))
            np.testing.assert_allclose(v, d.loc[method, field])
            np.testing.assert_allclose(v, g.loc[method, "test_" + unit])
            assert (
                int(
                    (
                        block[field]
                        < block["initial_" + field] - (1e-4 if unit == "mm" else 1e-6)
                    ).sum()
                )
                == d.loc[method, field + "_better"]
            )
    for row in scores("paired_summary").itertuples():
        for field in ["t_mm", "r_deg"]:
            np.testing.assert_allclose(
                getattr(row, "delta_" + field),
                d.loc[row.candidate, field] - d.loc[row.reference, field],
                atol=1e-7,
            )
    return True


def main():
    verify()
    with plt.rc_context(STYLE):
        train.architecture()
        train.domains()
        train.motions()
        train.losses()
        train.overfit()
        test.metric("mm")
        test.metric("deg")
        test.sample_effect()
        test.matched()
        test.rpe("mm")
        test.rpe("deg")
        test.cosines()
        test.bins()
        test.tracks()
        tables.plate()
        tables.latex()
    assert {p.stem for p in FIG.glob("*.pdf")} == {p.stem for p in FIG.glob("*.png")}
    assert sorted(p.stem[:2] for p in FIG.glob("*.pdf")) == [
        f"{i:02d}" for i in range(1, 16)
    ]
    print("15 paired PDF/PNG figures and eight LaTeX tables verified.")


if __name__ == "__main__":
    main()
