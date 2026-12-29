"""Rebuild all 29 PNG/PDF pairs and the LaTeX tables from the locked measurements.

Run from 6dof with python -m step14e2c.plots after paired analysis.
"""

import hashlib
from PIL import Image
from . import plots_setup, plots_pose, plots_train, plots_detail, plots_tables
from .plots_style import FIG, R, STYLE, jsonfile, plt, frame, data, np


def verify_inputs():
    audit = jsonfile(R / "pose_audit.json")
    seal = jsonfile(R / "prediction_seal.json")
    assert audit["prediction_bank_sha256"] == seal["sha256"]
    for name, record in audit["files"].items():
        path = R / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"], name
    numerical = jsonfile(R / "numerical.json")["models"]
    for m in ["F2", "F3"]:
        assert numerical[m]["initial_zero"]
        assert numerical[m]["modules"]["head"] == 24070
        assert numerical[m]["modules"]["gates"] == (316 + 1) * 32 + 33 * 2
    assert numerical["F2"]["modules"] == numerical["F3"]["modules"]
    curves = frame("curves_full")
    assert set(curves.method) == set(numerical)
    assert curves.groupby("method").step.nunique().eq(1000).all()
    assert set(curves.step) == set(range(1, 1001))
    # Independently recompute the primary RMSE columns plotted in the paper.
    primary = data()
    f = data("frames")
    assert f.groupby("method").frame.nunique().eq(210).all()
    assert not f.duplicated(["method", "frame"]).any()
    for metric in ("t_mm", "r_deg"):
        rmse = f[metric].pow(2).groupby(f.method).mean().pow(0.5)
        np.testing.assert_allclose(
            primary[metric], rmse.reindex(primary.index), rtol=1e-8
        )
    # The dual gates in the diagram come from the sealed F3 predictions.
    q = f.loc[f.method == "F3"].sort_values("frame")
    with np.load(seal["path"]) as archive:
        np.testing.assert_allclose(
            archive["oof_F3_1000_high__gate"], q[["g_t", "g_r"]].to_numpy(), atol=1.0e-8
        )
    # The F3 vs F2 panel uses the same paired contrast as the trajectory table.
    paired = frame("paired_summary")
    paired = paired[
        (paired.phase == "oof")
        & (paired.step == 1000)
        & (paired.protocol == "fold_train")
        & (paired.domain == "high")
    ]
    for key in ("t_mm", "r_deg"):
        delta = (
            primary.loc[paired.candidate, key].to_numpy()
            - primary.loc[paired.reference, key].to_numpy()
        )
        np.testing.assert_allclose(paired["delta_" + key], delta, atol=1.0e-8)


def verify_outputs():
    pdf = {q.stem for q in FIG.glob("*.pdf")}
    assert pdf == {q.stem for q in FIG.glob("*.png")}
    assert len(pdf) == 29 and {int(q[:2]) for q in pdf} == set(range(1, 30))
    for stem in pdf:
        with Image.open(FIG / (stem + ".png")) as im:
            assert min(im.info["dpi"]) > 299
            im.verify()
        raw = (FIG / (stem + ".pdf")).read_bytes()
        assert (
            raw.startswith(b"%PDF")
            and raw.rstrip().endswith(b"%%EOF")
            and b"/Font" in raw
        )
    txt = (R / "tables.tex").read_text()
    assert txt.count(r"\begin{table*}") == txt.count(r"\end{table*}") == 9
    for page in txt.split(r"\begin{tabular}")[1:]:
        rows = [r for r in page.split(r"\end{tabular}")[0].splitlines() if "&" in r]
        assert len({r.count("&") for r in rows}) == 1 and all(
            r.endswith(r"\\") for r in rows
        )
    print(
        "Verified 29 pairs of 300 dpi PNG and PDF figures and 9 LaTeX tables.",
        flush=True,
    )


def main():
    verify_inputs()
    with plt.rc_context(STYLE):
        plots_setup.pipeline()
        plots_setup.representation()
        plots_setup.gates()
        plots_setup.distributions()
        plots_setup.supervision()
        plots_train.curves()
        plots_train.gradients()
        plots_pose.overall()
        plots_pose.horizons()
        plots_pose.ablations()
        plots_pose.radii()
        plots_pose.decomposition()
        plots_detail.gain_scatter()
        plots_detail.gate_diagnostics()
        plots_detail.tail()
        plots_detail.trajectory()
        plots_detail.path_errors()
        plots_detail.fold_overview()
        plots_detail.paired_tracks()
        plots_detail.geometry()
        plots_detail.mixture()
        plots_train.structure()
        plots_train.efficiency()
        plots_tables.ablation_table()
    plots_tables.latex()
    verify_outputs()


if __name__ == "__main__":
    main()
