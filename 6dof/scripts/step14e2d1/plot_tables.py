"""Core score plate plus standalone IEEE two-column tables using standard LaTeX."""

from .plot_style import *


def cell(x, digits=2):
    return f"{x:.{digits}f}" if np.isfinite(x) else "—"


def plate():
    p = Page(
        433,
        "Direct refinement of VGGT camera poses",
        "The evaluation uses all 210 test poses. Length errors are in mm and angle errors in degrees. R0 is the static reference.",
    )
    d = final()
    g = final(name="generalization")

    def block(y, caption, headers, rows, formats, start=151):
        p.text(12, y, caption, 8.25, bold=True)
        p.line(12, y + 9, 502, y + 9)
        xs = np.linspace(start, 497, len(headers))
        p.text(16, y + 20, "Model", 7.2, SLATE, bold=True)
        for x, k in zip(xs, headers):
            p.text(x, y + 20, k, 7.05, SLATE, "right", True)
        for i, m in enumerate(MODELS):
            yy = y + 35 + 14 * i
            if not i % 2:
                p.fill(12, yy - 6.8, 490, 13.6)
            p.text(16, yy, m, 7.35, COLORS[m], bold=True)
            p.text(37, yy, LABEL[m], 7.05, bold=(m == "R0"))
            for x, q, num in zip(xs, rows(m), formats):
                txt = cell(q, num) if not isinstance(q, str) else q
                p.text(x, yy, txt, 7.25, DARK, "right")

    block(
        50,
        "A    Training, development and test RMSE",
        ["Train T", "Train R", "Dev T", "Dev R", "Test T", "Test R", "Gap T", "Gap R"],
        lambda m: [
            g.loc[m, key + "_" + v] if m != "R0" or key in ("dev", "test") else "—"
            for key in ["train", "dev", "test", "gap"]
            for v in ("mm", "deg")
        ],
        [2, 3] * 4,
        start=144,
    )
    block(
        163,
        "B    Test error distribution and motion",
        ["T med.", "T P90", "T P95", "R med.", "R P90", "R P95", "Shape", "Radius"],
        lambda m: d.loc[
            m,
            [
                "t_mm_median",
                "t_mm_p90",
                "t_mm_p95",
                "r_deg_median",
                "r_deg_p90",
                "r_deg_p95",
                "shape",
                "ratio",
            ],
        ],
        [2, 2, 2, 3, 3, 3, 3, 4],
        start=144,
    )
    block(
        276,
        "C    Test corrections on the 196 movable cameras",
        [
            "T better",
            "R better",
            "Both",
            "T cos.",
            "R cos.",
            "T opp.",
            "R opp.",
            "Oracle T",
        ],
        lambda m: d.loc[
            m,
            [
                "t_mm_better",
                "r_deg_better",
                "both_better",
                "t_cos",
                "r_cos",
                "t_opposite",
                "r_opposite",
                "oracle_mm",
            ],
        ],
        [0, 0, 0, 3, 3, 0, 0, 2],
        start=144,
    )
    p.note(
        "Gap equals test minus training error. Shape uses radius-normalized paths. Radius is the median multiplicative change.",
        42,
    )
    p.note(
        "Opp. counts negative cosines. Oracle T uses per-frame attenuation with GT after sealing, including fixed cameras."
    )
    p.save("15_core_results")


def latex():
    d = final()
    g = final(name="generalization")
    q = scores("paired_summary").set_index(["candidate", "reference"])
    lines = [
        "% Step14E-2D-1. Include in a two-column document. All eight tables are standalone."
    ]

    def table(label, caption, headers, rows, pad=3.6, left=1):
        assert all(len(r) == len(headers) for r in rows)
        layout = "l" * left + "r" * (len(headers) - left)
        tab = [
            r"\begin{table*}[t]",
            r"\centering\footnotesize",
            rf"\setlength{{\tabcolsep}}{{{pad:.1f}pt}}",
            r"\caption{" + caption + "}",
            r"\label{tab:d1-" + label + "}",
            r"\begin{tabular}{" + layout + "}",
            r"\hline",
            " & ".join(headers) + r" \\",
            r"\hline",
        ]
        for row in rows:
            tab.append(" & ".join(str(x).replace("—", "--") for x in row) + r" \\")
        lines.extend(tab + [r"\hline", r"\end{tabular}", r"\end{table*}", ""])

    names = {
        "R0": "VGGT",
        "R1": "MLP (A)",
        "R2": "DeepLie (A)",
        "R3": "MLP (A+B)",
        "R4": "DeepLie (A+B)",
    }

    def method(m):
        return m + " " + names[m]

    def cells(row, keys, digits):
        return [cell(row[k], n) for k, n in zip(keys, digits, strict=True)]

    rows = []
    keys = [
        "t_mm",
        "t_mm_median",
        "t_mm_p90",
        "t_mm_p95",
        "r_deg",
        "r_deg_median",
        "r_deg_p90",
        "r_deg_p95",
    ]
    for m in MODELS:
        rows.append([method(m), *cells(d.loc[m], keys, [2] * 4 + [3] * 4)])
    table(
        "pose",
        r"Absolute pose errors on Dataset C in Replica office 2. All 210 cameras share one similarity alignment estimated from the original VGGT centres. A and A+B contain 14 and 28 training paths. All learned models use 1,000 updates. T is translation in mm and R is rotation in degrees.",
        [
            "Model",
            "T RMSE",
            "T med.",
            "T P90",
            "T P95",
            "R RMSE",
            "R med.",
            "R P90",
            "R P95",
        ],
        rows,
    )

    rows = []
    for m in MODELS:
        out = [method(m)]
        for part in ("train", "dev", "test", "gap"):
            out.extend(
                [
                    (
                        cell(g.loc[m, part + "_" + v], n)
                        if m != "R0" or part in ("dev", "test")
                        else "--"
                    )
                    for v, n in (("mm", 2), ("deg", 3))
                ]
            )
        rows.append(out)
    table(
        "transfer",
        r"Generalization across disjoint camera paths within one scene. The development split contains four paths. The test split contains 14 paths. Gaps equal test minus training RMSE in mm (T) and degrees (R). The D1 prior used labels from A in pretraining. R0 has no training phase.",
        [
            "Model",
            "Train T",
            "Train R",
            "Dev T",
            "Dev R",
            "Test T",
            "Test R",
            "Gap T",
            "Gap R",
        ],
        rows,
    )

    rows = []
    for a, b in [
        ("R2", "R1"),
        ("R4", "R3"),
        ("R4", "R2"),
        ("R3", "R1"),
        ("R1", "R0"),
        ("R2", "R0"),
        ("R3", "R0"),
        ("R4", "R0"),
    ]:
        z = q.loc[(a, b)]
        out = [f"{a} $-$ {b}"]
        for ax, v, n in [("t", "mm", 2), ("r", "deg", 3)]:
            ci = [cell(z[ax + "_ci_" + s], n) for s in ["low", "high"]]
            out.extend(
                [
                    cell(z["delta_" + ax + "_" + v], n),
                    "[" + ", ".join(ci) + "]",
                    str(int(z[ax + "_wins"])) + "/14",
                ]
            )
        rows.append(out)
    table(
        "effects",
        r"Paired test differences in translation (mm) and rotation (degrees). Negative values favour the first model. The 95\% intervals use 10,000 paired trajectory resamples conditional on the fitted models and fixed baseline alignment. Wins count paths with lower error.",
        [
            "Contrast",
            r"$\Delta$ T",
            r"T 95\% interval",
            "T wins",
            r"$\Delta$ R",
            r"R 95\% interval",
            "R wins",
        ],
        rows,
        pad=4.2,
    )

    rows = []
    for m in MODELS:
        z = d.loc[m]
        rows.append(
            [
                method(m),
                *cells(
                    z,
                    [
                        "local_mm",
                        "local_deg",
                        "direction_deg",
                        "shape",
                        "ratio",
                        "oracle_mm",
                    ],
                    [2, 3, 2, 4, 4, 2],
                ),
            ]
        )
    table(
        "shape",
        r"Trajectory diagnostics on Dataset C. Local RMSE is relative to each first camera, without fitting per-path scales. Turn is the mean angular error of consecutive motion directions. Shape is centre RMSE after normalization by each path radius. Ratio is the median radius multiplier. Oracle T is an offline GT bound on global RMSE using only attenuation of each predicted centre displacement.",
        [
            "Model",
            "Local T (mm)",
            r"Local R ($^\circ$)",
            r"Turn ($^\circ$)",
            "Shape",
            "Ratio",
            "Oracle T (mm)",
        ],
        rows,
    )

    rows = []
    for m in MODELS:
        for ax, unit in [("t", "Centre"), ("r", "Rotation")]:
            z = d.loc[m]
            rows.append(
                [
                    method(m),
                    unit,
                    *cells(
                        z,
                        [
                            ax + "_" + k
                            for k in [
                                "valid",
                                "cos",
                                "forward",
                                "opposite",
                                "overshoot",
                                "improved",
                                "worse",
                                "tie",
                            ]
                        ],
                        [0, 3, 0, 0, 0, 0, 0, 0],
                    ),
                ]
            )
    table(
        "directions",
        r"Direction and effectiveness of test corrections on 196 non-anchor cameras. Rotation uses the local SO(3) logarithm. Mean cosines exclude undefined directions. Plus and minus columns count positive and negative cosines. Excess counts positive directions that still increased error. Better, worse and tie include all movable frames.",
        [
            "Model",
            "Axis",
            "Valid",
            "Cosine",
            "Plus",
            "Minus",
            "Excess",
            "Better",
            "Worse",
            "Tie",
        ],
        rows,
        left=2,
    )

    for label, unit, title in [
        ("position", "mm", "translation in mm"),
        ("rotation", "deg", "rotation in degrees"),
    ]:
        rows = []
        for m in MODELS:
            rows.append(
                [
                    method(m),
                    *[
                        cell(d.loc[m, f"rpe{k}_{unit}"], 2 if unit == "mm" else 3)
                        for k in LAGS
                    ],
                ]
            )
        rows.append(["Pairs", *[str(int(d.loc["R0", f"rpe{k}_pairs"])) for k in LAGS]])
        table(
            "rpe-" + label,
            "Relative pose RMSE for "
            + title
            + " on Dataset C. Offsets count frames. Every motion pair stays within a single path.",
            ["Model", *[f"$k={k}$" for k in LAGS]],
            rows,
            pad=6,
        )

    tr = scores("pose_trajectory").set_index(["trajectory", "method"])
    rows = []
    for name in sorted(tr.index.unique("trajectory")):
        rows.append(
            [
                name,
                *[
                    cell(tr.loc[(name, m), k], n)
                    for k, n in [("t_mm", 2), ("r_deg", 3)]
                    for m in MODELS
                ],
            ]
        )
    table(
        "paths",
        "Per-path RMSE on the independent test set. T denotes translation in mm and R denotes rotation in degrees. Every path contributes 15 poses.",
        ["Path", *[m + " " + v for v in ["T", "R"] for m in MODELS]],
        rows,
        pad=3.6,
    )
    assert lines.count(r"\begin{table*}[t]") == 8
    (R / "tables.tex").write_text("\n".join(lines))
    (R / "tables_ieee.tex").write_text(
        "\\documentclass[conference]{IEEEtran}\n\\begin{document}\n\\input{tables.tex}\n\\clearpage\n\\end{document}\n"
    )
