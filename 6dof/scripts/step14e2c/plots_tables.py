"""Complete ablation plate and self-contained LaTeX tables."""

from .plots_style import (
    Plate,
    R,
    INK,
    GRID,
    PALE,
    LT,
    TEAL,
    LB,
    DARK,
    data,
    frame,
    np,
    pd,
    LAGS,
    jsonfile,
    HISTORY,
)
from .plots_pose import method_style

METHODS = {
    "A0": "Original VGGT",
    "A1": "Historical DeepLie",
    "S5": "Visual solver",
    "A2": "Geometry",
    "A3": "16D MLP",
    "A4": "DeepLie, normalized spans",
    "U1": "Uniform identity",
    "B1": "Continuous identity",
    "B2": "Correction magnitude",
    "B3": "Scale",
    "B4": "Identity + scale",
    "B5": "Identity + scale + shape",
    "C1": "Shared gate",
    "C2": "Dual gates",
    "C3": "Dual + identity",
    "C4": "Dual + identity + scale",
    "C5": "Dual + visual",
    "G2M": "MLP, dual gates",
    "V1": "MLP, dual + visual",
    "D1": "Rotation only",
    "D1M": "MLP, rotation only",
    "D2": "Translation only",
    "D3": "Two heads",
    "D4": "Two heads + dual gates",
    "E1": "Single span",
    "E2": "Short spans",
    "E3": "Six equal spans",
    "E5": "Hierarchical spans",
    "X1": "Unbounded correction",
    "X2": "Adaptive limits",
    "X3": "Dimensionless motion",
    "X4": "Fine-tuned D1",
    "F1": "Full design, geometry",
    "F2": "Full design, MLP",
    "F3": "Full design, DeepLie",
    "N2": "Random encoder, MLP",
    "N3": "Random encoder, DeepLie",
    "M1": "High + low global",
    "M2": "Global + local",
    "M3": "Three input sources",
}


def entries():
    """Keep FULL/Pilot/outer predictions distinct and reuse the declared exact aliases."""
    plan = jsonfile(R / "plan.json")
    assert set(METHODS) == set(HISTORY) | set(plan["config"])
    assert plan["aliases"] == dict(E4="A4", M0="F3", F4="F2")
    outer = data()
    other = data(phase="mix")
    cols = ["t_mm", "r_deg", "ratio", "median_px"]
    np.testing.assert_allclose(
        outer.loc["F3", cols].astype(float),
        other.loc["M0", cols].astype(float),
        rtol=1e-7,
    )
    all_oof = pd.concat((outer, other.loc[["M1", "M2", "M3"]]))
    pilot = data(phase="pilot")
    full = data(phase="full", protocol="P2_shared")
    assert set(METHODS) - set(all_oof.index) == {"X4"}
    assert set(METHODS) - set(pilot.index) == {"M1", "M2", "M3"}
    assert set(METHODS) == set(full.index)
    rows = []
    for code, name in METHODS.items():
        cells = [code, name]
        for source, k, digits in [
            (pilot, "t_mm", 2),
            (pilot, "r_deg", 3),
            (all_oof, "t_mm", 2),
            (all_oof, "r_deg", 3),
            (all_oof, "median_px", 3),
            (all_oof, "ratio", 3),
            (full, "t_mm", 2),
            (full, "r_deg", 3),
        ]:
            cells.append(
                f"{source.loc[code,k]:.{digits}f}" if code in source.index else "–"
            )
        rows.append(cells)
    return rows


def ablation_table():
    rows = entries()
    h = 12
    top = 76
    p = Plate(
        top + h * len(rows) + 75,
        "Pose refinement across all distinct configurations",
        "High-resolution input   /   T and R are translation and rotation RMSE in mm and degrees   /   1,000 steps",
        "fixed endpoints",
    )
    xs = [12, 40, 176, 217, 256, 298, 337, 378, 421, 464, 502]
    for i, j, txt in [
        (2, 4, "Pilot   /   3 folds"),
        (4, 8, "Held out   /   14 folds"),
        (8, 10, "Full fit"),
    ]:
        mid = (xs[i] + xs[j]) / 2
        p.text(mid, 49, txt, 7.8, TEAL if i == 4 else INK, "center", True)
        p.line(xs[i] + 2, 56, xs[j] - 2, 56, TEAL if i == 4 else GRID)
    heads = ["Arm", "Design", "T", "R", "T", "R", "Pixels", "Radius", "T", "R"]

    def line(y, vals, head=False):
        for j, v in enumerate(vals):
            col = INK
            strong = head
            if j == 0 and not head:
                col = method_style(vals[0])[0]
                strong = True
            elif j in [4, 5, 6, 7]:
                col = DARK
            anchor = "left" if j < 2 else "right"
            p.text(
                xs[j] + 2 if j < 2 else xs[j + 1] - 4,
                y,
                v,
                7.2 if j == 1 else 7.15,
                col,
                anchor,
                strong,
            )

    line(66, heads, True)
    p.line(12, top - 1, 502, top - 1, INK, 0.7)
    for i, row in enumerate(rows):
        m = row[0]
        y = top + i * h
        if m in ["F2", "F3"]:
            p.panel(12, y, 490, h, LT if m == "F3" else LB)
        elif i % 2 == 0:
            p.panel(12, y, 490, h, PALE)
        if m in ["A2", "U1", "C1", "D1", "E1", "X1", "F1", "N2", "M1"]:
            p.line(12, y, 502, y)
        line(y + h / 2, row)
    for j in [2, 4, 8]:
        p.line(xs[j], top, xs[j], top + len(rows) * h)
    p.line(12, top + len(rows) * h, 502, top + len(rows) * h, INK, 0.7)
    p.note(
        "Pilot and held-out columns use training-fold alignment. Full fits use the shared E5a map. A0, A1 and S5 are reference rows.",
        56,
    )
    p.note(
        "Pixel errors are medians on held matches. Radius is the median corrected-to-input trajectory radius ratio.",
        43,
    )
    p.note(
        "A dash marks an untested split. E4 reuses A4, F4 reuses F2, and high-only M0 reuses F3. All rows use high input.",
        30,
    )
    p.save("29_ablation_table")


def latex():
    out = [
        r"% Step14E-2C. Include via \input in a two-column article. Standard LaTeX only.",
        r"% Every table is standalone. OOF = leave one full 15-frame trajectory out.",
    ]

    def add(label, caption, head, body, nleft=1):
        def row(vals):
            assert len(vals) == len(head) and not any(
                "&" in x or "%" in x for x in vals
            )
            return " & ".join(x.replace("–", "--") for x in vals) + r" \\"

        out.extend(
            [
                r"\begin{table*}[t]",
                r"\centering\footnotesize",
                r"\setlength{\tabcolsep}{3.6pt}",
                r"\caption{" + caption + "}",
                r"\label{tab:e2c-" + label + "}",
                r"\begin{tabular}{" + "l" * nleft + "r" * (len(head) - nleft) + "}",
                r"\hline",
                row(head),
                r"\hline",
            ]
        )
        out.extend(row(r) for r in body)
        out.extend([r"\hline", r"\end{tabular}", r"\end{table*}", ""])

    core = [
        "A0",
        "A1",
        "A2",
        "A3",
        "A4",
        "B1",
        "C2",
        "D1M",
        "D1",
        "F1",
        "F2",
        "F3",
        "N2",
        "N3",
        "S5",
    ]
    q = data()
    x = q.loc[core]
    add(
        "pose",
        r"Camera errors in Replica office 2, seed 401. Each fold holds out one of 14 paths and aligns the input on the other 13. "
        r"All paths share VGGT image context. D1 pretraining used this scene. N2 and N3 use frozen random encoders. "
        r"A1 and S5 are historical references. Medians and 95th percentiles describe frame errors. "
        r"Translations are in mm and rotations in degrees. Reprojection uses held image pairs on a $160\times120$ grid.",
        [
            "Arm",
            "Design",
            "T RMSE",
            "T med.",
            "T P95",
            "R RMSE",
            "R med.",
            "R P95",
            "Reproj. (px)",
        ],
        [
            [
                m,
                METHODS[m],
                f"{v.t_mm:.2f}",
                f"{v.t_mm_median:.2f}",
                f"{v.t_mm_p95:.2f}",
                f"{v.r_deg:.3f}",
                f"{v.r_deg_median:.3f}",
                f"{v.r_deg_p95:.3f}",
                f"{v.median_px:.3f}",
            ]
            for m, v in x.iterrows()
        ],
        2,
    )
    outer = frame("paired_summary")
    outer = outer[
        (outer.phase == "oof")
        & (outer.domain == "high")
        & (outer.step == 1000)
        & (outer.protocol == "fold_train")
    ].set_index(["candidate", "reference"])
    rows = []
    for m, n in [
        ("A4", "A1"),
        ("A4", "A0"),
        ("A4", "A3"),
        ("B1", "A4"),
        ("C2", "A4"),
        ("C2", "G2M"),
        ("C5", "V1"),
        ("D1", "D1M"),
        ("A4", "E1"),
        ("F3", "F1"),
        ("F3", "F2"),
        ("F3", "A0"),
        ("F3", "S5"),
        ("N3", "N2"),
    ]:
        z = outer.loc[(m, n)]
        rows.append(
            [
                m + " $-$ " + n,
                f"{z.delta_t_mm:+.2f}",
                f"[{z.t_ci_low:+.2f}, {z.t_ci_high:+.2f}]",
                str(int(z.t_wins)),
                f"{z.delta_r_deg:+.3f}",
                f"[{z.r_ci_low:+.3f}, {z.r_ci_high:+.3f}]",
                str(int(z.r_wins)),
            ]
        )
    add(
        "pairs",
        r"Paired changes in pooled RMSE under 14-fold evaluation, candidate minus reference. "
        r"Lower values favour the candidate. Wins count improved paths out of 14. A1 and S5 are historical references. "
        r"Descriptive 95\% intervals use 10,000 paired bootstrap draws of entire trajectories within office 2.",
        [
            "Comparison",
            r"$\Delta$T (mm)",
            "T interval",
            "T wins",
            r"$\Delta$R ($^\circ$)",
            "R interval",
            "R wins",
        ],
        rows,
    )
    for code, key, title, digits, mult, unit in [
        ("rt", "t", "Translation", 2, 1000, "mm"),
        ("rr", "r", "Rotation", 3, 1, "degrees"),
    ]:
        arms = [
            "A0",
            "A3",
            "A4",
            "D1",
            "D1M",
            "E1",
            "E2",
            "E3",
            "E5",
            "F2",
            "F3",
            "N2",
            "N3",
        ]
        add(
            code,
            title
            + " relative pose RMSE in "
            + unit
            + r" for six temporal offsets in the 14-fold evaluation. "
            r"Pairs stay within a single trajectory. The training-fold baseline alignment is shared across arms. A4 also denotes E4.",
            ["Arm", "Design"] + [f"$k={k}$" for k in LAGS],
            [
                [m, METHODS[m]]
                + [f'{mult*q.loc[m,f"rpe{k}_{key}"]:.{digits}f}' for k in LAGS]
                for m in arms
            ],
            2,
        )
    subsets = data("subsets").set_index(["method", "subset"])
    rows = []
    for m in core:
        z = subsets.loc[m]
        tail = z.loc["last8"]
        rest = z.loc["other202"]
        rows.append(
            [
                m,
                METHODS[m],
                f"{tail.t_mm:.2f}",
                f"{tail.r_deg:.3f}",
                str(int(tail.incoming_reverse_steps)),
                f"{rest.t_mm:.2f}",
                f"{rest.r_deg:.3f}",
                str(int(rest.both_better)),
            ]
        )
    add(
        "tail",
        r"Predefined held-out subsets. Tail denotes frames 232--239 of trajectory 015. T is translation RMSE in mm and R is rotation RMSE in degrees. "
        r"Reversals denote incoming steps more than 90 degrees from the reference direction. Wins denote lower errors on both axes among the other 202 frames.",
        [
            "Arm",
            "Design",
            "Tail T",
            "Tail R",
            "Reversals",
            "Other T",
            "Other R",
            "Wins",
        ],
        rows,
        2,
    )
    controls = entries()
    headers = [
        "Arm",
        "Design",
        "3-T",
        "3-R",
        "14-T",
        "14-R",
        "Reproj.",
        "Radius",
        "Full T",
        "Full R",
    ]
    limits = [0, 17, len(controls)]
    for i, (a, b) in enumerate(zip(limits, limits[1:])):
        add(
            "grid-" + str(1 + i),
            r"Ablation results, part "
            + str(1 + i)
            + r". Columns 3 and 14 are grouped and leave-one-path-out evaluations. "
            r"Full reports in-sample fits under the historical shared E5a alignment. T and R denote RMSE in mm and degrees. "
            r"Reprojection (px) and path-radius ratio are 14-fold medians. A dash marks an untested split. E4, F4 and M0 reuse A4, F2 and F3.",
            headers,
            controls[a:b],
            2,
        )
    x = [data(phase="mix", domain=k) for k in ["high", "low", "local"]]
    add(
        "mix",
        r"Training on measured VGGT errors. The same path is held out across all three input sources. "
        r"Each domain has a training-fold baseline alignment. T and R denote translation RMSE in mm and rotation RMSE in degrees.",
        [
            "Arm",
            "Training inputs",
            "High T",
            "High R",
            "Low T",
            "Low R",
            "Local T",
            "Local R",
        ],
        [
            [m, title]
            + [
                v
                for d in x
                for v in [f'{d.loc[m,"t_mm"]:.2f}', f'{d.loc[m,"r_deg"]:.3f}']
            ]
            for m, title in [
                ("A0", "Unchanged input"),
                ("M0", "High global only"),
                ("M1", "High and low global"),
                ("M2", "High global and local"),
                ("M3", "All three sources"),
            ]
        ],
        2,
    )
    cost = frame("efficiency").set_index("method", verify_integrity=True)
    assert "A100" in jsonfile(R / "exports.json")["device"]
    add(
        "cost",
        r"Resource use of full TRAIN fits on the A100. Inference times in ms are medians of 12 synchronized calls after three warm-ups, including transfers. "
        r"Frame time is the 210-camera time divided by 210. Visual feature preparation on CPU is timed separately for 210 cameras. "
        r"All methods reuse the VGGT cache. Training time is in seconds and peak GPU allocation in MiB.",
        [
            "Arm",
            "Total",
            "Trainable",
            "Frozen",
            "Frame",
            "15 views",
            "210 views",
            "Visual",
            "Train",
            "Peak",
        ],
        [
            [
                m,
                str(int(q.params)),
                str(int(q.trainable)),
                str(int(q.frozen)),
                f"{q.amortized_ms:.4f}",
                f"{q.ms15:.3f}",
                f"{q.ms210:.3f}",
                f"{q.extra_visual_ms:.2f}",
                f"{q.train_s:.2f}",
                f"{q.peak_mib:.1f}",
            ]
            for m, q in cost.loc[
                [m for m in core if m in cost.index] + ["C5", "D3", "D4", "X4"]
            ].iterrows()
        ],
    )
    (R / "tables.tex").write_text("\n".join(out).rstrip() + "\n")
