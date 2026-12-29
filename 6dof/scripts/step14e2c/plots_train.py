"""Full training traces, per-loss gradient magnitudes, stability and cost."""

from matplotlib.colors import Normalize, LinearSegmentedColormap
from matplotlib.ticker import NullFormatter
from .plots_style import (
    Plate,
    WIDTH,
    INK,
    PALE,
    TEAL,
    BLUE,
    AMBER,
    PLUM,
    RED,
    DARK,
    frame,
    data,
    style,
    COLORS,
    MARKS,
    grid,
    reference,
    extent,
    row_axes,
    np,
    plt,
    LAGS,
    R,
    jsonfile,
)

GROUPS = [
    ("Baseline heads", ["A4", "A3", "A2"]),
    ("Identity and geometry", ["U1", "B1", "B2", "B3", "B4", "B5"]),
    ("Gates", ["C1", "C2", "C3", "C4", "C5"]),
    ("Degrees of freedom", ["D1", "D2", "D3", "D4"]),
    ("Motion supervision", ["E1", "E2", "E3", "E5"]),
    ("Correction limits and units", ["X1", "X2", "X3", "X4"]),
    ("Matched heads", ["F3", "F2", "F1", "D1M", "G2M", "V1"]),
    ("Encoder and training domains", ["N2", "N3", "M1", "M2", "M3"]),
]


def curves():
    c = frame("curves_full")
    registry = jsonfile(R / "plan.json")["config"]
    assert (
        set(c.method) == set(registry) == set(m for _, group in GROUPS for m in group)
    )
    assert not c.duplicated(["method", "step"]).any()
    assert np.isfinite(c.total).all() and c.total.min() > 0
    p = Plate(
        586,
        "Optimization and held-out stability",
        "Top eight panels show full TRAIN objective values. Bottom panels show held-out poses at fixed checkpoints.",
        "1,000-step primary endpoint",
    )
    for j, (title, methods) in enumerate(GROUPS):
        x, y = 47 + 248 * (j % 2), 71 + 96 * (j // 2)
        ax = p.ax(x, y, 199, 49)
        p.text(x - 3, y - 25, title, 7.8, strong=True)
        for k, m in enumerate(methods):
            q = c[c.method == m].sort_values("step")
            assert q.step.max() == 1000
            col = COLORS[k]
            mark = MARKS[k]
            ax.plot(
                q.step,
                q.total,
                lw=0.88,
                color=col,
                alpha=0.93,
                marker=mark,
                ms=2.5,
                markevery=(k * len(q) // (2 * len(methods)), max(1, len(q) // 2)),
            )
            xx = x - 1 + k * 34
            p.bg.plot(xx, y - 11, marker=mark, c=col, ms=3.2)
            p.text(xx + 5, y - 11, m, 6.9, col)
        ax.set_yscale("log")
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xticks([1, 500, 1000])
        ax.set_xlim(-10, 1010)
        ax.grid(axis="y", which="major")
        ax.set_ylabel("Loss")
        ax.tick_params(axis="y", which="minor", length=0)
    p.line(12, 429, WIDTH - 12, 429)
    p.text(
        12,
        442,
        "14-fold stability at 100, 300, 600, 1,000 and 3,000 steps",
        8,
        strong=True,
    )
    p.text(343, 442, "F2    MLP", 7.6, BLUE, strong=True)
    p.text(421, 442, "F3    DeepLie", 7.6, TEAL, strong=True)
    st = frame("pose_summary")
    st = st[
        (st.protocol == "fold_train")
        & (st.domain == "high")
        & (((st.phase == "oof") & (st.step == 1000)) | (st.phase == "stability"))
    ]
    steps = [100, 300, 600, 1000, 3000]
    for i, (var, lab) in enumerate(
        [("t_mm", "Translation (mm)"), ("r_deg", "Rotation (°)")]
    ):
        ax = p.ax(47 + i * 248, 454, 199, 67)
        for m in ("F2", "F3"):
            q = st[st.method == m].set_index("step", verify_integrity=True).loc[steps]
            col, marker, ls = style(m)
            ax.plot(steps, q[var], c=col, ms=3, ls=ls, marker=marker, lw=1.15, zorder=4)
        grid(ax, "y", 3)
        reference(ax, 1000)
        ax.set_xticks([100, 600, 1000, 2000, 3000])
        ax.set(xlabel="Training step", ylabel=lab)
    p.note(
        "Top panels use logarithmic loss axes. Loss terms and scales vary by objective. Bottom panels use training-fold alignment."
    )
    p.save("06_optimization")


def gradients():
    g = frame("gradients")
    g = g[(g.phase == "full") & (g.step == 1000)]
    assert not g.duplicated(["term", "method"]).any()
    p = Plate(
        293,
        "Gradient magnitudes and agreement across motion spans",
        "Full TRAIN fits at step 1,000   /   each row shows the gradient of one weighted objective term",
        "full fits",
    )
    terms = ["pose", "motion", "identity", "corr", "scale", "shape"]
    kterms = [f"k{k}" for k in LAGS]
    q = g[g.method == "F3"].set_index("term", verify_integrity=True).loc[terms]
    names = ["Pose", "Motion", "Identity", "Correction", "Scale", "Shape"]
    xx = np.arange(6)
    for i, (key, title) in enumerate(
        [("norm", "F3 gradient norm"), ("cosine", "F3 cosine with total gradient")]
    ):
        ax = p.ax(73 + i * 226, 63, 182, 66)
        ax.set_title(title)
        ax.set_yticks(xx, names if not i else [""] * 6)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(5.5, -0.5)
        c = [TEAL, BLUE, AMBER, PLUM, RED, DARK]
        ax.scatter(q[key], xx, c=c, s=18, zorder=4)
        if key == "norm":
            if np.all(q[key] > 0):
                ax.set_xscale("log")
                ax.grid(axis="x")
            else:
                grid(ax, "x")
        else:
            ax.set_xticks([-1, -0.5, 0, 0.5, 1])
            ax.set_xlim(-1.07, 1.07)
            ax.grid(axis="x")
            reference(ax)
        for k, v in enumerate(q[key]):
            if np.isfinite(v):
                hi, lo = ax.get_xlim()[::-1]
                left = v > (
                    np.sqrt(hi * lo) if ax.get_xscale() == "log" else 0.5 * (lo + hi)
                )
                ax.annotate(
                    f"{v:.3g}",
                    (v, k),
                    xytext=((-6 if left else 6), 0),
                    textcoords="offset points",
                    ha="right" if left else "left",
                    va="center",
                    fontsize=6.7,
                    bbox=dict(fc="white", ec="none", pad=0.7),
                )
    arms = ["E1", "E2", "E3", "A4", "E5"]
    for i, (metric, title) in enumerate(
        [("norm", "Gradient norm by span"), ("cosine", "Cosine with total gradient")]
    ):
        ax = p.ax(73 + i * 226, 170, 182, 70)
        x = g.pivot(index="method", columns="term", values=metric).reindex(
            index=arms, columns=kterms
        )
        values = x.to_numpy()
        cmap = LinearSegmentedColormap.from_list(
            "measure", [RED, "white", TEAL] if i else [PALE, BLUE]
        )
        display = values if i else np.log10(np.maximum(values, 1e-16))
        norm = (
            Normalize(-1, 1)
            if i
            else Normalize(
                np.nanmin(display[values > 0]), np.nanmax(display[values > 0])
            )
        )
        ax.imshow(display, norm=norm, aspect="auto", cmap=cmap, interpolation="nearest")
        ax.set_title(title)
        for a, m in enumerate(arms):
            for b, k in enumerate(LAGS):
                v = values[a, b]
                valid = np.isfinite(v) and (
                    (m != "E1" or k == 1) and (m != "E2" or k <= 3)
                )
                if not valid:
                    ax.add_patch(
                        plt.Rectangle((b - 0.5, a - 0.5), 1, 1, fc="white", ec="none")
                    )
                txt = "−" if not valid else (f"{v:+.2f}" if i else f"{v:.2g}")
                shade = cmap(norm(display[a, b]))[:3]
                dark = valid and np.dot(shade, [0.299, 0.587, 0.114]) < 0.55
                ax.text(
                    b,
                    a,
                    txt,
                    fontsize=6.55,
                    color="white" if dark else INK,
                    ha="center",
                    va="center",
                )
        ax.set_xticks(np.arange(6), LAGS)
        ax.set_yticks(np.arange(5), arms if not i else [""] * 5)
        ax.tick_params(length=0)
        ax.set_ylabel("Training arm" if i == 0 else "")
    p.note(
        "Columns show the offset in frames. Norm shading is logarithmic. A dash indicates an inactive span or undefined cosine."
    )
    p.save("07_gradient_contributions")


def structure():
    d = frame("structure")
    if "phase" in d:
        d = d[d.phase == "full"]
    d = d.set_index("method", verify_integrity=True)
    methods = [
        m
        for m in ["A3", "A4", "F2", "F3", "N2", "N3", "X4"]
        if m in d.index and np.isfinite(d.loc[m, "effective_rank"])
    ]
    assert {"F2", "F3"} <= set(methods)
    a = d.loc[methods]
    h = 18
    p = Plate(
        139 + h * len(methods),
        "Latent diversity and local sensitivity",
        "Full TRAIN models   /   latent covariance spectrum and Jacobian of the encoder with respect to a local pose perturbation",
        "structural checks",
    )
    axes = row_axes(
        p, len(methods), left=64, y=68, height=h, columns=3, gap=28, right=27
    )
    for i, (ax, key, title) in enumerate(
        zip(
            axes,
            ["effective_rank", "min_rank", "min_singular"],
            ["Effective rank", "Minimum Jacobian rank", "Smallest singular value"],
        )
    ):
        ax.set_title(title)
        xx = a[key].to_numpy()
        if i == 0:
            ax.set_xlim(0, 16)
            ax.set_xticks([0, 4, 8, 12, 16])
        elif i == 1:
            ax.set_xlim(0, 6.5)
            ax.set_xticks([0, 2, 4, 6])
        else:
            ax.set_xlim(*extent(xx, 0.16, zero=True))
        for j, (m, v) in enumerate(zip(methods, xx)):
            c = BLUE if m in ["A3", "F2", "N2"] else TEAL
            if not i:
                p.text(15, 68 + (j + 0.5) * h, m, color=c, strong=True)
            ax.plot([0, v], [j, j], c=c, alpha=0.6, lw=1.0)
            ax.plot(v, j, c=c, marker="s" if c == BLUE else "D", ms=3.7)
            left = v > ax.get_xlim()[1] * 0.6
            ax.annotate(
                f"{v:.4g}",
                (v, j),
                xytext=((-6 if left else 6), -4 if left else 0),
                textcoords="offset points",
                fontsize=6.75,
                ha="right" if left else "left",
                va="center",
            )
    p.note(
        "An encoder Jacobian can have rank six at most. The effective rank of the latent covariance can reach sixteen.",
        44,
    )
    p.note(
        "Blue denotes pair differences and green denotes explicit transport. These tests alone do not measure pose accuracy."
    )
    p.save("27_representation_checks")


def efficiency():
    d = frame("efficiency")
    if "phase" in d:
        d = d[d.phase == "full"]
    d = d.set_index("method", verify_integrity=True)
    e = data()
    methods = ["A2", "A3", "A4", "C2", "C5", "D1M", "D1", "F1", "F2", "F3"]
    q = d.loc[methods]
    z = e.loc[methods]
    p = Plate(
        297,
        "Inference cost and held-out camera errors",
        "Full model timings on the A100 paired with 14-fold errors for the same configurations   /   median of 12 runs",
        "training-fold alignment",
    )
    axes = row_axes(
        p, len(methods), left=54, y=66, height=16, columns=4, gap=24, right=21
    )
    for i, (ax, vals, title) in enumerate(
        zip(
            axes,
            [q.trainable / 1000, q.ms210, z.t_mm, z.r_deg],
            ["Trainable (k)", "210 frames (ms)", "Translation (mm)", "Rotation (°)"],
        )
    ):
        ax.set_title(title)
        raw = e.loc["A0", ("t_mm", "r_deg")[i - 2]] if i > 1 else 0
        lo, hi = extent([*vals, raw], 0.09)
        ax.set_xlim(lo, hi)
        if i > 1:
            reference(ax, raw)
        for j, (m, v) in enumerate(zip(methods, vals)):
            c = (
                BLUE
                if m in ("F2", "A3", "D1M")
                else AMBER if m in ("F1", "A2") else TEAL
            )
            if not i:
                p.text(12, 66 + (j + 0.5) * 16, m, 7.4, c, strong=True)
            ax.plot(
                v,
                j,
                ms=4.2,
                c=c,
                marker="s" if c == BLUE else "^" if c == AMBER else "D",
            )
            left = v > 0.5 * (lo + hi)
            ax.annotate(
                f"{v:.4g}",
                (v, j),
                xytext=((-6 if left else 6), 0),
                textcoords="offset points",
                fontsize=6.95,
                ha="right" if left else "left",
                va="center",
            )
    p.note(
        "Triangles indicate geometry, squares indicate the 16D MLP, and diamonds indicate DeepLie. The dashed line marks VGGT.",
        44,
    )
    visual = q.loc["F3", "extra_visual_ms"]
    p.note(
        f"API times include transfers. Preparing visual features for C5, F1, F2 and F3 separately took {visual:.1f} ms on CPU."
    )
    p.save("28_cost_and_accuracy")
