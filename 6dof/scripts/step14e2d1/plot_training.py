"""Training evidence and model diagram for the direct pose experiment."""

from .plot_style import *
from scipy.spatial.transform import Rotation


def architecture():
    p = Page(
        271,
        "Direct pose refinement in a frozen 16-dimensional representation",
        "Both models see the same sequence of 15 predicted camera poses. Only the transport of latent vectors differs.",
        "Replica office_2    /    pose-only inference    /    matched residual heads",
    )
    p.box(
        12,
        48,
        143,
        46,
        "VGGT camera sequence",
        "OpenCV camera-to-world\n15 poses in one global frame",
    )
    p.box(
        179,
        48,
        151,
        46,
        "Pose normalization",
        "Scene RMS spread of centres\nrelative pose from the first camera",
    )
    p.box(
        354,
        48,
        148,
        46,
        "Frozen D1 encoder",
        "12 → 64 → 64 → 16\nposition and rotation matrix",
    )
    p.arrow(155, 71, 179, 71)
    p.arrow(330, 71, 354, 71)
    p.line(427, 94, 427, 105)
    p.line(133, 105, 427, 105)
    p.arrow(133, 105, 133, 115)
    p.arrow(382, 105, 382, 115)
    p.box(
        12,
        115,
        240,
        43,
        "R1, R3     Ordinary MLP",
        r"Latent difference   $z_i-z_j$",
        BLUE,
        "#edf4fc",
    )
    p.box(
        263,
        115,
        239,
        43,
        "R2, R4     DeepLie",
        r"Explicit SE(3) action   $M(g_{ji})z_i-z_j$",
        TEAL,
        "#e5f4f0",
    )
    p.line(133, 158, 133, 168)
    p.line(382, 158, 382, 168)
    p.line(86, 168, 382, 168)
    p.arrow(86, 168, 86, 177)
    p.box(
        12,
        177,
        148,
        49,
        "Motion relations",
        "12 directed temporal slots\ntwist, latent residual and mask",
    )
    p.box(
        183,
        177,
        148,
        49,
        "Residual head",
        "304 → 64 → 64 → 6\nzero-initialized final layer",
    )
    p.box(
        354,
        177,
        148,
        49,
        "Right update",
        r"$X_i\,\mathrm{Exp}(\delta\xi_i)$" + "\nrestore units and global frame",
    )
    p.arrow(331, 201, 354, 201)
    p.arrow(160, 201, 183, 201)
    p.note(
        "Training uses pose error, equal-weight motion at lags 1, 2, 3, 5, 8 and 10, and a uniform identity penalty."
    )
    p.save("01_pose_refinement")


def domains():
    p = Page(
        331,
        "Motion and prediction errors across the two training sets",
        "Empirical cumulative distributions. Each step belongs to a single trajectory. All 210 frames contribute to pose errors.",
        "Replica office_2    /    A historical paths    /    B new training paths    /    14 paths per set",
    )
    for x, c, name in [
        (13, SLATE, "A   Historical trajectories"),
        (174, TEAL, "B   Additional trajectories"),
    ]:
        p.line(x, 48, x + 15, 48, c, 1.7)
        p.text(x + 20, 48, name, 7.25, c, bold=True)
    p.text(337, 48, "Legend values show median and P95", 7.1, SLATE)
    titles = [
        "GT centre displacement per step (mm)",
        "GT rotation per step (°)",
        "VGGT centre error (mm)",
        "VGGT rotation error (°)",
    ]
    arrays = {}
    for dataset in ["A", "B"]:
        x = scores("pose_frames", dataset)
        x = x[x.method.eq("R0")].sort_values("frame")
        with np.load(W / "train.npz") as z:
            gt = z[dataset + "_gt"].reshape(14, 15, 4, 4)
        step = np.linalg.norm(np.diff(gt[:, :, :3, 3], axis=1), axis=-1).ravel() * 1e3
        rot = gt[:, :, :3, :3]
        angles = (
            Rotation.from_matrix(
                (rot[:, :-1].swapaxes(-1, -2) @ rot[:, 1:]).reshape(-1, 3, 3)
            ).magnitude()
            * 180
            / np.pi
        )
        np.testing.assert_allclose(
            x[["gt_x", "gt_y", "gt_z"]], gt[:, :, :3, 3].reshape(-1, 3), atol=1e-6
        )
        arrays[dataset] = step, angles, x.t_mm.to_numpy(), x.r_deg.to_numpy()
    for i, title in enumerate(titles):
        xo, yo = 39 + 249 * (i % 2), 65 + 123 * (i // 2)
        p.text(xo, yo, title, 7.9, bold=True)
        ax = p.axis(xo, yo + 11, 204, 71)
        for j, (key, c) in enumerate([("A", SLATE), ("B", TEAL)]):
            q = np.sort(arrays[key][i])
            assert len(q) == (196 if i < 2 else 210) and np.isfinite(q).all()
            y = np.arange(1, len(q) + 1) / len(q)
            ax.step(q, y, where="post", color=c, lw=1.25, ls=["--", "-"][j])
            q50, q95 = np.percentile(q, [50, 95])
            p.text(
                xo + 105 * j,
                yo + 103,
                f"{key}   {q50:.2f}  /  {q95:.2f}",
                7.15,
                c,
                bold=True,
            )
        grid(ax, "x", 5)
        ax.grid(axis="y")
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "25%", "50%", "75%", "100%"])
        ax.set_ylim(0, 1.015)
        ax.set_xlim(left=0)
    p.save("02_training_distributions")


def scale_bar(ax):
    x1, x2 = ax.get_xlim()
    y1, y2 = ax.get_ylim()
    w = x2 - x1
    bar = 10 ** np.floor(np.log10(w * 0.29))
    for j in (5, 2, 1):
        if bar * j <= w * 0.29:
            bar *= j
            break
    a = (x1 + 0.04 * w, y1 + 0.066 * (y2 - y1))
    ax.plot([a[0], a[0] + bar], [a[1], a[1]], lw=1.25, color=SLATE)
    ax.text(
        a[0] + bar + 0.02 * w,
        a[1],
        f"{bar:g} m",
        fontsize=6.5,
        color=SLATE,
        va="center",
    )


def footprint(ax, arrays):
    a = np.concatenate(arrays)
    lo, hi = a.min(0), a.max(0)
    w, h = ax.get_position().size * ax.figure.get_size_inches()
    # Allocate space below the plot for an unambiguous distance bar.
    s = max((hi[0] - lo[0]) / (0.85 * w), (hi[1] - lo[1]) / (0.68 * h), 0.05)
    cx, cy = 0.5 * (lo + hi)
    ax.set(
        xlim=(cx - 0.5 * w * s, cx + 0.5 * w * s),
        ylim=(cy - 0.60 * h * s, cy + 0.40 * h * s),
    )
    ax.set_axis_off()
    scale_bar(ax)
    return s


def motions():
    p = Page(
        454,
        "Fourteen camera motions from the new training set",
        "GT camera centres in the horizontal x–z plane. Dots show sampled frames. Short strokes indicate viewing directions.",
        "Dataset B   /   14 paths of 15 poses each   /   ground truth for training supervision",
    )
    items = csv("routes_tracks").query("split=='B'").sort_values("track")
    assert len(items) == 14
    with np.load(W / "train.npz") as z:
        paths = z["B_gt"].reshape(14, 15, 4, 4)
    for idx, row in enumerate(items.itertuples()):
        x, y = 12 + (idx % 4) * 124, 46 + (idx // 4) * 95
        p.text(x, y, row.track, 7.45, TEAL, bold=True)
        p.text(x + 21, y, row.motion.replace("_", " ").capitalize(), 7.45, bold=True)
        ax = p.axis(x, y + 8, 117, 66)
        q = paths[idx][:, [0, 2], 3]
        s = footprint(ax, [q])
        ax.plot(*q.T, c=TEAL, lw=1, marker="o", ms=2.5, zorder=3)
        ax.scatter(*q[0], s=27, fc="white", ec=TEAL, lw=1.1, zorder=5)
        ax.scatter(*q[-1], s=17, c=AMBER, marker="D", lw=0, zorder=4)
        for j in (0, 4, 9, 14):
            v = paths[idx][j, [0, 2], 2] * s * 0.13
            ax.plot(
                [q[j, 0], q[j, 0] + v[0]],
                [q[j, 1], q[j, 1] + v[1]],
                color=SLATE,
                lw=0.8,
            )
        length = np.linalg.norm(np.diff(paths[idx, :, :3, 3], axis=0), axis=-1).sum()
        rot = paths[idx, :, :3, :3]
        turn = np.rad2deg(
            Rotation.from_matrix(rot[:-1].transpose(0, 2, 1) @ rot[1:])
            .magnitude()
            .sum()
        )
        p.text(
            x + 58, y + 82, f"{length:.2f} m    /    {turn:.1f}°", 7, SLATE, ha="center"
        )
        if idx < 12:
            p.line(x, y + 88, x + 116, y + 88)
    x, y = 260, 335
    p.fill(x, y, 240, 84)
    p.text(x + 10, y + 12, "Reading the paths", 8, bold=True)
    p.bg.plot(x + 13, y + 27, "o", mfc="white", mec=TEAL, ms=5)
    p.text(x + 22, y + 27, "First frame", 7.4)
    p.bg.plot(x + 112, y + 27, "D", c=AMBER, ms=4)
    p.text(x + 121, y + 27, "Last frame", 7.4)
    for j, line in enumerate(
        [
            "Numbers give cumulative 3D path length and rotation.",
            "Each view has its own scale and equal x and z units.",
            "The vertical world axis is y.",
        ]
    ):
        p.text(x + 10, y + 44 + 13 * j, line, 7, SLATE)
    p.save("03_training_motions")


def losses():
    p = Page(
        324,
        "Training and development losses at seven fixed checkpoints",
        "Solid lines show the training objective. Dashed lines use four separate development paths. Both use the same loss.",
        "Training subsets A and A+B    /    internal development set    /    no test labels used",
    )
    d = csv("trend")
    lo, hi = limits(d[["train_loss", "dev_loss"]], zero=True)
    p.line(12, 48, 30, 48, DARK, 1.4)
    p.text(36, 48, "Training", 7.25)
    p.line(109, 48, 127, 48, DARK, 1.4, ls="--")
    p.text(133, 48, "Development", 7.25)
    p.text(247, 48, "Pose + 0.35 × motion + 0.60 × identity", 7.25, SLATE)
    for j, m in enumerate(LEARNED):
        x, y = 42 + 247 * (j % 2), 65 + 116 * (j // 2)
        a = p.axis(x, y + 9, 201, 78)
        p.text(x, y, m + "   " + LABEL[m], 7.8, COLORS[m], bold=True)
        q = d[d.method.eq(m)].sort_values("step")
        assert q.step.tolist() == STEPS
        for col, typ in [("train_loss", "-"), ("dev_loss", "--")]:
            model_line(
                a,
                STEPS,
                q[col],
                m,
                ls=typ,
                mfc=COLORS[m] if typ == "-" else "white",
                lw=1.15,
                ms=3.25,
            )
        grid(a, "y")
        a.set_xticks([0, 100, 300, 500, 750, 1000])
        a.set(xlim=(-16, 1016), ylim=(max(lo, 0), hi))
        p.text(x + 201, y, "Adam updates", 6.9, SLATE, "right")
    p.note(
        "Markers indicate recorded values. Lines connect checkpoints for readability. The final model always uses step 1000."
    )
    p.save("04_training_development_loss")


def overfit():
    p = Page(
        358,
        "Pose error during training and on unseen camera paths",
        "All test checkpoints were scored together after model freezing. Step 1000 was fixed before the test.",
        "Training, internal development and independent test   /   one scene",
    )
    ser = [
        ("train", SLATE, "Training", "o", "-"),
        ("dev", AMBER, "Development", "s", "--"),
        ("test", TEAL, "Dataset C", "D", "-"),
    ]
    for idx, (_, c, label, m, ls) in enumerate(ser):
        x = 14 + 106 * idx
        p.bg.plot(
            [x, x + 6, x + 12],
            [48] * 3,
            c=c,
            ls=ls,
            marker=m,
            markevery=[1],
            ms=3,
            lw=1,
        )
        p.text(x + 18, 48, label, 7.5)
    p.text(360, 48, "Horizontal axis     Adam updates", 7.2, SLATE)
    d = csv("generalization")
    for row, (unit, label) in enumerate(
        [("mm", "Translation RMSE (mm)"), ("deg", "Rotation RMSE (°)")]
    ):
        y = 66 + 129 * row
        p.text(12, y, label, 8, bold=True)
        lim = limits(d[[k + "_" + unit for k, *_ in ser]], pad=0.08)
        for j, m in enumerate(LEARNED):
            x = 37 + 121 * j
            p.text(
                x + 47, y + 14, m + "   " + LABEL[m], 7.35, COLORS[m], "center", True
            )
            a = p.axis(x, y + 25, 92, 78)
            q = d[d.method.eq(m)].sort_values("step")
            assert q.step.tolist() == STEPS
            for k, c, _, mk, ls in ser:
                a.plot(
                    STEPS,
                    q[k + "_" + unit],
                    c=c,
                    lw=1.05,
                    ls=ls,
                    marker=mk,
                    ms=2.8,
                    mew=0.5,
                )
            grid(a, "y", 3)
            a.set_xticks([0, 500, 1000])
            a.set(xlim=(-35, 1035), ylim=lim)
            if j:
                a.set_yticklabels([])
    p.note(
        "Training errors cover A for R1 and R2, and A+B for R3 and R4. All four models share the four development paths."
    )
    p.save("05_generalization_curves")
