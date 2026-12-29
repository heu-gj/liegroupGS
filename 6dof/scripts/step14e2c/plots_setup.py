"""Method schematics and observed distributions for Step14E-2C."""

import hashlib
from matplotlib.colors import LinearSegmentedColormap
from .plots_style import (
    Plate,
    E1,
    E2,
    LT,
    LB,
    LA,
    INK,
    GRAY,
    GRID,
    TEAL,
    BLUE,
    AMBER,
    RED,
    frame,
    view,
    jsonfile,
    np,
    pd,
    grid,
    MaxNLocator,
)


def pipeline():
    p = Plate(
        287,
        "Adaptive pose refinement in one VGGT scene",
        "F3   /   frozen D1 representation, six temporal offsets and separate translation and rotation gates",
        "model architecture",
    )
    p.box(
        12,
        47,
        142,
        47,
        "Global VGGT-1B",
        "210 RGB views at 640 × 480\nOne shared scene frame",
    )
    p.arrow(156, 70, 169, 70)
    p.box(
        171,
        47,
        144,
        47,
        "First camera of each track",
        r"$X_i=(T_0)^{-1} T_i$" + "\n14 trajectories of 15 frames",
    )
    p.arrow(317, 70, 330, 70)
    p.box(
        332,
        47,
        170,
        47,
        "Frozen pose encoding",
        "D1 chart and 16 latent coordinates\nLeft action on each valid edge",
        TEAL,
        LT,
    )
    p.arrow(417, 96, 417, 109)
    p.box(
        332,
        111,
        170,
        51,
        "Motion context",
        "12 slots × 23 values, plus 28 local\n304 features per pose",
        TEAL,
        LT,
    )
    p.arrow(330, 136, 317, 136)
    p.box(
        171,
        111,
        144,
        51,
        "Residual prediction",
        "304 → 64 → 64 → 6\nSeparate norm limits",
        BLUE,
        LB,
    )
    p.arrow(169, 136, 156, 136)
    p.box(
        12,
        111,
        142,
        51,
        "Right-local update",
        r"$T_i^{\rm ref}=T_i\,\mathrm{Exp}(\delta\xi_i)$"
        + "\nKeep all 14 anchor poses",
    )
    p.arrow(417, 164, 417, 177)
    p.box(
        332,
        179,
        170,
        47,
        "Reliability features",
        "Motion statistics and predicted geometry\nNo reference poses at inference",
        AMBER,
        LA,
    )
    p.arrow(330, 202, 317, 202)
    p.box(
        171,
        179,
        144,
        47,
        "Two learned gates",
        r"$\delta\xi_i=[g_t\delta\rho_i,\,g_r\delta\phi_i]$"
        + "\nSigmoid weights per frame",
        AMBER,
        LA,
    )
    p.line(171, 202, 162, 202, AMBER, 0.95)
    p.line(162, 202, 162, 150, AMBER, 0.95)
    p.arrow(162, 150, 154, 150, AMBER)
    p.box(
        12,
        179,
        142,
        47,
        "Refined global cameras",
        "210 updated poses in the same\nscene coordinates as the input",
    )
    p.arrow(83, 164, 83, 177)
    p.text(12, 240, "Training only", 7.45, INK, strong=True)
    p.text(
        72,
        240,
        "Reference poses in the training split supervise the residuals. No trajectory crosses a fold boundary.",
        7.25,
    )
    p.note(
        "The input paths share image context. The correction head sees only its own 15-frame path and prediction features."
    )
    p.save("01_adaptive_refinement")


def d1_action():
    import torch
    from src.se3_deeplie_v1.representation import PoseRepresentation
    from src.cameras.se3 import inverse

    prior = jsonfile(E2 / "weights.json")["d1"]
    env = jsonfile(E2 / "inputs.json")
    from pathlib import Path

    file = Path(env["H"]) / "E5a.npz"
    assert hashlib.sha256(file.read_bytes()).hexdigest() == env["files"][file.name]
    assert (
        hashlib.sha256(Path(prior["path"]).read_bytes()).hexdigest() == prior["sha256"]
    )
    module = PoseRepresentation("C", torch.zeros(3), 1.0)
    module.load_state_dict(
        torch.load(prior["path"], map_location="cpu", weights_only=True)["model"]
    )
    module = module.eval().double().requires_grad_(False)
    with np.load(file) as z:
        poses = torch.as_tensor(z["c2w"][:15], dtype=torch.float64)
        ids = z["ids"][:15]
    q = torch.linalg.inv(poses[0]) @ poses
    q[0] = torch.eye(4, dtype=q.dtype)
    q[:, :3, 3] += module.normalizer.center
    z = module(q)
    i, j = 0, 10
    g = q[j] @ inverse(q[i])
    M = module.motion_matrix(g)
    torch.testing.assert_close(M @ z[i], module.action(g, z[i]), atol=1e-11, rtol=1e-11)
    resid = M @ z[i] - z[j]
    # Confirm the plotted residual is the actual network input at offset +10.
    from .network import Adaptive, chart
    from .plots_style import R

    cfg = jsonfile(R / "plan.json")["config"]["F3"]
    model = (
        Adaptive(cfg, 1, module, torch.tensor([0.8, np.pi / 3]))
        .double()
        .requires_grad_(False)
    )
    observations = chart(poses[None, None])
    keys, _ = model.prepare(observations, torch.zeros(1, 1, 15, 8, dtype=torch.float64))
    assert keys.shape == (1, 1, 15, 304)
    assert model.links[i, -1].item() == j
    torch.testing.assert_close(keys[0, 0, i, -17:-1], resid, atol=1e-11, rtol=1e-11)
    return M.numpy(), resid.numpy(), int(ids[i]), int(ids[j])


def representation():
    M, resid, i, j = d1_action()
    p = Plate(
        270,
        "Explicit left action in the 16-dimensional representation",
        f"Frozen Step12A D1   /   observed VGGT motion from camera {i} to {j} in the first TRAIN trajectory",
        "representation audit",
    )
    p.box(
        12,
        50,
        241,
        44,
        "First-relative poses in the D1 chart",
        "Normalize translation and flatten the rotation\nEncode 12 values into a 16-dimensional vector",
    )
    p.arrow(133, 96, 133, 105)
    p.box(
        12,
        107,
        241,
        46,
        "Left motion acting on the latent vector",
        r"$G_{ji}=Q_j Q_i^{-1},\qquad M(G)=S\,[I_4\otimes(AGA^{-1})]\,S^\top$"
        + "\n"
        + r"$A$ normalizes the chart and $S$ is the learned orthogonal basis.",
        TEAL,
        LT,
    )
    p.arrow(133, 155, 133, 164)
    p.box(
        12,
        166,
        241,
        46,
        "Residual supplied to the correction head",
        r"$e_{ij}=M(G_{ji})\,z_i-z_j$"
        + "\n"
        + rf"This pair has $\|e_{{ij}}\|_2={np.linalg.norm(resid):.4f}$.",
        BLUE,
        LB,
    )
    ax = p.ax(294, 60, 144, 144)
    ax.set_title(r"Observed $16\times16$ action matrix")
    vmax = np.abs(M).max()
    cmap = LinearSegmentedColormap.from_list("signed", [RED, "#f7f9fa", TEAL])
    art = ax.imshow(M, cmap=cmap, vmin=-vmax, vmax=vmax, interpolation="nearest")
    for i in [3.5, 7.5, 11.5]:
        ax.axvline(i, c=GRID, lw=0.45)
        ax.axhline(i, c=GRID, lw=0.45)
    for dim in [ax.xaxis, ax.yaxis]:
        dim.set_ticks([0, 3, 7, 11, 15], labels=[1, 4, 8, 12, 16])
    ax.set_ylabel("Output coordinate")
    ax.set_xlabel("Input coordinate", labelpad=1)
    cb = p.fig.colorbar(art, cax=p.ax(451, 61, 8, 142))
    cb.ax.yaxis.set_major_locator(MaxNLocator(5))
    cb.outline.set_visible(False)
    p.note(
        "Each matrix entry is computed from the frozen encoder basis and the input motion. This is a structural check."
    )
    p.save("02_latent_action")


def gates():
    p = Plate(
        301,
        "Two learned weights for each local update",
        "F3   /   translation and rotation use independent sigmoid outputs from a shared gate network",
        "14-fold correction-head evaluation",
    )
    p.box(
        12,
        48,
        139,
        45,
        "Pose and motion context",
        "304 values from the pose,\nmotion and latent residuals",
        TEAL,
        LT,
    )
    p.box(
        12,
        104,
        139,
        45,
        "Reliability features",
        "4 motion statistics and\n8 visual features",
        AMBER,
        LA,
    )
    for y in [70, 126]:
        p.line(151, y, 161, y, GRAY, 0.85)
    p.line(161, 70, 161, 126, GRAY, 0.85)
    p.arrow(161, 98, 175, 98)
    p.box(
        177,
        72,
        125,
        53,
        "Gate network",
        "316 → 32 → 2\nTwo logits per camera",
        AMBER,
        LA,
    )
    p.line(302, 98, 317, 98, GRAY, 0.85)
    p.line(317, 70, 317, 126, GRAY, 0.85)
    for y, title, text, c, fill in [
        (70, "Translation", r"$g_t=\sigma(a_t),\qquad \rho=g_t\,\delta\rho$", BLUE, LB),
        (126, "Rotation", r"$g_r=\sigma(a_r),\qquad \phi=g_r\,\delta\phi$", TEAL, LT),
    ]:
        p.arrow(317, y, 330, y)
        p.box(332, y - 22, 170, 44, title, text, c, fill, 8.5)
    q = view("frames", "F3")
    assert q.frame.nunique() == 210
    q = q[q.within != 0]
    assert len(q) == 196
    p.line(12, 160, 502, 160)
    for i, (axis, c, label) in enumerate(
        [("t", BLUE, "Translation"), ("r", TEAL, "Rotation")]
    ):
        x = q["g_" + axis].to_numpy()
        assert np.isfinite(x).all() and (x >= 0).all() and (x <= 1).all()
        ax = p.ax(42 + i * 248, 184, 202, 65)
        ax.hist(x, bins=np.linspace(0, 1, 21), color=c, ec="white", lw=0.45)
        ax.set_xlim(0, 1)
        ax.grid(axis="y")
        ax.yaxis.set_major_locator(MaxNLocator(3, integer=True))
        ax.set_ylabel("Frames")
        ax.set_title(f"{label}   /   median gate {np.median(x):.3f}")
    p.note(
        "Each histogram uses all 196 non-anchor predictions, with equal-width bins from zero to one."
    )
    p.save("03_dual_gates")


def distributions():
    x = pd.read_csv(E2 / "input_distributions.csv").set_index(
        ["input", "feature"], verify_integrity=True
    )
    scale = jsonfile(E1 / "E5a_init.json")["scale"]
    p = Plate(
        292,
        "Motion statistics before and after scene normalization",
        "Historical 15-frame predictions and one 210-view pass of VGGT-1B   /   14 paths and 196 successive motions",
        "visual inputs",
    )
    rows = [
        ("historical_15", "Independent paths", GRAY, "o"),
        ("global_raw_C1", "Global, raw units", BLUE, "s"),
        ("normalised_C2", "Global, E5a units", TEAL, "D"),
    ]
    for i, (_, label, c, m) in enumerate(rows):
        p.bg.plot(18 + 160 * i, 49, marker=m, color=c, ms=4)
        p.text(25 + 160 * i, 49, label, 7.5, c)
    cols = [
        ("radius_rms", "RMS radius per path"),
        ("local_center_norm", "First-relative centre distance"),
        ("step_norm", "Adjacent translation"),
        ("step_deg", "Adjacent rotation (°)"),
    ]
    for j, (feature, title) in enumerate(cols):
        ax = p.ax(28 + (j % 2) * 248, 77 + (j // 2) * 93, 182, 53)
        ax.set_title(title)
        ax.set_yticks([])
        ax.set_ylim(2.55, -0.55)
        ax.spines["left"].set_visible(False)
        grid(ax, "x")
        for k, (source, label, c, m) in enumerate(rows):
            record = x.loc[(source, feature)]
            a, b, v = record["q05"], record["q95"], record["median"]
            ax.plot([a, b], [k, k], color=c, lw=1.45, solid_capstyle="round")
            ax.scatter(v, k, marker=m, c=c, s=15, zorder=3, ec="white", lw=0.45)
            ax.text(
                1.04,
                k,
                f"{v:.3f}",
                ha="left",
                va="center",
                fontsize=7.1,
                color=c,
                transform=ax.get_yaxis_transform(),
            )
    p.note(
        "Markers and labels show medians. Segments span the 5th to 95th percentiles. Distances use their input units.",
        44,
    )
    p.note(
        f"E5a multiplies both camera centres and depth by {scale:.6f}. The rotation is unchanged by this conversion."
    )
    p.save("04_input_distributions")


def supervision():
    x = frame("targets")
    x = x[(x.phase == "full") & (x.domain == "high")]
    if "method" in x:
        x = x[x.method == "F3"]
    assert x.frame.nunique() == len(x) == 210
    p = Plate(
        251,
        "Supervised local residuals for the global VGGT input",
        "Full TRAIN labels   /   right-local logarithm of the transform from the predicted camera to its supervision target",
        "training targets",
    )
    for i, (col, c, label) in enumerate(
        [
            ("rho_norm", BLUE, "Translation norm (E5a units)"),
            ("phi_deg", TEAL, "Rotation norm (°)"),
        ]
    ):
        ax = p.ax(45 + i * 248, 72, 197, 112)
        y = np.sort(x[col].to_numpy())
        assert np.isfinite(y).all() and np.all(y >= 0)
        ax.step(y, np.arange(1, len(y) + 1) / len(y), color=c, lw=1.3, where="post")
        ax.set(xlabel=label, ylabel="Cumulative fraction", ylim=(-0.015, 1.03))
        ax.set_title(
            f"Median {np.median(y):.3f}    /    95th percentile {np.percentile(y,95):.3f}",
            fontdict={"fontsize": 7.7},
        )
        grid(ax)
        ax.set_xlim(0, max(y) * 1.04)
    p.note(
        "The curves describe all 210 labels, including anchors. Each held-out experiment constructs supervision anew from its training split."
    )
    p.save("05_target_residuals")
