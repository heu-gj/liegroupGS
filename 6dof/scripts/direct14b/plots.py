"""English publication figures. All scores use the untouched, frozen predictions."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .run import OUT, FIG, assets, data, relative, Path
from .evaluate import frozen_arrays
from step14as.scoring import T, R, MT, MR, S, MS, RT, RR

COLORS = [
    "#526679",
    "#ce7831",
    "#9566ae",
    "#007d79",
    "#2756a3",
    "#bb4652",
    "#74934b",
    "#765043",
    "#555555",
]
plt.rcParams.update(
    {
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": plt.cycler(color=COLORS),
        "pdf.fonttype": 42,
        "axes.axisbelow": True,
    }
)
labels = {
    T: "Position RMSE (mm)",
    R: "Rotation RMSE (deg)",
    S: "Shape RMSE",
    MS: "Relative shape RMSE",
    RT: "Translation RPE (mm)",
    RR: "Rotation RPE (deg)",
    MT: "Translation RPE (mm)",
    MR: "Rotation RPE (deg)",
}


def save(f, name):
    for ext in ["pdf", "png"]:
        f.savefig(FIG / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(f)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    val = pd.read_csv(OUT / "val_pose_metrics.csv").set_index("method")
    direct = ["U0", "U-G1", "U-G6", "U-M1", "U-M6", "U-D1", "U-D6"]

    def bars(key, arms, metrics):
        f, axes = plt.subplots(
            1,
            len(metrics),
            figsize=(3.45 * len(metrics), 0.34 * len(arms) + 0.66),
            layout="constrained",
            squeeze=False,
        )
        for ax, field in zip(axes[0], metrics):
            vs = val.loc[arms, field]
            bars = ax.barh(arms, vs, color=COLORS[: len(arms)], height=0.66)
            ax.invert_yaxis()
            ax.bar_label(
                bars, fmt="%.2f" if field == T else "%.4f", padding=3, fontsize=7
            )
            ax.set(xlabel=labels[field], xlim=(0, vs.max() * 1.32))
            ax.grid(axis="x", alpha=0.2)
        if "U0" in arms and T in metrics:
            f.supxlabel("U0 assumes one native unit equals one metre.", fontsize=7)
        save(f, key)

    bars("position", direct, [T])
    bars("rotation", direct, [R])
    bars("latent", ["U-G1", "U-M1", "U-D1", "U-G6", "U-M6", "U-D6"], [T, R])
    bars("transport", [k + "-" + a for k in "URL" for a in ("M1", "D1")], [T, R])
    bars("supervision", [k + "-" + a for k in "URL" for a in ("D1", "D6")], [MT, MR])
    bars("scale_input", [k + a for k in "URL" for a in ["0", "-D1", "-D6"]], [T, R])
    bars("head_range", ["U-M1-H0", "U-M1", "U-D1-H0", "U-D1"], [T, R])
    bars("shape", direct, [S, MS])
    for key, file, fields, x, xlabel in [
        ("rpe", "multihorizon_rpe", [RT, RR], "k", "Frame gap"),
        (
            "robustness",
            "scale_robustness",
            [T, R],
            "multiplier",
            "Input scale multiplier",
        ),
    ]:
        d = pd.read_csv(OUT / (file + ".csv")).query('trajectory=="ALL"')
        if key == "rpe":
            d = d.query('split=="VAL"')
        f, axes = plt.subplots(1, 2, figsize=(7, 2.8), layout="constrained")
        for ax, field in zip(axes, fields):
            for a, marker in zip(["U-G1", "U-M1", "U-D1", "U-D6"], "os^D"):
                sub = d[d.method == a]
                ax.plot(sub[x], sub[field], marker=marker, label=a, ms=3, lw=1.1)
            ax.grid(alpha=0.2)
            ax.set(xlabel=xlabel, ylabel=labels[field], xticks=sorted(d[x].unique()))
        axes[0].legend(loc="upper center",bbox_to_anchor=(1.07,1.18),ncol=4,frameon=False, fontsize=7)
        save(f, key)
    f, axes = plt.subplots(1, 2, figsize=(7, 2.9), layout="constrained")
    for ax, key, label in zip(
        axes,
        ["total", "grad_before_clip"],
        ["Weighted loss", "Gradient norm before clipping"],
    ):
        for a in direct[1:]:
            v = pd.read_csv(OUT / f"{a}_pilot.csv")
            ax.plot(v.step, v[key].rolling(50).mean(), label=a, lw=1)
        ax.set(xlabel="Pilot step (50-step mean)", ylabel=label, yscale="log")
        ax.grid(alpha=0.2)
    axes[0].legend(fontsize=6, ncol=2)
    save(f, "training")
    arrays = frozen_arrays()
    entry, _, _ = data()
    gt = assets.labels(Path(entry["root"]), entry, "val")
    f = plt.figure(figsize=(10.5, 4.4))
    f.subplots_adjust(left=.035,right=.97,bottom=.18,top=.83,wspace=.19)
    for i, n in enumerate(sorted(gt)):
        ax = f.add_subplot(1, 3, i + 1, projection="3d")
        series = {
            "GT": relative(gt[n]),
            **{a: arrays["VAL_" + a][n] for a in ["U0", "U-M1", "U-D1", "U-D6"]},
        }
        for (a, p), style in zip(series.items(), ["k--", ".-", "^-", "o-", "s-"]):
            ax.plot(*p[:, :3, 3].T, style, ms=2.5, lw=1.3, label=a)
        xyz = np.concatenate([p[:, :3, 3] for p in series.values()])
        mid = (xyz.max(0) + xyz.min(0)) / 2
        size = np.ptp(xyz, axis=0).max() * 0.55
        for value, lim in zip(mid, [ax.set_xlim, ax.set_ylim, ax.set_zlim]):
            lim(value - size, value + size)
        ax.set_box_aspect((1, 1, 1))
        ax.set(title=n, xlabel="x (m)", ylabel="y (m)", zlabel="z (m)")
        ax.tick_params(labelsize=6, pad=0)
        ax.locator_params(nbins=4)
    f.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=5, frameon=False)
    f.supxlabel(
        "First-camera coordinates, no fitted alignment. U0 assumes one native unit equals one metre.",
        fontsize=8,
    )
    save(f, "trajectories")


if __name__ == "__main__":
    main()
