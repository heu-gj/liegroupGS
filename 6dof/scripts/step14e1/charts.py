"""Paper figures 10–14 and 20, drawn from all frozen evaluation ledgers."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd

from .paths import FIG, R, read


INK, MUTED, BLUE, GREEN, AMBER = "#203244", "#50667A", "#22669E", "#007B72", "#B64B2B"
GRID, TINT = "#C7D4DA", "#F1F5F7"
OLD = [f"{mode}-{g}{i}" for mode in "FJ" for g in "AB" for i in range(4)]
LABELS = {
    "E0": "GT pose + K",
    "Oracle": "GT depth oracle",
    "E1n": "A0 rescaled",
    "E2": "Global VGGT",
    "E3b": "Shared K",
    "E3c": "Known K",
    "E4": "Refine f + pose",
    "E4b": "Refine, fixed K",
    "E4K": "Refine, known K",
    "E5a": "640 px source",
    "E5b": "640 px training",
    "E5c": "Density control",
    "E5d": "Progressive SH",
    "E5e": "SH, 10k steps",
}
ORDER = [f"{key}-{mode}" for key in LABELS for mode in "FJ"]


def load(preview=False):
    scores = [pd.read_csv(R / "history_summary.csv")]
    fit = {key: dict(steps=3000, gaussians=24000) for key in OLD}
    for path in sorted(R.glob("*_fit.json")):
        run = read(path)
        key = run["method"]
        target = R / f"{key}_summary.csv"
        if preview and not target.exists():
            continue
        table = pd.read_csv(target)
        if not table.method.eq(key).all() or key in fit:
            raise ValueError(f"Duplicate or misidentified method {key}")
        scores.append(table)
        fit[key] = run
    rows = pd.concat(scores, ignore_index=True)
    if not (rows.views.eq(45) & rows.train_views.eq(210)).all():
        raise ValueError("Incomplete view ledger")
    if not (rows.failures.eq(0) & rows.train_failures.eq(0)).all():
        raise ValueError("Failed render rows in the source ledger. Inspect before publication.")
    order = OLD + [key for key in ORDER if key in fit] + sorted(set(fit) - set(ORDER) - set(OLD))
    if not preview:
        required = {f"{key}-F" for key in LABELS} | {f"{key}-J" for key in ("E1n", "E2", "E3b", "E3c", "E4", "E4K")}
        if required - set(fit):
            raise ValueError(f"Missing requested experiments: {sorted(required - set(fit))}")
    data = {}
    for res in ("160x120", "640x480"):
        block = rows[rows.resolution.eq(res)]
        if block.empty:
            continue
        methods = order if res == "160x120" else [m for m in order if m in set(block.method)]
        sets = {p: df.set_index("method", verify_integrity=True).loc[methods]
                for p, df in block.groupby("protocol")}
        main, shared = sets["P2"].copy(), sets["P2_shared"]
        np.testing.assert_allclose(main.train_psnr, shared.train_psnr)
        for field in ("psnr", "ssim", "lpips", "alpha_gt_half", "blank"):
            main["shared_" + field] = shared[field]
        if res == "160x120":
            main["original_blank"] = sets["P0"].blank
        for field in ("steps", "gaussians"):
            main[field] = [fit[key][field] for key in methods]
        data[res] = main
    return data


def group(key):
    if key in OLD:
        return key[:3]
    if key.startswith(("Oracle", "E0")):
        return "GT"
    return key[:2]


def save(fig, destination, stem):
    for suffix in ("pdf", "png"):
        fig.savefig(destination / f"{stem}.{suffix}", dpi=320, bbox_inches="tight", pad_inches=.055)
    plt.close(fig)


def legend(field):
    def marker(label, symbol, color, hollow=False):
        return Line2D([], [], marker=symbol, markersize=4.8, markeredgecolor=color, lw=0,
                      markerfacecolor="none" if hollow else color, label=label)

    if field == "gap":
        return [marker("TRAIN", "s", BLUE), marker("VAL, P2", "o", GREEN),
                marker("VAL, P2 shared", "D", AMBER, True)]
    if field == "coverage":
        return [marker("Mean opacity", "s", BLUE), marker("Pixels above 0.5, P2", "o", GREEN),
                marker("Pixels above 0.5, P2 shared", "D", AMBER, True)]
    if field == "psnr":
        return [Patch(facecolor=GREEN, label="P2"), Line2D([], [], marker="|", markersize=8, markeredgewidth=1.6,
                                                          color=AMBER, lw=0, label="P2 shared")]
    return [marker("P2", "o", GREEN), marker("P2 shared", "D", AMBER, True)]


def limits(frame, field):
    if field == "psnr":
        return 0, 5 * np.ceil((frame[["psnr", "shared_psnr"]].max().max() + 1) / 5)
    if field == "gap":
        bounds, increment = frame[["psnr", "shared_psnr", "train_psnr"]].to_numpy(), 5
    elif field == "coverage":
        lower = 100 * frame[["alpha_mean", "alpha_gt_half", "shared_alpha_gt_half"]].min().min()
        return max(0, 5 * np.floor((lower - 2) / 5)), 101
    else:
        bounds, increment = frame[[field, "shared_" + field]].to_numpy(), .05
    lo, hi = np.floor(bounds.min() / increment), np.ceil(bounds.max() / increment)
    return (lo - .2) * increment, (hi + .2) * increment


def numeric(ax, position, label, values, color):
    trans = ax.get_yaxis_transform()
    ax.text(position, -.78, label, transform=trans, ha="center", va="bottom", fontsize=7,
            color=color, weight="bold")
    for i, value in enumerate(values):
        ax.text(position, i, value, transform=trans, ha="center", va="center", fontsize=7.2, color=color)


def panel(ax, frame, field, xlim, subtitle):
    y = np.arange(len(frame))
    ax.set_xlim(xlim)
    ax.set_ylim(len(frame) - .5, -.5)
    ax.set_yticks(y, frame.index)
    ax.tick_params(axis="y", length=0, pad=4, colors=INK, labelsize=7.4)
    ax.tick_params(axis="x", length=2.3, pad=2, colors=MUTED, labelsize=7.2)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, lw=.45)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
    ax.text(0, -.78, subtitle, transform=ax.get_yaxis_transform(), color=INK,
            fontsize=8.6, weight="bold", ha="left", va="bottom")
    for i in y:
        if i % 2:
            ax.axhspan(i-.5, i+.5, color=TINT, ec="none", zorder=-2)
        if i and group(frame.index[i]) != group(frame.index[i - 1]):
            ax.axhline(i-.5, color=GRID, lw=.68)
    if field == "psnr":
        ax.barh(y, frame.psnr, height=.58, color=GREEN, zorder=2)
        ax.vlines(frame.shared_psnr, y-.39, y+.39, color="white", lw=2.5, zorder=3)
        ax.vlines(frame.shared_psnr, y-.39, y+.39, color=AMBER, lw=1.4, zorder=4)
    else:
        if field in ("gap", "coverage"):
            if field == "gap":
                left, right, other = frame.psnr, frame.train_psnr, frame.shared_psnr
            else:
                left, right, other = 100 * frame.alpha_gt_half, 100 * frame.alpha_mean, 100 * frame.shared_alpha_gt_half
            ax.scatter(right, y, s=12, color=BLUE, marker="s", zorder=4)
        else:
            left, right, other = frame[field], frame["shared_" + field], frame["shared_" + field]
        ax.hlines(y, left, right, color="#91A7B5", lw=1.2, zorder=3)
        ax.scatter(left, y, s=16, color=GREEN, marker="o", zorder=4)
        ax.scatter(other, y, s=29, marker="D", facecolor="none", edgecolor=AMBER, lw=.85, zorder=5)
    if field == "gap":
        numeric(ax, 1.15, "Gap (dB)", [f"{v:.2f}" for v in frame.gap_psnr], INK)
    elif field == "coverage":
        numeric(ax, 1.10, "P0", [str(int(v)) for v in frame.original_blank], MUTED)
        numeric(ax, 1.25, "P2", [str(int(v)) for v in frame.blank], GREEN)
        numeric(ax, 1.40, "Low", [str(int(v)) for v in frame.low], BLUE)
    else:
        n = 2 if field == "psnr" else 3
        numeric(ax, 1.10, "P2", [f"{v:.{n}f}" for v in frame[field]], GREEN)
        numeric(ax, 1.30, "Shared", [f"{v:.{n}f}" for v in frame["shared_" + field]], AMBER)
    for edge in ("top", "left", "right"):
        ax.spines[edge].set_visible(False)


def comparison(data, dest, field, stem, title, axis_label, note):
    blocks = [data.loc[OLD], data.drop(index=OLD)]
    h = .19 * max(len(x) for x in blocks) + 1.44
    fig, axes = plt.subplots(1, 2, figsize=(7.1, h))
    reserved = .50 if field == "gap" else .91 if field == "coverage" else .84
    for i, (ax, frame) in enumerate(zip(axes, blocks)):
        ax.set_position([(.52 + 3.56 * i) / 7.1, .61/h, (2.95 - reserved) / 7.1, 1 - 1.42/h])
        panel(ax, frame, field, limits(data, field), ("A   Step14D", "B   Step14E-1")[i])
        ax.set_xlabel(axis_label, color=MUTED, fontsize=7.6, labelpad=2)
    fig.text(.001, 1 - .075/h, title, ha="left", va="top", color=INK, fontsize=10.2, weight="bold")
    fig.text(.999, 1 - .088/h, "office_2 pilot   /   160 × 120   /   45 VAL views", ha="right", va="top",
             color=MUTED, fontsize=7.7)
    entries = legend(field)
    fig.legend(handles=entries, frameon=False, loc="upper left", ncol=len(entries), handlelength=1,
               columnspacing=1.55, handletextpad=.5, fontsize=7.8, labelcolor=INK,
               bbox_to_anchor=(0, 1 - .30/h), borderaxespad=0, borderpad=0)
    fig.text(.002, .052/h, note, ha="left", va="bottom", color=MUTED, fontsize=7.25)
    save(fig, dest, stem)


def label(key):
    if key in OLD:
        family = "Visual" if key[2] == "A" else "Radius"
        return family + (" baseline", " geometry", " MLP", " DeepLie")[int(key[-1])]
    return LABELS.get(key.split("-")[0], key)


def ablation(data, dest):
    """All sample means use the full, unchanged VAL set. Draw the two resolutions separately."""
    count = sum(map(len, data.values()))
    fig, ax = plt.subplots(figsize=(8.65, .178 * count + 1.75))
    ax.set_position([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(count + 8.15, -1.10)
    ax.axis("off")
    ax.text(0, -.75, "Frozen 3DGS reconstruction on Replica office_2", fontsize=11, color=INK,
            weight="bold", va="center")
    ax.text(1, -.75, "Exploratory pilot   /   Seed 401   /   210 TRAIN and 45 VAL views", fontsize=8, color=MUTED, va="center", ha="right")
    headings = ["Model", "Condition", "Steps", "Gauss.", "ATE", "Rot.", "Train", "VAL", "Shared",
                "SSIM", "LPIPS", "Mean α", "Cov.", "Blank"]
    pos = [.006, .083, .270, .333, .397, .457, .523, .580, .644, .711, .773, .837, .903, .971]
    for x in (.235, .365, .488, .678, .805):
        ax.vlines(x, 1.35, count + 2.45 + len(data), color=GRID, lw=.5, zorder=.6)
    for x, txt in ((.116, "Experimental condition"), (.30, "Budget"), (.426, "Pose"), (.583, "PSNR (dB) ↑"),
                   (.741, "Image quality"), (.903, "Visibility")):
        ax.text(x, .80, txt, fontweight="bold", va="center", ha="center", fontsize=8.0, color=INK)
    ax.add_patch(Rectangle((0, 1.35), 1, 1.1, color=INK, ec="none"))
    for j, (x, title) in enumerate(zip(pos, headings)):
        ax.text(x, 1.9, title, color="white", ha="left" if j < 2 else "center", va="center", fontsize=7.4)
    y = 2.95
    for res, table in data.items():
        ax.add_patch(Rectangle((0, y-.5), 1, 1.0, color="#DCEBE8", ec="none", zorder=1))
        title = "160 × 120   /   Common evaluation grid" if res == "160x120" else "640 × 480   /   Native references"
        ax.text(.006, y, title, fontsize=7.7, va="center", color="#075B54", weight="bold")
        y += 1
        for i, (method, row) in enumerate(table.iterrows()):
            if i % 2:
                ax.add_patch(Rectangle((0, y-.5), 1, 1, color=TINT, ec="none", zorder=0))
            if i and group(method) != group(table.index[i-1]):
                ax.axhline(y-.5, color=GRID, lw=.62)
            cols = [method, label(method), f"{int(row.steps)//1000}k", f"{int(row.gaussians):,}",
                    f"{row.ate:.3f}", f"{row.rot_rmse:.2f}", f"{row.train_psnr:.2f}", f"{row.psnr:.2f}",
                    f"{row.shared_psnr:.2f}", f"{row.ssim:.3f}", f"{row.lpips:.3f}", f"{row.alpha_mean:.3f}",
                    f"{100*row.alpha_gt_half:.1f}", str(int(row.blank))]
            for j, (x, value) in enumerate(zip(pos, cols)):
                color = GREEN if j == 7 else AMBER if j == 8 else INK
                ax.text(x, y, value, color=color, ha="left" if j < 2 else "center", fontsize=7.2,
                        weight="bold" if j == 7 else "normal", va="center")
            y += 1
    ax.axhline(y-.5, color=INK, lw=.6)
    notes = [
        "P2 fits one Sim(3) per model to all TRAIN centres. Shared PSNR uses the family baseline. TRAIN uses the endpoint cameras.",
        "ATE in metres and rotation RMSE in degrees use P2. Coverage is the percentage of pixels with α > 0.5. Blank counts zero-opacity views.",
        "F = fixed camera. J = jointly optimized camera. E0 uses predicted depth. Native scores use the 640 × 480 re-renders.",
    ]
    for j, line in enumerate(notes):
        ax.text(.003, y+.25+j*1.02, line, color=MUTED, fontsize=7.35, va="center")
    save(fig, dest, "20_ablation")


def main(destination=FIG, preview=False):
    data = load(preview)
    destination.mkdir(exist_ok=True, parents=True)
    common = data["160x120"]
    protocols = "P2 fits one Sim(3) per model on all 210 TRAIN centres. Shared uses a single transform from the family baseline."
    jobs = [
        ("gap", "10_train_val_gap", "Training and validation PSNR", "PSNR (dB)",
         "Gap = TRAIN minus VAL under P2. The same 210 training images and 45 validation images enter every comparison."),
        ("psnr", "11_validation_psnr", "Peak signal-to-noise ratio", "VAL PSNR (dB) ↑", protocols),
        ("ssim", "12_validation_ssim", "Structural similarity", "VAL SSIM ↑", protocols),
        ("lpips", "13_validation_lpips", "Perceptual distance", "VAL LPIPS (VGG) ↓", protocols),
        ("coverage", "14_render_coverage", "Opacity and render coverage", "Mean opacity and pixel coverage (%)",
         "P0 and P2 count blank views out of 45. Low counts P2 views with mean opacity below 0.1, including blank views."),
    ]
    for job in jobs:
        comparison(common, destination, *job)
    ablation(data, destination)
    print("Plotted", {key: len(table) for key, table in data.items()}, "into", destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", type=Path, help="Render available endpoints into a separate preview directory")
    args = parser.parse_args()
    if args.preview and args.preview.resolve() == FIG.resolve():
        parser.error("Choose a separate directory for partial previews")
    with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.linewidth": .55,
                         "axes.edgecolor": "#A8B7C3", "text.color": INK}):
        main(args.preview or FIG, bool(args.preview))
