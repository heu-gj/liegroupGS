"""All frozen Step14D endpoints on the same 45 queries under four scoring conventions."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np
import pandas as pd

from .paths import FIG, R


def main():
    scores = pd.read_csv(R / "history_summary.csv")
    assert (scores.views == 45).all() and (scores.failures == 0).all() and len(scores) == 64
    order = [f"{mode}-{group}{n}" for mode in "FJ" for group in "AB" for n in range(4)]
    protocols = ["P0", "P1", "P2", "P2_shared"]
    ink = "#203244"
    fig, axes = plt.subplots(1, 2, figsize=(7.08, 4.84))
    fig.subplots_adjust(left=.086, right=.994, bottom=.090, top=.886, wspace=.176)
    panels = [
        ("psnr", "A   VAL PSNR (dB) ↑", ["#eef5fa", "#87c0c3", "#07505c"], (9., 22.)),
        ("blank", "B   Blank views out of 45 ↓", ["#f8f7f3", "#f9c997", "#ae3e1b"], (0., 23.)),
    ]
    for ax, (field, title, colors, limits) in zip(axes, panels):
        data = scores.pivot(index="method", columns="protocol", values=field).loc[order, protocols].to_numpy()
        palette = LinearSegmentedColormap.from_list(field, colors)
        norm = Normalize(*limits)
        ax.pcolormesh(np.arange(5), np.arange(17), data, cmap=palette, norm=norm,
                      linewidth=.44, edgecolors="white", antialiased=False)
        for (i, j), value in np.ndenumerate(data):
            label = f"{value:.2f}" if field == "psnr" else str(int(value))
            ax.text(j+.5, i+.5, label, ha="center", va="center", color="white" if norm(value) > .73 else ink,
                    fontsize=7.8, weight="bold" if order[i] == "J-A0" else "normal")
        for pos in (4, 8, 12):
            ax.axhline(pos, color=ink, alpha=.68 if pos == 8 else .32, lw=.95 if pos == 8 else .6)
        ax.set_title(title, fontsize=9.4, color=ink, weight="bold", loc="left", pad=8)
        ax.xaxis.tick_top()
        ax.set_xticks(np.arange(4)+.5, ["P0", "P1", "P2", "P2 shared"])
        ax.set_yticks(np.arange(16)+.5, order)
        ax.tick_params(length=0, labelsize=7.7, pad=3, colors=ink)
        ax.get_yticklabels()[order.index("J-A0")].set_weight("bold")
        ax.invert_yaxis()
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(.018, .045, "P0   Original gauge       P1   First TRAIN path scale       P2   All TRAIN centres, one Sim(3) per model",
             fontsize=7.6, color=ink)
    fig.text(.018, .011, "P2 shared   One Sim(3) per family, from A0 or B0 initialization.   Blank views have zero opacity at every pixel.",
             fontsize=7.6, color=ink)
    for suffix in ("png", "pdf"):
        fig.savefig(FIG / f"08_scoring_protocols.{suffix}", dpi=320, bbox_inches="tight", pad_inches=.055)
    plt.close(fig)


if __name__ == "__main__":
    with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42}):
        main()
