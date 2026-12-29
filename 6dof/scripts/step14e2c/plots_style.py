"""Shared publication axes, vector labels and reader for the Step14E-2C plates."""

from pathlib import Path
from functools import lru_cache
import json
import matplotlib

matplotlib.use("Agg")
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.ticker import MaxNLocator, FuncFormatter
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results/step14E2C"
FIG = ROOT / "figures/step14E2C"
E2 = ROOT / "results/step14E2"
E1 = ROOT / "results/step14E1"
INK, GRAY, GRID, PALE = "#172c40", "#516679", "#c5d2dc", "#f1f5f8"
TEAL, BLUE, AMBER, RED, PLUM = "#007f70", "#2467ba", "#ad6a12", "#b9442d", "#8d4c9c"
LT, LB, LA, LR = "#e4f3ef", "#e9f2fc", "#fbf1de", "#faeae7"
DARK = "#17475a"
WIDTH = 514
LAGS = [1, 2, 3, 5, 8, 10]
HISTORY = ["A0", "A1", "S5"]
PAIR = ["F2", "F3"]
COLORS = [TEAL, BLUE, AMBER, PLUM, RED, GRAY, DARK]
MARKS = ["D", "s", "^", "v", "P", "o", "X"]
OOF = "14-fold leave-one-trajectory-out   /   alignment fitted on training paths"
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 7.5,
    "mathtext.fontset": "dejavusans",
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.titlecolor": INK,
    "axes.titleweight": "semibold",
    "axes.labelsize": 7.5,
    "axes.titlesize": 8.2,
    "axes.edgecolor": GRID,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "axes.formatter.useoffset": False,
    "axes.axisbelow": True,
    "xtick.color": GRAY,
    "ytick.color": GRAY,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "xtick.major.size": 2.2,
    "ytick.major.size": 2.2,
    "grid.color": GRID,
    "grid.alpha": 0.8,
    "grid.linewidth": 0.45,
    "legend.frameon": False,
    "legend.fontsize": 7,
    "pdf.fonttype": 42,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
    "pdf.compression": 6,
}


def jsonfile(path):
    return json.loads(path.read_text())


@lru_cache(None)
def frame(name):
    return pd.read_csv(R / f"{name}.csv")


def data(table="summary", phase="oof", domain="high", protocol="fold_train", step=1000):
    """Keep baselines in their own protocol. Never substitute training fits for OOF."""
    x = frame("pose_" + table)
    mask = (x.phase == phase) & (x.domain == domain)
    if "protocol" in x:
        mask &= x.protocol == protocol
    if step is not None:
        mask &= (x.step == step) | x.method.isin(HISTORY)
    x = x.loc[mask].copy()
    if x.empty:
        raise ValueError((table, phase, domain, protocol, step))
    if table == "summary":
        return x.set_index("method", verify_integrity=True)
    return x


def view(key, method, phase="oof", domain="high", protocol="fold_train", step=1000):
    x = data(key, phase, domain, protocol, step)
    x = x[x.method == method]
    return (
        x.sort_values("frame" if key == "frames" else "trajectory")
        if key in ("frames", "trajectory")
        else x
    )


def fstr(x, _=None):
    return f"{x:.5g}".replace("-", "−")


def grid(ax, axis="both", n=4, trim=True):
    for dim, axis_obj in zip(("x", "y"), (ax.xaxis, ax.yaxis)):
        if axis in (dim, "both"):
            axis_obj.set_major_locator(MaxNLocator(n, min_n_ticks=2))
            if trim:
                axis_obj.set_major_formatter(FuncFormatter(fstr))
    ax.grid(axis=axis)


def extent(x, margin=0.13, minimum=1e-6, zero=False):
    low, high = np.nanmin(x), np.nanmax(x)
    if zero:
        low, high = min(low, 0), max(high, 0)
    pad = max(high - low, minimum) * margin
    return low - pad, high + pad


def reference(ax, x=0):
    ax.axvline(x, color=INK, lw=0.8, ls=(0, (2, 2)), alpha=0.8, zorder=1)


def style(model):
    return dict(
        A0=(GRAY, "o", "-"),
        A1=(RED, "P", ":"),
        A2=(AMBER, "^", "--"),
        A3=(BLUE, "s", "--"),
        A4=(AMBER, "^", "-"),
        C2=(PLUM, "v", "-"),
        S5=(PLUM, "v", ":"),
        F1=(AMBER, "^", "--"),
        F2=(BLUE, "s", "--"),
        F3=(TEAL, "D", "-"),
        GT=(INK, "o", ":"),
    ).get(model, (DARK, "D", "-"))


def draw_line(ax, x, y, model, **kwargs):
    c, m, ls = style(model)
    defaults = dict(marker=m, ms=3, mew=0.6, c=c, lw=1.2, ls=ls, alpha=0.96)
    ax.plot(x, y, **{**defaults, **kwargs})


def method_key(p, y, items):
    anchors = np.linspace(17, WIDTH - 17, len(items), endpoint=False)
    for x, (m, label) in zip(anchors, items):
        draw_line(p.bg, [x, x + 7, x + 14], [y] * 3, m, markevery=[1], ms=3.4)
        p.text(x + 19, y, label, 7.15)


def stripe(ax, rows=1):
    for i in range(0, rows, 2):
        ax.axhspan(i - 0.5, i + 0.5, color=PALE, zorder=-1, lw=0)


def row_axes(p, rows, left=138, y=75, height=17, columns=3, gap=20, right=20):
    width = (WIDTH - left - right - gap * (columns - 1)) / columns
    axes = []
    for i in range(columns):
        ax = p.ax(left + i * (width + gap), y, width, rows * height)
        ax.set_ylim(rows - 0.5, -0.5)
        ax.set_yticks([])
        stripe(ax, rows)
        ax.spines["left"].set_visible(False)
        grid(ax, "x", 3)
        axes.append(ax)
    return axes


class Plate:
    """Page geometry is measured in printer points with a top-left origin."""

    def __init__(self, height, title, subtitle, scope="TRAIN camera geometry"):
        self.h = height
        self.fig = plt.figure(figsize=(WIDTH / 72, height / 72), dpi=108)
        self.bg = self.ax(0, 0, WIDTH, height)
        self.bg.set(xlim=(0, WIDTH), ylim=(height, 0))
        self.bg.set_axis_off()
        self.text(12, 13, title, 10.25, strong=True)
        self.text(12, 26, subtitle, 7.45, color=GRAY)
        self.line(12, 36, WIDTH - 12, 36)
        self.line(12, height - 20, WIDTH - 12, height - 20)
        self.text(
            12,
            height - 10,
            f"Replica office_2    /    seed 401    /    {scope}    /    exploratory study",
            6.9,
            color=GRAY,
        )

    def ax(self, x, y, w, h):
        return self.fig.add_axes(
            [x / WIDTH, 1 - (y + h) / self.h, w / WIDTH, h / self.h]
        )

    def text(self, x, y, s, size=7.5, color=INK, align="left", strong=False, **kwargs):
        return self.bg.text(
            x,
            y,
            s,
            fontsize=size,
            color=color,
            fontweight="semibold" if strong else "normal",
            ha=align,
            va="center",
            linespacing=1.3,
            zorder=5,
            **kwargs,
        )

    def line(self, x, y, x2, y2, color=GRID, lw=0.6, **kwargs):
        self.bg.plot([x, x2], [y, y2], color=color, lw=lw, **kwargs)

    def arrow(self, x, y, x2, y2, color=GRAY):
        self.bg.annotate(
            "",
            (x2, y2),
            (x, y),
            arrowprops=dict(
                arrowstyle="-|>",
                lw=0.9,
                color=color,
                shrinkA=0,
                shrinkB=0,
                mutation_scale=7.3,
            ),
        )

    def panel(self, x, y, w, h, fill, edge="none", radius=0, lw=0.6):
        shape = (
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle=f"round,pad=0,rounding_size={radius}",
                lw=lw,
                ec=edge,
                fc=fill,
                zorder=0,
            )
            if radius
            else Rectangle((x, y), w, h, lw=lw, ec=edge, fc=fill, zorder=0)
        )
        self.bg.add_patch(shape)

    def box(self, x, y, w, h, title, detail, color=GRAY, fill=PALE, body=7.45):
        self.panel(x, y, w, h, fill, color, 2.8)
        self.text(x + w / 2, y + 11, title, 7.95, color, "center", True)
        self.text(x + w / 2, y + (h + 16) / 2, detail, body, align="center")

    def note(self, txt, bottom=31):
        self.text(12, self.h - bottom, txt, 7.0, GRAY)

    def save(self, name):
        self.fig.canvas.draw()
        box = self.fig.get_tightbbox(self.fig.canvas.get_renderer())
        w, h = self.fig.get_size_inches()
        if (
            box.xmin < -0.01
            or box.ymin < -0.01
            or box.xmax > w + 0.01
            or box.ymax > h + 0.01
        ):
            raise ValueError((name, box.bounds, (w, h)))
        FIG.mkdir(exist_ok=True, parents=True)
        for ext in ("pdf", "png"):
            metadata = {"CreationDate": None} if ext == "pdf" else {}
            self.fig.savefig(FIG / f"{name}.{ext}", dpi=300, metadata=metadata)
        plt.close(self.fig)
        print(name, flush=True)
