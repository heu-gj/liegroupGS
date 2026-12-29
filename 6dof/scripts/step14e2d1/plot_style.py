"""Common axes, labels and read-only score access for the pose-only experiment."""

from functools import lru_cache
import matplotlib

matplotlib.use("Agg")
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.ticker import MaxNLocator
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .common import R, W, FIG

DARK, SLATE, EDGE, PALE = "#122d42", "#536b7e", "#cfdbe3", "#f0f5f8"
AMBER, PLUM, BLUE, TEAL, RED = "#a86112", "#824d96", "#2066b5", "#007e6b", "#b44a32"
COLORS = {"R0": SLATE, "R1": AMBER, "R2": PLUM, "R3": BLUE, "R4": TEAL, "GT": DARK}
MARKER = dict(zip(COLORS, ["o", "^", "v", "s", "D", "o"]))
MODELS = list(COLORS)[:5]
LEARNED = MODELS[1:]
LAGS = [1, 2, 3, 5, 8, 10]
STEPS = [0, 50, 100, 200, 300, 500, 1000]
LABEL = dict(
    zip(MODELS, ["VGGT", "MLP · A", "DeepLie · A", "MLP · A+B", "DeepLie · A+B"])
)
SCOPE = "Dataset C   /   14 unseen paths in office_2   /   210 poses   /   one fixed global alignment"
WIDTH = 514
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 7.5,
    "mathtext.fontset": "dejavusans",
    "axes.labelsize": 7.4,
    "text.color": DARK,
    "axes.titlecolor": DARK,
    "axes.labelcolor": DARK,
    "axes.edgecolor": EDGE,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "axes.axisbelow": True,
    "axes.formatter.useoffset": False,
    "axes.formatter.limits": (-4, 5),
    "xtick.color": SLATE,
    "ytick.color": SLATE,
    "xtick.major.size": 2.2,
    "ytick.major.size": 2.2,
    "xtick.labelsize": 6.95,
    "ytick.labelsize": 6.95,
    "grid.color": EDGE,
    "grid.linewidth": 0.5,
    "legend.frameon": False,
    "legend.fontsize": 7,
    "pdf.fonttype": 42,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
}


@lru_cache(None)
def csv(name):
    return pd.read_csv(R / (name + ".csv"))


def scores(name="pose_summary", dataset="C", step=1000):
    data = csv(name)
    if "dataset" in data:
        data = data[data.dataset.eq(dataset)]
    if step is not None:
        data = data[data.step.eq(step)]
    return data.copy()


def final(dataset="C", name="pose_summary"):
    return scores(name, dataset).set_index("method", verify_integrity=True).loc[MODELS]


def grid(ax, axis="both", n=4):
    ax.grid(axis=axis)
    if axis != "y":
        ax.xaxis.set_major_locator(MaxNLocator(n, min_n_ticks=2))
    if axis != "x":
        ax.yaxis.set_major_locator(MaxNLocator(n, min_n_ticks=2))


def limits(arr, pad=0.10, zero=False):
    arr = np.asarray(arr)
    lo, hi = np.nanmin(arr), np.nanmax(arr)
    if zero:
        lo, hi = min(0, lo), max(0, hi)
    pad = max(1e-5, hi - lo) * pad
    return lo - pad, hi + pad


def model_line(ax, x, y, m, **kw):
    opts = dict(
        c=COLORS[m],
        marker=MARKER[m],
        ms=3.4,
        lw=1.1,
        mew=0.65,
        ls="--" if m in ("R1", "R2") else "-",
    )
    ax.plot(x, y, **{**opts, **kw})


def stripe(ax, n):
    for i in range(0, n, 2):
        ax.axhspan(i - 0.5, i + 0.5, color=PALE, zorder=-2, lw=0)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)


class Page:
    """Layout in typographic points. Export vector PDF and 300 dpi PNG."""

    def __init__(self, h, title, detail, scope=SCOPE):
        self.h = h
        self.fig = plt.figure(figsize=(WIDTH / 72, h / 72), dpi=110)
        self.bg = self.axis(0, 0, WIDTH, h)
        self.bg.set(xlim=(0, WIDTH), ylim=(h, 0))
        self.bg.set_axis_off()
        self.text(12, 13, title, 10.3, bold=True)
        self.text(12, 26, detail, 7.45, SLATE)
        self.line(12, 36, WIDTH - 12, 36)
        self.line(12, h - 19, WIDTH - 12, h - 19)
        self.text(12, h - 9, "Step14E-2D-1    /    " + scope, 6.85, SLATE)

    def axis(self, x, y, w, h):
        return self.fig.add_axes(
            [x / WIDTH, 1 - (y + h) / self.h, w / WIDTH, h / self.h]
        )

    def text(self, x, y, label, size=7.5, c=DARK, ha="left", bold=False, **kw):
        return self.bg.text(
            x,
            y,
            label,
            fontsize=size,
            color=c,
            ha=ha,
            va="center",
            fontweight="semibold" if bold else "normal",
            zorder=6,
            linespacing=1.28,
            **kw,
        )

    def note(self, label, bottom=30):
        self.text(12, self.h - bottom, label, 7, SLATE)

    def line(self, x, y, u, v, c=EDGE, lw=0.65, **kw):
        self.bg.plot([x, u], [y, v], c=c, lw=lw, **kw)

    def arrow(self, x, y, u, v, c=SLATE):
        self.bg.annotate(
            "",
            (u, v),
            (x, y),
            arrowprops=dict(
                arrowstyle="-|>",
                lw=0.9,
                color=c,
                shrinkA=0,
                shrinkB=0,
                mutation_scale=7,
            ),
        )

    def fill(self, x, y, w, h, c=PALE):
        self.bg.add_patch(Rectangle((x, y), w, h, lw=0, fc=c, zorder=-1))

    def box(self, x, y, w, h, title, body, c=SLATE, fill=PALE):
        self.bg.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0,rounding_size=2.8",
                fc=fill,
                ec=c,
                lw=0.65,
            )
        )
        self.text(x + w / 2, y + 10, title, 8, c, "center", True)
        self.text(x + w / 2, y + (h + 17) / 2, body, 7.3, DARK, "center")

    def key(self, y, methods=MODELS, labels=None):
        labels = labels or LABEL
        for k, m in enumerate(methods):
            x = 15 + (WIDTH - 30) * k / len(methods)
            model_line(self.bg, [x, x + 6, x + 12], [y] * 3, m, markevery=[1])
            self.text(x + 17, y, m + "  " + labels[m], 7.05)

    def save(self, stem):
        FIG.mkdir(exist_ok=True, parents=True)
        self.fig.canvas.draw()
        box = self.fig.get_tightbbox(self.fig.canvas.get_renderer())
        w, h = self.fig.get_size_inches()
        if box.x0 < -0.01 or box.y0 < -0.01 or box.x1 > w + 0.01 or box.y1 > h + 0.01:
            raise ValueError((stem, box.bounds, (w, h)))
        for ext in ("png", "pdf"):
            self.fig.savefig(
                FIG / f"{stem}.{ext}",
                dpi=300,
                metadata={"CreationDate": None} if ext == "pdf" else {},
            )
        plt.close(self.fig)
        print(stem, flush=True)
