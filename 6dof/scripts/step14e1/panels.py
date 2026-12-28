"""Figures 16–19. Frozen view-by-view comparisons for office_2, never used by training."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd
from PIL import Image

from .paths import FIG, R, W, read, sha, split, write

INK, MUTED, BLUE, GREEN, AMBER = "#203244", "#50667A", "#22669E", "#007B72", "#B64B2B"
LOW, HIGH = "160x120", "640x480"
RESOLUTION = ("E2-F", "E5a-F", "E5b-F")
CAPACITY = ("E5b-F", "E5c-F", "E5d-F", "E5e-F")
COMPARISON = (("J-A0", "P0"), ("J-A0", "P2"), ("E0-F", "P2"), ("E2-F", "P2"), ("E3c-F", "P2"),
              ("E4-F", "P2"), ("E5e-F", "P2"))
SELECTION = (
    "At 160x120, take the lowest-PSNR J-A0 P0 blank on each track. If none is blank, take the "
    "highest-PSNR view of that track. Exclude these three examples and select the remaining E2-F P2 "
    "minimum, nearest median and maximum PSNR. Break ties by increasing frame ID. Figures 16–17 use "
    "the within-track median E2-F P2 PSNR, one view from each track. Selection is for display only."
)


def prefix(method):
    return "history_" + method if method[0] in "JF" else method


def scores(method, protocol, res):
    data = pd.read_csv(R / f"{prefix(method)}_frames.csv")
    subset = data[(data.protocol == protocol) & (data.split == "val") & (data.resolution == res)]
    assert len(subset) == 45 and subset.status.eq("ok").all() and subset.method.eq(method).all()
    return subset.set_index("frame", verify_integrity=True).sort_index()


def best(t, field, highest):
    v = t[field]
    return int(v.idxmax() if highest else v.idxmin())


def select(p0, p2):
    def record(idx, why, tag):
        return dict(frame=idx, trajectory=p0.loc[idx, "trajectory"], reason=why, tag=tag,
                    legacy_blank=bool(p0.loc[idx, "blank"]), legacy_psnr=p0.loc[idx, "psnr"],
                    global_psnr=p2.loc[idx, "psnr"])

    tracked, typical = [], []
    for track, t in p0.groupby("trajectory"):
        blanks = t[t.blank]
        if len(blanks):
            tracked.append(record(best(blanks, "psnr", False), "P0 lowest PSNR among blanks", "Blank"))
        else:
            tracked.append(record(best(t, "psnr", True), "P0 highest PSNR on track", "High"))
        contemporary = p2.loc[t.index].psnr
        idx = int((contemporary - contemporary.median()).abs().idxmin())
        typical.append(record(idx, "P2 median within track", "Median"))
    remaining = p2.drop([item["frame"] for item in tracked])
    for why, label in (("min", "Low"), ("median", "Median"), ("max", "High")):
        target = getattr(remaining.psnr, why)()
        idx = int((remaining.psnr - target).abs().idxmin())
        tracked.append(record(idx, "P2 " + why + " among remaining views", label))
    assert len({item["frame"] for item in tracked}) == 6 and len(typical) == 3
    return tracked, typical


def archive(ids, res):
    if res == HIGH:
        path = W / "highres_val.npz"
        assert sha(path) == read(R / "highres_capture.json")["output"]["val"]["sha256"]
        with np.load(path, allow_pickle=False) as z:
            np.testing.assert_array_equal(z["ids"], ids)
            return (z["rgb"].astype(np.float32) / 255).astype(np.float16)
    root = Path(split()["root"])
    images = []
    for idx in ids:
        with Image.open(root / f"rgb/{idx:06d}.png") as im:
            images.append(np.asarray(im.convert("RGB")))
    return np.stack(images).astype(np.float32) / 255


class Collection:
    """Validate gauges, images and index order; keep only the images used in the paper."""

    def __init__(self, comparison=COMPARISON, both=RESOLUTION + CAPACITY[1:]):
        self.rows, self.refs, self.pred, self.stats, self.manifest = [], {}, {}, {}, []
        groups = sorted(split()["split"]["val"].items())
        self.ids = np.concatenate([v for _, v in groups])
        self.tracks = np.concatenate([[k] * len(v) for k, v in groups])
        self.examples, self.typical = select(scores(*comparison[0], LOW), scores(*comparison[3], LOW))
        self.keep = {item["frame"] for item in self.examples + self.typical}
        for res in (LOW, HIGH):
            methods = list(dict.fromkeys((list(comparison) if res == LOW else []) + [(n, "P2") for n in both]))
            if not methods:
                continue
            ref = archive(self.ids, res)
            for i, frame in enumerate(self.ids):
                if frame in self.keep:
                    self.refs[res, frame] = ref[i].astype(np.float32)
            for method, mode in methods:
                self.load(method, mode, res, ref)
        self.table = pd.concat(self.rows, ignore_index=True)

    def load(self, method, protocol, res, ref):
        part = prefix(method)
        meta = read(R / f"{part}_audit.json")
        info = meta["renders"][res]
        path = W / f"{part}_val_{res}.npz"
        assert meta["frozen"] and not meta["failures"] and sha(path) == info["sha256"]
        data = scores(method, protocol, res)
        np.testing.assert_array_equal(data.index, self.ids)
        np.testing.assert_array_equal(data.trajectory, self.tracks)
        with np.load(path, allow_pickle=False) as z:
            np.testing.assert_array_equal(z["ids"], self.ids)
            np.testing.assert_array_equal(z["GT"], ref)
            renders = z[protocol]
        assert renders.shape == ref.shape and renders.min() >= 0 and renders.max() <= 1
        mae, gap = [], []
        for i, frame in enumerate(self.ids):
            img = renders[i].astype(np.float32)
            diff = img - ref[i].astype(np.float32)
            mae.append(float(np.abs(diff).mean()))
            peak = -10 * np.log10(max(1e-8, np.mean(diff**2)))
            gap.append(float(abs(peak - data.loc[frame, "psnr"])))
            if frame in self.keep:
                self.pred[method, protocol, res, frame] = img
        # Native visualization archives use FP16. All printed PSNRs come from the original FP32 evaluator.
        if max(gap) > (0.1 if res == HIGH else 0.0002):
            raise RuntimeError(f"{part} {protocol} {res} disagrees with its score ledger by {max(gap)} dB")
        data["display_mae"] = mae
        self.rows.append(data.reset_index())
        self.stats[method, protocol, res] = data
        self.manifest.append(dict(method=method, protocol=protocol, resolution=res, archive=path.name,
                                  sha256=info["sha256"], dtype=str(renders.dtype), views=len(data),
                                  max_recomputed_psnr_difference_db=max(gap),
                                  scores_sha256=sha(R / f"{part}_frames.csv")))


class Page:
    """Typeset each raster at 4:3 and keep numerical annotations outside the image."""

    width = 7.15

    def __init__(self, height, heading, note):
        self.height = height
        self.fig = plt.figure(figsize=(self.width, height), facecolor="white")
        self.label(0.02, 0.12, heading, 10.8, bold=True)
        self.label(0.02, 0.335, note, 7.8, MUTED)

    def label(self, x, y, txt, size=7.2, color=INK, bold=False, align="left"):
        self.fig.text(x / self.width, 1 - y / self.height, txt, ha=align, va="center",
                      fontsize=size, color=color, weight="bold" if bold else "normal")

    def axis(self, x, y, w, h):
        return self.fig.add_axes([x / self.width, 1 - (y + h) / self.height, w / self.width, h / self.height])

    def image(self, x, y, width, image, caption=None, error=False, color=MUTED):
        ax = self.axis(x, y, width, width * 0.75)
        ax.set_axis_off()
        ax.imshow(image, vmin=0, vmax=1, cmap="magma" if error else None, interpolation="nearest")
        if caption:
            self.label(x + width / 2, y + width * 0.75 + 0.077, caption, 7.0, color, align="center")

    def save(self, stem):
        for suffix in ("png", "pdf"):
            self.fig.savefig(FIG / f"{stem}.{suffix}", dpi=460 if stem[:2] in ("16", "17") else 320,
                             pad_inches=0.05, bbox_inches="tight")
        plt.close(self.fig)


def view(item):
    return f"T{int(item['trajectory'].split('_')[1]):02} · {item['frame']:03}"


def compare(bank, error=False, comparison=COMPARISON):
    title = "Absolute RGB error by held-out view" if error else "Reconstruction of the same held-out views"
    note = "Mean absolute channel error per pixel. Values below tiles are image means." if error else (
        "VAL frames at 160 × 120. Values below tiles are PSNR in dB. An asterisk marks an entirely blank render.")
    page = Page(8.78, title, note)
    w, dx, x0 = 1.01, 1.046, 0.83
    y0, dy = 0.965, 0.942
    for i, (txt, color) in enumerate((("J-A0  /  P0    ·    One per trajectory", AMBER),
                                      ("E2-F  /  P2    ·    Across remaining views", GREEN))):
        page.label(x0 + i * 3 * dx + dx + w / 2, 0.535, txt, 7.6, color, True, "center")
    for col, item in enumerate(bank.examples):
        x = x0 + dx * col
        mid = x + w / 2
        frame = item["frame"]
        page.label(mid, 0.716, view(item), 7.6, bold=True, align="center")
        page.label(mid, 0.858, item["tag"], 7, AMBER if col < 3 else GREEN, align="center")
        reference = bank.refs[LOW, frame]
        page.image(x, y0, w, reference)
        if col == 0:
            page.label(0.015, y0 + 0.36, "Reference", 7.7, bold=True)
        for j, (method, mode) in enumerate(comparison):
            y = y0 + 0.808 + dy * j
            row = bank.stats[method, mode, LOW].loc[frame]
            image = bank.pred[method, mode, LOW, frame]
            if error:
                image = np.abs(reference - image).mean(axis=-1)
                caption = f"{row.display_mae:.3f}"
            else:
                caption = f"{row.psnr:.2f}" + (" *" if row.blank else "")
            page.image(x, y, w, image, caption, error, AMBER if row.blank else INK)
            if col == 0:
                page.label(0.015, y + 0.31, method, 8.4, bold=True)
                page.label(0.015, y + 0.48, mode, 7.7, AMBER if mode == "P0" else BLUE)
    bottom = y0 + 0.808 + dy * len(comparison)
    if error:
        bar = page.fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap="magma"),
                                cax=page.axis(2.37, bottom + 0.035, 4.70, 0.078), orientation="horizontal")
        bar.ax.tick_params(labelsize=7, colors=INK, pad=1.5, length=2.5)
        bar.outline.set_visible(False)
        page.label(0.015, bottom + 0.10, "Absolute error  /  RGB in [0, 1]", 7.5, bold=True)
    else:
        page.label(0.015, bottom + 0.09,
                   "P0 uses the historical gauge. P2 maps each frozen model using all 210 TRAIN centres.", 7.6)
    page.save("19_error" if error else "18_rgb")


def resolution(bank):
    page = Page(8.82, "Input resolution and training resolution",
                "P2 evaluation. Each path contributes its median E2-F view at 160 × 120. RGB in [0, 1].")
    w, dx, x0 = 1.47, 1.522, 1.065
    for col, (method, sizes) in enumerate((("Reference", "Evaluation grid"), ("E2-F", "160 → 160"),
                                            ("E5a-F", "640 → 160"), ("E5b-F", "640 → 640"))):
        x = x0 + dx * col + w / 2
        page.label(x, 0.57, method, 8.4, INK, True, "center")
        page.label(x, 0.73, sizes, 7.9, MUTED, align="center")
    page.label(0.015, 0.57, "Width (px)", 7.6, bold=True)
    page.label(0.015, 0.73, "Input → fit", 7.5, MUTED)
    y = 0.87
    for item in bank.typical:
        for res in (LOW, HIGH):
            frame = item["frame"]
            page.label(0.015, y + 0.36, view(item), 7.6, bold=True)
            page.label(0.015, y + 0.535, res.replace("x", " × "), 7.7, BLUE if res == LOW else GREEN)
            page.label(0.015, y + 0.71, "PSNR (dB)", 7.0, MUTED)
            page.image(x0, y, w, bank.refs[res, frame])
            for col, method in enumerate(RESOLUTION, 1):
                row = bank.stats[method, "P2", res].loc[frame]
                page.image(x0 + dx * col, y, w, bank.pred[method, "P2", res, frame], f"{row.psnr:.2f}")
            y += w * 0.75 + (0.164 if res == LOW else 0.245)
    page.save("16_resolution")


def capacity(bank):
    page = Page(5.9, "Gaussian density, view-dependent color and training duration",
                "Native 640 × 480 VAL renders. Tile PSNR in dB. Each summary row averages all 45 P2 views.")
    w, dx, x0 = 1.182, 1.223, 1.035
    for col, (method, caption) in enumerate((("Reference", "RGB"), ("E5b-F", "Fixed count"), ("E5c-F", "Adaptive"),
                                             ("E5d-F", "+ SH 1–3"), ("E5e-F", "+ 7k steps"))):
        x = x0 + dx * col + w / 2
        page.label(x, 0.56, method, 8.3, INK, True, "center")
        page.label(x, 0.735, caption, 7.5, MUTED, align="center")
    y = 0.87
    for item in bank.typical:
        frame = item["frame"]
        page.label(0.015, y + 0.44, view(item), 7.7, bold=True)
        page.image(x0, y, w, bank.refs[HIGH, frame])
        for col, method in enumerate(CAPACITY, 1):
            row = bank.stats[method, "P2", HIGH].loc[frame]
            page.image(x0 + dx * col, y, w, bank.pred[method, "P2", HIGH, frame], f"{row.psnr:.2f}")
        y += w * 0.75 + 0.198
    cols = [x0 + i * dx + w / 2 for i in range(1, 5)]
    labels = ("Configuration", "Final Gaussian count", "Training steps",
              "PSNR at 160 × 120 (dB)", "PSNR at 640 × 480 (dB)")
    values = []
    for method in CAPACITY:
        fit = read(R / f"{method}_fit.json")
        values.append([method, f"{fit['gaussians']:,}", f"{fit['steps']:,}",
                       *[f"{bank.stats[method, 'P2', res].psnr.mean():.2f}" for res in (LOW, HIGH)]])
    for row, title in enumerate(labels):
        color = {3: BLUE, 4: GREEN}.get(row, INK)
        page.label(0.015, y + 0.244 * row + 0.085, title, 7.8, color, row == 0)
        for x, vv in zip(cols, values):
            page.label(x, y + 0.244 * row + 0.085, vv[row], 7.8, color, row == 0, "center")
    page.label(0.015, y + 1.31, "Same 24,000 initial Gaussians. E5e-F extends E5d-F with position LR decay.",
               7.45, MUTED)
    page.save("17_capacity")


def main():
    bank = Collection()
    resolution(bank)
    capacity(bank)
    compare(bank)
    compare(bank, error=True)
    selection = pd.concat([pd.DataFrame(seq).assign(figures=scope) for scope, seq in
                           (("16-17", bank.typical), ("18-19", bank.examples))])
    selection.to_csv(R / "panels_examples.csv", index=False)
    bank.table.to_csv(R / "panels_frames.csv", index=False)
    write(R / "panels_manifest.json", dict(selection=SELECTION, use="Frozen diagnostic display only",
          RGB=[0, 1], error="Mean absolute RGB channel error at each pixel on a common linear [0, 1] scale.",
          mean_scores="All 45 including blank images. Display arrays are FP16 at 640x480 and FP32 at 160x120.",
          sources=bank.manifest, files={p.name: sha(p) for p in sorted(FIG.glob("1[6-9]_*.*"))}))
    print(selection.to_string(index=False))


if __name__ == "__main__":
    with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42}):
        main()
