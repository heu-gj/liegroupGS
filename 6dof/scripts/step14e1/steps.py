"""Post-freeze P2 checkpoint diagnostics. The trainer and selector have no access to this module."""

import argparse
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.lines import Line2D

from step14a.assets import require
from .evaluate import _images, _means, _metric, _reference, _trajectories, frozen_renderer
from .paths import DR, FIG, R, W, read, sha, write
from .sim3 import fit


def registry(smoke):
    """Only visit snapshots whose full training reports already exist. D and E share a single SH run."""
    experiments = sorted(R.glob("*_fit.json")) if not smoke else [R / "E0-F_fit.json"]
    records = {entry["method"]: entry for entry in (read(path) for path in experiments)}
    if not smoke:
        require({"E0-F", "E2-F", "E2-J", "E5d-F", "E5e-F"} <= set(records), "Incomplete final ledger")
    samples = []
    for method, run in records.items():
        require(sha(W / run["checkpoint"]) == run["checkpoint_sha"], f"Endpoint drift at {method}")
        if method == "E5e-F":
            require(set(run["snapshots"]) >= {"5000", "10000"}, "Missing long-run snapshots")
            # The 600/1500/3000 prefix is owned by E5d-F; the 5000-step checkpoint retains that run ID.
            for step in ("600", "1500", "3000"):
                require(run["snapshots"][step] == records["E5d-F"]["snapshots"][step], "Changed SH prefix")
        else:
            require(set(run["snapshots"]) >= {"600", "1500", "3000"}, f"Missing snapshots {method}")
        for key, info in sorted(run["snapshots"].items(), key=lambda x: int(x[0])):
            step = int(key)
            if step in (3000, 10000) or (method == "E5e-F" and step < 3000):
                continue
            label = "E5d-F" if method == "E5e-F" else method
            samples.append((label, step, info))
    require(len({info["path"] for _, _, info in samples}) == len(samples), "Duplicated intermediate weights")
    return records, samples


def terminal_rows(records):
    """Reuse the trusted 45-frame P2 endpoint means. Exclude high-resolution scores."""
    keys = ["views", "failures", "psnr", "ssim", "lpips", "alpha_mean", "alpha_gt_half", "render_ms",
            "blank", "low", "nonempty_fraction", "covered_fraction"]
    output = []
    for method, run in records.items():
        scores = pd.read_csv(R / f"{method}_summary.csv")
        row = scores.loc[(scores.protocol == "P2") & (scores.resolution == "160x120")]
        require(len(row) == 1 and row.iloc[0].views == 45, f"Incomplete terminal P2 row {method}")
        values = row.iloc[0]
        output.append(dict(method=method, step=run["steps"], kind="terminal", gaussians=run["gaussians"],
                           train_seconds=run["train_seconds"], checkpoint_sha=run["checkpoint_sha"],
                           **{key: values[key] for key in keys}))
    return output


@torch.no_grad()
def score(smoke):
    prefix = "steps_smoke" if smoke else "steps"
    if any((R / f"{prefix}_{key}.csv").exists() for key in ("frames", "trajectory", "summary")):
        raise FileExistsError(f"{prefix} has already been evaluated")
    records, samples = registry(smoke)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    _, _, gt, query, k, images, meta = _reference()
    metric, weights = _metric()
    all_rows, trajectories, transforms, summary = [], [], {}, []
    for method, step, info in samples:
        path = W / info["path"]
        try:
            require(sha(path) == info["sha256"], f"Snapshot changed {path.name}")
            state = torch.load(path, map_location="cuda", weights_only=True)
            require(state["run"] == method and state["step"] == step, f"Identity mismatch {path.name}")
            endpoint = state["c2w"].cpu().numpy()
            require(endpoint.shape == (210, 4, 4), "Expected 210 TRAIN endpoints")
            mapping = fit(endpoint[:, :3, 3], gt[:, :3, 3])
            transforms[path.name] = mapping.as_dict()
            q = mapping.inverse().poses(query)
            rows = _images(frozen_renderer(state), metric, q, k, images["val"], meta["val"],
                           "val", "P2", method, None)
            require(sha(path) == info["sha256"], f"Snapshot changed while scoring {path.name}")
        except Exception as exc:
            rows = [dict(method=method, resolution="160x120", protocol="P2", split="val", **row,
                         status="failed", error=repr(exc)) for row in meta["val"]]
        for row in rows:
            row["step"] = step
        all_rows.extend(rows)
        trajectories.extend(dict(step=step, **row) for row in _trajectories(rows))
        summary.append(dict(method=method, step=step, kind="intermediate", gaussians=info["gaussians"],
                            train_seconds=info["duration_s"], checkpoint_sha=info["sha256"], **_means(rows)))
        print(method, step, "PSNR", summary[-1].get("psnr"), "failures", summary[-1]["failures"], flush=True)
    require(len(all_rows) == len(samples) * 45, "Missing validation frames")
    pd.DataFrame(all_rows).to_csv(R / f"{prefix}_frames.csv", index=False, mode="x")
    pd.DataFrame(trajectories).to_csv(R / f"{prefix}_trajectory.csv", index=False, mode="x")
    failures = [row for row in all_rows if row["status"] != "ok"]
    if not smoke:
        summary.extend(terminal_rows(records))
    pd.DataFrame(summary).sort_values(["method", "step"]).to_csv(R / f"{prefix}_summary.csv", index=False, mode="x")
    write(R / f"{prefix}_audit.json", dict(
        smoke=smoke, protocol="P2", size=[160, 120], alignment="each frozen snapshot, all TRAIN centres",
        intermediate_count=len(samples), frames=len(all_rows), failures=failures, metric=weights,
        model_to_gt=transforms, gpu=torch.cuda.get_device_name(), duration_s=time.perf_counter() - start,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20, selection="None. All terminal scores retained.",
        continuation="E5e-F extends E5d-F. Shared prefix counted once. Step 5000 carries the E5d-F run ID.",
    ))
    require(not failures, f"See {prefix}_frames.csv for retained failures")


def series():
    """Return non-overlapping 100-update means so all groups use the same estimator."""
    historical = pd.read_csv(DR / "training_curves.csv")
    tracks = {key: data for key, data in historical.groupby("method")}
    require(len(tracks) == 16, "Incomplete Step14D curves")
    records, _ = registry(False)
    for key in records:
        traces = pd.read_csv(R / f"{key}_curve.csv")
        require(len(traces) == records[key]["steps"], f"Missing updates {key}")
        tracks[key] = traces
    np.testing.assert_array_equal(tracks["E5d-F"].loss, tracks["E5e-F"].loss.iloc[:3000])
    result = {}
    for key, data in tracks.items():
        np.testing.assert_array_equal(data.step, np.arange(1, len(data) + 1))
        require(np.isfinite(data.loss).all(), f"Nonfinite loss {key}")
        averages = data.groupby((data.step - 1) // 100, as_index=False).agg(step=("step", "max"), loss=("loss", "mean"))
        result[key] = averages
    return result


COLORS = ["#22669E", "#B64B2B", "#007B72", "#865E9C", "#A26724", "#4A526C"]
INK = "#203244"


def paired(ax, heading, curves, groups):
    legend = []
    for index, (label, fixed, joint) in enumerate(groups):
        color = COLORS[index % len(COLORS)]
        visible = False
        for run, style in ((fixed, "-"), (joint, (0, (3, 2)))):
            if run not in curves:
                continue
            trace = curves[run]
            ax.plot(trace.step, trace.loss, color=color, lw=1.25, linestyle=style)
            visible = True
        if visible:
            legend.append(Line2D([0], [0], color=color, lw=1.7, label=label))
    ax.legend(handles=legend, frameon=False, fontsize=7, ncol=2, loc="upper right", handlelength=1,
              columnspacing=.85, handletextpad=.45)
    ax.set_title(heading, loc="left", color=INK, weight="bold", pad=4)
    ax.set_ylabel("TRAIN loss")
    ax.set_xticks([0, 1000, 2000, 3000], ["0", "1k", "2k", "3k"])
    ax.set_xlim(0, 3060)


def plot():
    curves = series()
    fig, axes = plt.subplots(4, 2, figsize=(7.1, 7.4), layout="constrained")
    for letter, ax, family in zip("AB", axes[0], "AB"):
        groups = [(f"{family}{i}", f"F-{family}{i}", f"J-{family}{i}") for i in range(4)]
        paired(ax, f"{letter}   Step14D  /  family {family}", curves, groups)

    def pairs(names):
        return [(name, f"{name}-F", f"{name}-J") for name in names]

    paired(axes[1, 0], "C   Camera and scale controls", curves, pairs(["E0", "Oracle", "E1n"]))
    paired(axes[1, 1], "D   Joint inference and intrinsics", curves, pairs(["E2", "E3b", "E3c"]))
    names = sorted({x.split("-")[0] for x in curves if x.startswith("E4")})
    paired(axes[2, 0], "E   Visual refinement", curves, pairs(["E2"] + names))
    paired(axes[2, 1], "F   Resolution and capacity", curves, pairs(["E5a", "E5b", "E5c", "E5d"]))
    long = curves["E5e-F"]
    ax = axes[3, 0]
    ax.plot(long.step, long.loss, color=COLORS[3], lw=1.2)
    ax.set_title("G   E5d to E5e  /  continued fit", loc="left", weight="bold", color=INK, pad=4)
    ax.set_ylabel("TRAIN loss")
    ax = axes[3, 1]
    for key, color in [("E5c-F", COLORS[2]), ("E5e-F", COLORS[3])]:
        trace = pd.read_csv(R / f"{key}_curve.csv")
        ax.plot(trace.step, trace.gaussians / 1000, color=color, label=key[:-2], lw=1.35)
    ax.legend(frameon=False, loc="best", fontsize=7, handlelength=1.2)
    ax.set_title("H   Adaptive Gaussian count", loc="left", weight="bold", color=INK, pad=4)
    ax.set_ylabel("Gaussians (k)")
    for ax in axes[3]:
        ax.axvline(3000, color=INK, ls=":", lw=.9, alpha=.7)
        ax.set_xlim(0, 10200)
        ax.set_xticks([0, 3000, 6000, 10000], ["0", "3k", "6k", "10k"])
        ax.set_xlabel("Training steps")
    for ax in axes.flat:
        ax.grid(axis="y", color="#d8e0e6", lw=.48)
        ax.set_axisbelow(True)
        ax.tick_params(length=2, colors=INK, labelsize=7)
        if ax != axes[3, 1]:
            lo, hi = ax.get_ylim()
            ax.set_ylim(max(0, lo), hi + .12 * (hi - lo))
            ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=4, min_n_ticks=3))
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.3g}"))
            ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    fig.suptitle("Mean loss per 100 updates    ·    Solid = Fixed    /    Dashed = Joint", fontsize=9, color=INK)
    for suffix in ("png", "pdf"):
        fig.savefig(FIG / f"15_convergence.{suffix}", dpi=320, bbox_inches="tight", pad_inches=.05)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Only evaluate E0-F snapshots into separate smoke files")
    mode.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if not args.plot_only:
        score(args.smoke)
    if not args.smoke:
        with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 7.6, "axes.titlesize": 8.3,
                             "axes.spines.top": False, "axes.spines.right": False,
                             "axes.edgecolor": "#9FABB5", "axes.linewidth": .6, "pdf.fonttype": 42}):
            plot()
