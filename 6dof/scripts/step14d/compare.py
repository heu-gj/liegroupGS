"""All predeclared paired differences. Do not treat adjacent views as independent trials."""

import numpy as np
import pandas as pd
from .common import OUT, W, RUNS, METHODS, read, table
from .collect import sealed

METRICS = ["psnr", "ssim", "lpips"]
PAIRS = (
    [
        (mode + "-" + g + "3", mode + "-" + g + k)
        for mode in "FJ"
        for g in "AB"
        for k in "021"
    ]
    + [(p + "-A3", p + "-B3") for p in "FJ"]
    + [("J-" + m, "F-" + m) for m in METHODS]
)


def pairs(data, summary, suffix):
    details = []
    comparisons = []
    tracks = []
    endpoints = np.load(W / "endpoints.npz")
    from step14a.metrics import errors

    for a, b in PAIRS:
        va, vb = (
            data[data.method == m].set_index("index").sort_index() for m in (a, b)
        )
        assert len(va) == 45 and va[["trajectory", "frame"]].equals(
            vb[["trajectory", "frame"]]
        )
        dt, dr = errors(endpoints[a].astype(float), endpoints[b].astype(float))
        pair = dict(candidate=a, reference=b)
        result = dict(
            **pair,
            pose_gap_units=np.mean(dt**2) ** 0.5,
            pose_gap_deg=np.mean(dr**2) ** 0.5,
        )
        for key in [
            "t_rmse",
            "rot_rmse",
            "camera_change_t",
            "camera_change_r",
            "loss_last500",
            "reprojection_px",
            "shape",
            "rpe10_t",
            "rpe10_r",
            "alpha_mean",
        ]:
            result["delta_" + key] = summary.at[a, key] - summary.at[b, key]
        if a[2] != b[2]:
            # The scene units differ; never subtract translations across routes.
            for field in [
                "pose_gap_units",
                "delta_t_rmse",
                "delta_camera_change_t",
                "delta_rpe10_t",
            ]:
                result[field] = ""
        d = va[METRICS] - vb[METRICS]
        by = d.groupby(va.trajectory).mean()
        for key in METRICS:
            sign = -1 if key == "lpips" else 1
            gains = sign * d[key]
            j = gains.idxmin()
            result.update(
                {
                    f"delta_{key}": d[key].mean(),
                    key + "_wins": int((gains > 0).sum()),
                    key + "_win_fraction": float((gains > 0).mean()),
                    key + "_ties": int((gains == 0).sum()),
                    key + "_traj_wins": int((sign * by[key] > 0).sum()),
                    key + "_worst_frame": int(va.at[j, "frame"]),
                    key + "_worst_delta": d.at[j, key],
                    key + "_leave_one_min": ((3 * by[key].mean() - by[key]) / 2).min(),
                    key + "_leave_one_max": ((3 * by[key].mean() - by[key]) / 2).max(),
                }
            )
        for n, row in by.iterrows():
            tracks.append(dict(**pair, trajectory=n, **row.to_dict()))
        for j, row in d.iterrows():
            details.append(
                dict(
                    **pair,
                    trajectory=va.at[j, "trajectory"],
                    frame=va.at[j, "frame"],
                    **row.to_dict(),
                )
            )
        comparisons.append(result)
    for key, rows in [
        ("paired_comparisons", comparisons),
        ("paired_views", details),
        ("paired_trajectories", tracks),
    ]:
        table(key + suffix + ".csv", rows)


def main():
    sealed()
    train = pd.read_csv(OUT / "run_status.csv").set_index("method")
    poses = pd.read_csv(OUT / "pose_metrics.csv").set_index("method")
    record = read(OUT / "camera_initialization.json")["local"]
    for file, suffix in [("per_view_nvs", ""), ("sensitivity_views", "_sensitivity")]:
        data = pd.read_csv(OUT / (file + ".csv"))
        assert len(data) == 720 and (data.status == "ok").all()
        data["low_alpha"] = data.alpha_mean < 0.1
        fields = METRICS + [
            "alpha_mean",
            "alpha_gt_half",
            "low_alpha",
            "render_ms",
            "units_per_m",
        ]
        traj = data.groupby(["method", "trajectory"])[fields].mean()
        traj["views"] = data.groupby(["method", "trajectory"]).size()
        traj.to_csv(OUT / ("per_trajectory_nvs" + suffix + ".csv"))
        summary = (
            data.groupby("method")[fields]
            .mean()
            .join(poses)
            .join(
                train[
                    [
                        "loss_1_600",
                        "loss_auc",
                        "loss_last500",
                        "train_seconds",
                        "peak_mib",
                        "changed_cameras",
                        "pose_grad_nonzero_steps",
                    ]
                ]
            )
        )
        summary["scored_views"] = data.groupby("method").size()
        summary["valid_views"] = data.groupby("method").alpha_mean.apply(
            lambda x: int((x > 0).sum())
        )
        summary["background_only"] = summary.scored_views - summary.valid_views
        summary["median_render_ms"] = data.groupby("method").render_ms.median()
        summary["pose_gauge"] = (
            "Native TRAIN initialization gauge (unchanged across scoring protocols)"
        )
        summary["historical_correction_ms_15_frames"] = [
            record[m[2:]].get("historical_costs", {}).get("inference_ms", 0)
            for m in summary.index
        ]
        summary["scene"] = "office_2"
        summary["seed"] = 401
        summary["unit_assumption"] = [
            (
                "query translation only scaled by TRAIN reference"
                if suffix
                else ("visual = 1m diagnostic" if m[2] == "A" else "estimated metres")
            )
            for m in summary.index
        ]
        summary.to_csv(OUT / ("sensitivity.csv" if suffix else "summary.csv"))
        if not suffix:
            for prefix, stem in [
                ("F", "fixed_camera_results"),
                ("J", "joint_optimization_results"),
            ]:
                summary[summary.index.str.startswith(prefix)].to_csv(
                    OUT / (stem + ".csv")
                )
        pairs(data, summary, suffix)
        print(file, summary[METRICS + ["alpha_mean", "low_alpha"]].round(5))


if __name__ == "__main__":
    main()
