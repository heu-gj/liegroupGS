"""Evaluate frozen office_0/seed101 checkpoints on CPU for Step6C3-2D."""
import argparse
import csv
import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from step6C3_2_c2_paired_baseline_v1.shared import (
    NAME, ROOT, History, git, np, read, require, sha, table, torch,
)

BASELINE = "27f43dee002111a803ac08f5527ed65471b6b497"
REPLAY = "step6C3_2c_historical_a100_replay_v1"
RESULTS = ROOT / "6dof/results" / "step6C3_2d_latent_geometry_diagnosis_v1"
HORIZONS = (1, 3, 5, 8, 10)
PRIMARY = (1, 3, 5)
TRACKS = ("traj_005", "traj_016", "traj_019")
ERRORS = ("raw_l2_rmse", "own_scale_rmse", "c1_scale_rmse")
COLORS = ("#446181", "#B55247")


def rows(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


@torch.inference_mode()
def evaluate(history, model, train, val, windows):
    core = history.core
    split_stats = {}
    model.eval().requires_grad_(False)
    for split, data in (("TRAIN", train), ("VAL", val)):
        latent = model(data["T"].float())
        centered = latent - latent.mean(dim=0)
        centered64 = latent.double() - latent.double().mean(dim=0)
        covariance = (centered64.T @ centered64 / (len(latent) - 1)).numpy()
        eigenvalues, vectors = np.linalg.eigh(covariance)
        singular = np.linalg.svd(centered64.numpy(), compute_uv=False)
        _, effective_rank, _ = core.whitening(latent.double())
        split_stats[split] = {
            "samples": len(latent), "latent_dimensions": latent.shape[1],
            "latent_rms": core.rms(centered.norm(dim=1)), "effective_rank": effective_rank,
            "min_centered_matrix_singular_value": singular[-1],
            "max_centered_matrix_singular_value": singular[0],
            "covariance": covariance, "eigenvalues": eigenvalues[::-1].clip(min=0),
            "eigenvectors": vectors[:, ::-1],
        }
    errors = {}
    poses = val["T"].float()
    for k in HORIZONS:
        indices, names = windows[k]
        seq = poses[indices]
        residual = (core.transport(model, model(seq[:, 0]), core.left_steps(seq))
                    - model(seq[:, -1])).norm(dim=1)
        errors[k, "all"] = (core.macro(residual, names), len(indices))
        for track in TRACKS:
            selected = np.flatnonzero(names == track)
            errors[k, track] = (core.rms(residual[selected]), len(selected))
    return split_stats, errors


def error_values(raw, own_scale, c1_scale):
    return dict(zip(ERRORS, (raw, raw / own_scale, raw / c1_scale)))


def physical_motion(core, val, windows):
    motion = {}
    for track in TRACKS:
        selected = np.flatnonzero(val["trajectory"] == track)
        poses = val["T"][selected[np.argsort(val["id"][selected])]]
        increments = poses[1:, :3, 3] - poses[:-1, :3, 3]
        lengths = increments.norm(dim=-1)
        valid = (lengths[1:] > 1e-12) & (lengths[:-1] > 1e-12)
        cosine = (increments[1:][valid] * increments[:-1][valid]).sum(dim=-1)
        cosine /= lengths[1:][valid] * lengths[:-1][valid]
        turns = torch.rad2deg(torch.acos(cosine.clamp(-1, 1)))
        rotations = torch.rad2deg(core.rotation_geodesic(poses[1:, :3, :3], poses[:-1, :3, :3]))
        for k in HORIZONS:
            indices, names = windows[k]
            seq = val["T"][indices[names == track]]
            motion[k, track] = {
                "translation_path_m": float(lengths.sum()),
                "translation_net_m": float((poses[-1, :3, 3] - poses[0, :3, 3]).norm()),
                "rotation_path_deg": float(rotations.sum()),
                "rotation_net_deg": float(torch.rad2deg(core.rotation_geodesic(poses[-1, :3, :3], poses[0, :3, :3]))),
                "world_translation_turn_mean_deg": float(turns.mean()) if len(turns) else None,
                "world_translation_turn_pairs": len(turns),
                "window_translation_span_mean_m": float((seq[:, -1, :3, 3] - seq[:, 0, :3, 3]).norm(dim=-1).mean()),
                "window_rotation_span_mean_deg": float(torch.rad2deg(core.rotation_geodesic(
                    seq[:, -1, :3, :3], seq[:, 0, :3, :3]
                )).mean()),
            }
    return motion


def covariance_rows(final):
    output = []
    for model, splits in final.items():
        for split, stats in splits.items():
            label = {"model": model, "split": split}
            covariance = stats["covariance"]
            basis = final["C1"][split]["eigenvectors"][:, :6]
            projected = basis.T @ covariance @ basis
            for space, matrix in (("encoder_coordinates_16d", covariance), ("c1_pca_common_6d", projected)):
                for i, row in enumerate(matrix, 1):
                    for j, value in enumerate(row, 1):
                        output.append({**label, "space": space, "quantity": "covariance",
                                       "i": i, "j": j, "value": value})
            for space, spectrum in (
                ("encoder_coordinates_16d", stats["eigenvalues"]),
                ("c1_pca_common_6d", np.linalg.eigvalsh(projected)[::-1].clip(min=0)),
            ):
                for i, value in enumerate(spectrum, 1):
                    output.append({**label, "space": space, "quantity": "eigenvalue",
                                   "i": i, "value": value, "fraction_of_full_trace": value / covariance.trace()})
    return output


def plot(final, curve, comparison):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

    def finish(fig, name):
        fig.savefig(RESULTS / name, dpi=220)
        plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(8.1, 5), layout="constrained")
    for split, ax_row in zip(("TRAIN", "VAL"), axes):
        for model, color in zip(("C1", "C2"), COLORS):
            eigenvalues = final[model][split]["eigenvalues"]
            rank = np.arange(1, len(eigenvalues) + 1)
            ax_row[0].semilogy(rank, eigenvalues, color=color, marker=".", label=model)
            ax_row[1].plot(rank[:6], eigenvalues[:6] / sum(eigenvalues), color=color, marker=".", label=model)
        ax_row[0].set(ylabel=f"{split} covariance eigenvalue", xlabel="Component rank", xticks=(1, 4, 8, 12, 16))
        ax_row[1].set(ylabel=f"{split} share of full variance", xlabel="Component rank", xticks=range(1, 7))
    axes[0, 0].legend(frameon=False)
    finish(fig, "latent_covariance_spectrum.png")

    fig, ax = plt.subplots(figsize=(6.8, 3.5), layout="constrained")
    for split, color in zip(("TRAIN", "VAL"), COLORS):
        ax.plot([row["step"] for row in curve], [row[f"{split.lower()}_latent_rms"] for row in curve],
                marker="o", color=color, label=f"C2 {split}")
        ax.axhline(final["C1"][split]["latent_rms"], color=color, linestyle=":", label=f"C1 {split} step5000")
    ax.set(xlabel="C2 optimizer step", ylabel="Centered latent RMS")
    ax.legend(frameon=False, ncol=2)
    finish(fig, "checkpoint_latent_rms.png")

    fig, axes = plt.subplots(3, 3, figsize=(9.4, 6.4), layout="constrained", sharex=True)
    for metric, title, ax_row in zip(ERRORS, ("Raw L2 RMSE", "Own TRAIN scale", "Shared C1 TRAIN scale"), axes):
        for track, ax in zip(TRACKS, ax_row):
            for model, color in zip(("C1", "C2"), COLORS):
                selected = [row for row in comparison if row["trajectory"] == track and row["model"] == model
                            and row["k"] in PRIMARY and row["source"] == "cpu_checkpoint"]
                ax.plot([row["k"] for row in selected], [row[metric] for row in selected],
                        label=model, color=color, marker="o")
            if metric == ERRORS[0]:
                ax.set_title(track)
            if metric == ERRORS[-1]:
                ax.set_xlabel("Horizon k")
            ax.set_xticks(PRIMARY)
        ax_row[0].set_ylabel(title)
    axes[0, 0].legend(frameon=False)
    finish(fig, "trajectory_multistep_errors.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, required=True)
    args = parser.parse_args()
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "Hide CUDA for this CPU evaluation")
    git("merge-base", "--is-ancestor", BASELINE, "HEAD")
    torch.set_num_threads(2)
    history = History(args.asset_root)
    scene, seed = history.config["historical_cell"]
    train, val, cell = history.cell(scene, seed)
    windows = history.core.window_pool(val, "val")
    replay = ROOT / "6dof/results" / REPLAY / "a100"
    manifest = read(replay / "checkpoint_manifest.json")["checkpoints"]
    require([row["step"] for row in manifest] == history.config["checkpoints"], "Incomplete replay manifest")
    training = {int(row["step"]): row for row in rows(replay / "training_log.csv")}
    c1_path = history.verify(cell / "C1/step5000.pt")
    c1, state = history.model(c1_path, train)
    require((state["scene"], state["seed"], state["method"], state["step"]) == (scene, seed, "C1", 5000),
            "Unexpected C1 checkpoint")
    c1_stats, c1_errors = evaluate(history, c1, train, val, windows)
    c1_scale = c1_stats["TRAIN"]["latent_rms"]
    curve = []
    for entry in manifest:
        step = entry["step"]
        path = args.asset_root / "6dof/outputs/MS_SE3_DeepLie" / REPLAY / "checkpoints" / f"step{step:04d}.pt"
        require(sha(path) == entry["sha256"], f"Replay checkpoint hash differs at step{step}")
        c2, state = history.model(path, train)
        require((state["scene"], state["seed"], state["method"], state["step"]) == (scene, seed, "C2-GPU", step),
                f"Unexpected C2 checkpoint at step{step}")
        c2_stats, c2_errors = evaluate(history, c2, train, val, windows)
        scale = c2_stats["TRAIN"]["latent_rms"]
        curve.append({
            "step": step,
            **{f"{split.lower()}_{key}": stats[key] for split, stats in c2_stats.items()
               for key in ("latent_rms", "effective_rank")},
            **{f"k{k}_{key}": value for k in HORIZONS
               for key, value in error_values(c2_errors[k, "all"][0], scale, c1_scale).items()},
            **{key: float(training[step][key]) for key in ("loss", "grad_norm", "mean_variance", "variance_floor")},
        })

    final = {"C1": c1_stats, "C2": c2_stats}
    scales = []
    for model, splits in final.items():
        for split, stats in splits.items():
            basis = c1_stats[split]["eigenvectors"][:, :6]
            scales.append({
                "model": model, "split": split,
                **{key: value for key, value in stats.items() if key not in ("covariance", "eigenvalues", "eigenvectors")},
                **{f"encoder_var_{i:02d}": value for i, value in enumerate(stats["covariance"].diagonal(), 1)},
                **{f"c1_pc_var_{i}": value for i, value in enumerate(
                    (basis.T @ stats["covariance"] @ basis).diagonal(), 1)},
                "top6_variance_fraction": sum(stats["eigenvalues"][:6]) / sum(stats["eigenvalues"]),
            })

    comparison = []
    motion = physical_motion(history.core, val, windows)
    archived = {(row["method"], int(row["k"]), row["trajectory"]): row
                for row in rows(replay / "multistep_equivariance.csv")}
    for model, errors in (("C1", c1_errors), ("C2", c2_errors)):
        own_scale = final[model]["TRAIN"]["latent_rms"]
        for (k, track), (raw, count) in errors.items():
            values = error_values(raw, own_scale, c1_scale)
            old = archived[model, k, track]
            require(abs(raw - float(old["raw_l2_rmse"])) < 5e-6 and
                    abs(values["own_scale_rmse"] - float(old["normalized_rmse"])) < 5e-6,
                    f"Historical Step6A metric drift for {model}, k={k}, {track}")
            comparison.append({
                "scene": scene, "seed": seed, "model": model, "source": "cpu_checkpoint",
                "trajectory": track, "k": k, "window_count": count, "own_train_scale": own_scale,
                "c1_train_scale": c1_scale, **values, **motion.get((k, track), {}),
            })
    for other_scene, other_seed in history.config["training_order"]:
        folder = ROOT / "6dof/results" / NAME / "training" / other_scene / f"seed{other_seed}"
        geometry = read(folder / "geometry_health.json")
        scale = {model: account["latent"]["train_centered_latent_rms"] for model, account in geometry.items()}
        for row in rows(folder / "multistep_equivariance.csv"):
            if row["trajectory"] != "all":
                continue
            raw = float(row["raw_l2_rmse"])
            values = error_values(raw, scale[row["method"]], scale["C1"])
            require(abs(values["own_scale_rmse"] - float(row["normalized_rmse"])) < 5e-6, "Archived scale mismatch")
            comparison.append({
                "scene": other_scene, "seed": other_seed, "model": row["method"],
                "source": "step6c3_2b_archived_step5000", "trajectory": "all", "k": int(row["k"]),
                "window_count": int(row["n"]), "own_train_scale": scale[row["method"]],
                "c1_train_scale": scale["C1"], **values,
            })
    require(not torch.cuda.is_initialized(), "CUDA was initialized during CPU evaluation")
    RESULTS.mkdir(parents=True, exist_ok=False)
    table(RESULTS / "latent_scale_comparison.csv", scales)
    table(RESULTS / "latent_covariance_spectrum.csv", covariance_rows(final))
    table(RESULTS / "trajectory_error_comparison.csv", comparison)
    table(RESULTS / "checkpoint_scale_curve.csv", curve)
    plot(final, curve, comparison)


if __name__ == "__main__":
    main()
