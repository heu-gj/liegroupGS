"""Calibrate C3-M on frozen TRAIN batches, then run three paired A100 cells."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from step6C3_2_c2_paired_baseline_v1.motion_consistency import MotionConsistency, calibrate
from step6C3_2_c2_paired_baseline_v1.run_campaign import select_device
from step6C3_2_c2_paired_baseline_v1.shared import (
    NAME, ROOT, History, git, np, read, replay, require, sha, table, torch, write,
)
from step6C3_2_c2_paired_baseline_v1.train_cell import train_cell

EXPERIMENT = "step6C3_3_multistep_motion_consistency_v1"
CONFIG = ROOT / "6dof/configs" / EXPERIMENT / "protocol.json"
RESULTS = ROOT / "6dof/results" / EXPERIMENT
A100_REPLAY = "step6C3_2c_historical_a100_replay_v1"


def c2_archive(history, scene, seed):
    if [scene, seed] == history.config["historical_cell"]:
        return ROOT / "6dof/results" / A100_REPLAY / "a100"
    return ROOT / "6dof/results" / NAME / "training" / scene / f"seed{seed}"


def calibration_cells(history, protocol):
    augmentation = history.config["augmentation"]
    orient = history.augmentation.orient_windows
    for scene, seed in protocol["cells"]:
        train, _, cell = history.cell(scene, seed)
        model, _ = history.model(history.verify(cell / "C1/step0000.pt"), train)
        path = history.verify(cell / "sample_schedule.npz")
        with np.load(path, allow_pickle=False) as archive:
            ids = {key: archive[key] for key in archive.files}
        q = replay(ids["adjacent_ids"], history.config, seed)
        tensors = history.run.pack(history.core.window_pool(train, "train"), train["T"].float())
        transforms = history.augmentation.chart_transforms(history.core.normalizer(train)["center"]).float()
        batch_size = augmentation["long_batch_size"]
        first = augmentation["long_prefix_start"]
        batches = {}
        for step in protocol["calibration_steps"]:
            i = step - 1
            batch = orient(tensors[1][ids["adjacent_ids"][i]], transforms, q[i])
            extra = {}
            for j, k in enumerate(augmentation["long_windows"]):
                slots = slice(first + j * batch_size, first + (j + 1) * batch_size)
                extra[k] = orient(tensors[k][ids[f"long_k{k}_ids"][i]], transforms, q[i, slots])
                require(torch.equal(extra[k][:, :2], batch[slots]), "Calibration Q prefix mismatch")
            batches[i] = batch, extra
        yield scene, seed, model, batches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--train", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    protocol = read(CONFIG)
    require(git("branch", "--show-current") == "exp/step6c3-2-c2-baseline-completion",
            "Use the existing experiment branch")
    git("merge-base", "--is-ancestor", protocol["baseline"], "HEAD")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    history = History(args.asset_root)
    if args.train:
        selection = read(RESULTS / "gradient_selection.json")
        objective = MotionConsistency(history.core, protocol, selection["lambda_MC"])
        for scene, seed in protocol["cells"]:
            cell = Path(scene) / f"seed{seed}"
            output = history.source / "6dof/outputs/MS_SE3_DeepLie" / EXPERIMENT / cell
            q_sha = sha(c2_archive(history, scene, seed) / "augmentation_schedule.csv")
            train_cell(history, scene, seed, RESULTS / "training" / cell, output / "checkpoints",
                       auxiliary=objective, expected_q_sha=q_sha)
        return
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "Hide CUDA for the CPU stage")
    if not args.evaluate_only:
        rows, selection = calibrate(history, protocol, calibration_cells(history, protocol))
        RESULTS.mkdir(parents=True, exist_ok=False)
        table(RESULTS / "gradient_calibration.csv", rows)
        write(RESULTS / "gradient_selection.json", selection)
        print(selection, flush=True)
        device = select_device()
        print(f"GPU {device[0]} {device[1]}, {device[3]} MiB free", flush=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=device[2], PYTHONDONTWRITEBYTECODE="1")
        subprocess.run([sys.executable, "-u", __file__, "--asset-root", str(args.asset_root), "--train"],
                       env=env, check=True)
    from step6C3_2_c2_paired_baseline_v1.report_motion_consistency import evaluate_campaign

    evaluate_campaign(history, protocol)
    require(not torch.cuda.is_initialized(), "Evaluation initialized CUDA")


if __name__ == "__main__":
    main()
