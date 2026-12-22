"""Re-run the historical C2 cell on A100 using the unchanged Step6C3-2B implementation."""
import argparse
import csv
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from step6C3_2_c2_paired_baseline_v1.evaluate_cell import evaluate_cell, historical_replay
from step6C3_2_c2_paired_baseline_v1.run_campaign import select_device
from step6C3_2_c2_paired_baseline_v1.shared import (
    CONFIG, NAME, ROOT, STEP6B, History, git, np, read, require, sha, torch,
)
from step6C3_2_c2_paired_baseline_v1.train_cell import train_cell

BASELINE = "337592c315da34c78a8b64aa5019ed2e53f4b2f9"
BRANCH = "exp/step6c3-2-c2-baseline-completion"
REPLAY = "step6C3_2c_historical_a100_replay_v1"
RESULTS = ROOT / "6dof/results" / REPLAY


def check_campaign_code():
    require(git("branch", "--show-current") == BRANCH, "Use the existing C2 experiment branch")
    git("merge-base", "--is-ancestor", BASELINE, "HEAD")
    git("diff", "--quiet", BASELINE, "--",
        str(CONFIG.relative_to(ROOT)), f"6dof/results/{NAME}", *(
            f"6dof/scripts/{NAME}/{name}.py"
            for name in ("shared", "train_cell", "evaluate_cell", "run_campaign", "report_campaign")
        ))


def verify_training(history, reports, checkpoints, scene, seed, assets):
    require(read(reports / "execution_resources.json")["updates"] == history.params["steps"],
            "Incomplete training")
    require(read(reports / "smoke_report.json")["passed"], "The historical Smoke gate did not pass")
    manifest = read(reports / "checkpoint_manifest.json")["checkpoints"]
    require([row["step"] for row in manifest] == history.config["checkpoints"], "Checkpoint steps differ")
    init, schedule, historical_q = assets
    generated_q = reports / "augmentation_schedule.csv"
    require(np.array_equal(np.loadtxt(historical_q, delimiter=",", dtype=np.int64, skiprows=1),
                           np.loadtxt(generated_q, delimiter=",", dtype=np.int64, skiprows=1)),
            "The trained Q sequence differs from the historical replay")
    with (reports / "training_log.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    require([int(row["step"]) for row in rows] == list(range(1, history.params["steps"] + 1)),
            "Training log has missing updates")
    train, _, _ = history.cell(scene, seed)
    expected = {
        "scene": scene, "seed": seed, "method": "C2-GPU",
        "protocol_sha256": sha(CONFIG), "initialization_sha256": sha(init),
        "schedule_sha256": sha(schedule), "augmentation_schedule_sha256": sha(generated_q),
    }
    for row in manifest:
        path = checkpoints / f"step{row['step']:04d}.pt"
        require(row["standalone_reload"] and Path(row["path"]) == path and sha(path) == row["sha256"],
                f"Checkpoint manifest verification failed for {path}")
        _, state = history.model(path, train)
        require(all(state[key] == value for key, value in expected.items()) and state["step"] == row["step"],
                f"Checkpoint lineage differs for {path}")
        require({int(item["step"]) for item in state["optimizer"]["state"].values()} == {row["step"]},
                f"Adam step differs for {path}")
    return {
        "checkpoint_count": len(manifest), "checkpoint_hashes_verified": True,
        "historical_q_exact": True, "historical_q_sha256": sha(historical_q),
        "replay_q_sha256": sha(generated_q), "initialization_sha256": sha(init),
        "sample_schedule_sha256": sha(schedule),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path)
    parser.add_argument("--train-device", help=argparse.SUPPRESS)
    args = parser.parse_args()
    default_source = Path(git("rev-parse", "--path-format=absolute", "--git-common-dir")).parent
    source = (args.asset_root or default_source).resolve()
    check_campaign_code()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    history = History(source)
    scene, seed = history.config["historical_cell"]
    reports = RESULTS / "a100"
    checkpoints = source / "6dof/outputs/MS_SE3_DeepLie" / REPLAY / "checkpoints"
    if args.train_device:
        require(os.environ.get("CUDA_VISIBLE_DEVICES") == args.train_device,
                "The selected A100 must be visible when the Python process starts")
        train_cell(history, scene, seed, reports, checkpoints)
        return

    require(not torch.cuda.is_initialized(), "The parent process must evaluate on CPU")
    _, _, cell = history.cell(scene, seed)
    historical_replay(history, seed, cell, history.config)
    init = history.verify(cell / "C1/step0000.pt")
    schedule = history.verify(cell / "sample_schedule.npz")
    history.verify(cell / "C1/step5000.pt")
    history.verify(STEP6B / "checkpoints/step5000.pt")
    historical_q = history.verify(
        STEP6B.with_name("step6B_C2_office0_seed101_paired_v1") / "augmentation_schedule.csv"
    )
    require(not checkpoints.parent.exists(), f"Existing replay checkpoints at {checkpoints.parent}")
    device = select_device()
    RESULTS.mkdir(parents=True, exist_ok=False)
    log_path = RESULTS / "execution_log.txt"
    with log_path.open("x", buffering=1) as log:
        def record(message):
            print(message, flush=True)
            print(message, file=log, flush=True)

        record(f"{datetime.now(timezone.utc).isoformat()} Start {scene}/seed{seed} replay from {git('rev-parse', 'HEAD')}")
        record(f"Frozen initialization and sample hashes matched, historical Q replay exact")
        record(f"Selected physical GPU {device[0]} ({device[1]}, {device[3]} MiB free)")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=device[2], PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
        child = subprocess.run(
            [sys.executable, __file__, "--asset-root", str(source), "--train-device", device[2]],
            env=env, stdout=log, stderr=subprocess.STDOUT,
        )
        record(f"Training subprocess exit code {child.returncode}")
        child.check_returncode()
        verification = verify_training(history, reports, checkpoints, scene, seed, (init, schedule, historical_q))
        record("All checkpoints independently loaded and hashed. Training Q replay matches the historical sequence.")
        old = RESULTS / "rtx4090d"
        old.mkdir()
        evaluate_cell(history, scene, seed, old, is_historical=True)
        evaluate_cell(history, scene, seed, reports, is_historical=False)
        require(not torch.cuda.is_initialized(), "The evaluation process unexpectedly initialized CUDA")
        from step6C3_2_c2_paired_baseline_v1.report_historical_a100 import make_report
        make_report(history, RESULTS, scene, seed, verification)
        history.recheck()
        record(f"{datetime.now(timezone.utc).isoformat()} CPU evaluation and archive checks completed")


if __name__ == "__main__":
    main()
