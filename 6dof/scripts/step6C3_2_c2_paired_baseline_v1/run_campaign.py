"""Run the Step6C3-2B A100 campaign in the existing experiment branch."""
import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from step6C3_2_c2_paired_baseline_v1.shared import CONFIG, NAME, ROOT, History, git, read, require, torch


def select_device():
    query = "--query-gpu=index,name,uuid,memory.free"
    rows = subprocess.check_output(["nvidia-smi", query, "--format=csv,noheader,nounits"], text=True)
    devices = [row for row in csv.reader(rows.splitlines(), skipinitialspace=True) if "NVIDIA A100" in row[1]]
    require(devices, "No A100 device available")
    device = max(devices, key=lambda row: (int(row[3]), -int(row[0])))
    require(int(device[3]) > 0, "The selected A100 has no free memory")
    return device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--asset-root", type=Path,
                        default=os.environ.get("LIEPOSEGS_ASSET_ROOT"),
                        help="Project checkout containing the migrated Step6A and Step6B assets")
    parser.add_argument("--results-root", type=Path, default=ROOT / "6dof/results" / NAME / "training")
    parser.add_argument("--checkpoint-root", type=Path)
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    if args.asset_root is None:
        args.asset_root = Path(git("rev-parse", "--path-format=absolute", "--git-common-dir")).parent
    config = read(CONFIG)
    branch = "exp/step6c3-2-c2-baseline-completion"
    require(git("branch", "--show-current") == branch and git("rev-parse", "HEAD") == config["baseline"]
            and git("rev-parse", f"refs/remotes/origin/{branch}") == config["baseline"],
            "Wrong branch or baseline")
    training_cells = [tuple(row) for row in config["training_order"]]
    require((args.scene is None) == (args.seed is None), "Provide both scene and seed together")
    if args.scene is not None:
        require((args.scene, args.seed) in training_cells, "Scene and seed are not an eligible training cell")
        training_cells = [(args.scene, args.seed)]
    results = args.results_root.resolve()
    checkpoint_root = (args.checkpoint_root or args.asset_root / "6dof/outputs/MS_SE3_DeepLie" / NAME).resolve()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    history = History(args.asset_root)
    from step6C3_2_c2_paired_baseline_v1.evaluate_cell import evaluate_cell, run_historical_check
    if not args.evaluate_only:
        results.mkdir(parents=True, exist_ok=True)
        receipt = results / "historical_evaluator_check.json"
        if not receipt.exists():
            run_historical_check(history, results)
        else:
            require(read(receipt)["passed"], "Historical evaluation is blocked")
        if "LIEPOSEGS_CAMPAIGN_GPU" not in os.environ:
            device = select_device()
            os.environ["CUDA_VISIBLE_DEVICES"] = device[2]
            os.environ["LIEPOSEGS_CAMPAIGN_GPU"] = device[2]
            print(f"Training device: physical GPU {device[0]} ({device[1]}), free {device[3]} MiB", flush=True)
            os.execv(sys.executable, [sys.executable, *sys.argv])
        require(os.environ.get("CUDA_VISIBLE_DEVICES") == os.environ["LIEPOSEGS_CAMPAIGN_GPU"],
                "The selected GPU must be visible before Python starts")
        from step6C3_2_c2_paired_baseline_v1.train_cell import train_cell
        for scene, seed in training_cells:
            cell = Path(scene) / f"seed{seed}"
            train_cell(history, scene, seed, results / cell, checkpoint_root / cell / "checkpoints")
        print("All requested training finished", flush=True)
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ.pop("LIEPOSEGS_CAMPAIGN_GPU")
        os.execv(sys.executable, [sys.executable, *sys.argv, "--evaluate-only"])
    require(not torch.cuda.is_initialized(), "Evaluation process unexpectedly initialized CUDA")
    historical = tuple(config["historical_cell"])
    all_cells = training_cells if args.scene is not None else sorted([historical, *training_cells])
    for scene, seed in all_cells:
        is_historical = (scene, seed) == historical
        directory = results / scene / f"seed{seed}"
        if is_historical:
            directory.mkdir(parents=True, exist_ok=False)
        evaluate_cell(history, scene, seed, directory, is_historical)
    history.recheck()
    print("Requested CPU paired evaluations finished", flush=True)


if __name__ == "__main__":
    main()
