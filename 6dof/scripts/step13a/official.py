"""Run the official renderer and GS-CPR in an export-only overlay."""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from preflight import SCENES, UPSTREAM_SHA, git

FILES = ("gs_cpr_7s.py", "ACT_Scaffold_GS/render_pred_7s.py")
PATCH = Path(__file__).with_name("gscpr_export.patch").resolve()


@contextmanager
def patched_upstream(upstream):
    if git(upstream, "rev-parse", "HEAD") != UPSTREAM_SHA:
        raise ValueError("Unexpected GS-CPR commit")
    if git(upstream, "status", "--short", "--untracked-files=no"):
        raise ValueError("GS-CPR tracked sources must be unchanged")
    with tempfile.TemporaryDirectory(prefix="step13a-gscpr-") as directory:
        overlay = Path(directory)
        for name in FILES:
            target = overlay / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(upstream / name, target)
        subprocess.run(["git", "apply", str(PATCH)], cwd=overlay, check=True)
        yield overlay


def render(upstream, overlay, scene, output, budget=(), prediction_file=None):
    source = Path("data") / "7scenes" / f"scene_{scene}" / "train"
    scaffold = upstream / "ACT_Scaffold_GS"
    command = [
        sys.executable, str(overlay / FILES[1]), "-s", str(source),
        "-m", str(source / "output"), "--render_scene", scene,
        "--pose_estimator", "dfnet", "--iteration", "30000",
        "--render_output", str(output), *budget,
    ]
    if prediction_file is not None:
        command.extend(["--pose_file", str(prediction_file), "--rgb_only"])
    subprocess.run(command, cwd=scaffold, check=True, env=os.environ | {
        "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(scaffold),
    })


def run(args):
    upstream = args.upstream.resolve()
    scene_root = Path("data") / "7scenes" / f"scene_{args.scene}"
    artifacts = args.artifact_dir.resolve()
    renders = (args.existing_renders.resolve() if args.existing_renders is not None
               else artifacts / "renders")
    poses = artifacts / "poses"
    if (poses / args.scene).exists():
        raise FileExistsError("Use an unused artifact directory for this scene")
    if args.existing_renders is None and (renders / args.scene).exists():
        raise FileExistsError("Render directory already exists for this scene")
    if args.skip_frames and args.existing_renders is None:
        raise ValueError("A refinement partition must reuse existing frozen renders")
    if not (upstream / "ACT_Scaffold_GS" / scene_root / "train" / "output" / "cfg_args").is_file():
        raise FileNotFoundError("Official Scaffold-GS model and config are required")
    rgb = upstream / "datasets" / f"pgt_7scenes_{args.scene}" / "test" / "rgb"
    if not rgb.is_dir():
        raise FileNotFoundError("Prepare official 7-Scenes PGT data before refinement")
    budget = [] if args.max_frames is None else ["--max_frames", str(args.max_frames)]
    child_env = os.environ | {"PYTHONDONTWRITEBYTECODE": "1"}
    if args.mast3r_checkpoint:
        checkpoint = ["--mast3r_checkpoint", str(args.mast3r_checkpoint.resolve())]
    else:
        checkpoint = []
    with patched_upstream(upstream) as overlay:
        if args.existing_renders is None:
            render(upstream, overlay, args.scene, renders / args.scene, budget)
        elif not (renders / args.scene / "render_times.jsonl").is_file():
            raise FileNotFoundError("Missing official render timing manifest")
        subprocess.run([
            sys.executable, str(overlay / FILES[0]), "--pose_estimator", "dfnet", "--scene", args.scene,
            "--artifact_dir", str(poses), "--renders", str(renders),
            "--skip_frames", str(args.skip_frames), *checkpoint, *budget,
        ], cwd=upstream, env=child_env | {"PYTHONPATH": str(upstream)}, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--scene", choices=SCENES, required=True)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--mast3r-checkpoint", type=Path)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--existing-renders", type=Path)
    parser.add_argument("--skip-frames", type=int, default=0)
    run(parser.parse_args())
