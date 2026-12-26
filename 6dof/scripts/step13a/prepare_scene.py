"""Process one complete raw scene with the pinned official 7-Scenes PGT setup."""
import argparse
import os
from pathlib import Path
import sys

from preflight import SCENES, UPSTREAM_SHA, git

OFFICIAL_SCENES = "['chess', 'fire', 'heads', 'office', 'pumpkin', 'redkitchen', 'stairs']"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--scene", choices=SCENES, required=True)
    args = parser.parse_args()
    upstream = args.upstream.resolve()
    if git(upstream, "rev-parse", "HEAD") != UPSTREAM_SHA:
        raise ValueError("Unexpected GS-CPR commit")
    script = upstream / "datasets" / "setup_7scenes.py"
    original = script.read_text()
    if original.count(OFFICIAL_SCENES) != 2:
        raise ValueError("Could not isolate the official scene list")
    raw = script.parent / "7scenes_source" / args.scene
    if not (raw / "TrainSplit.txt").is_file() or not (raw / "TestSplit.txt").is_file():
        raise FileNotFoundError(f"Unpack the complete official raw scene first: {raw}")
    if list(raw.glob("*.zip")):
        raise ValueError(f"Some sequences are still being unpacked: {raw}")
    os.chdir(script.parent)
    sys.path.insert(0, str(script.parent))
    sys.argv = [str(script), "--poses", "pgt"]
    exec(compile(original.replace(OFFICIAL_SCENES, repr([args.scene])), str(script), "exec"),
         {"__name__": "__main__", "__file__": str(script)})


if __name__ == "__main__":
    main()
