"""Join official GS-CPR query partitions after spatially independent refinement."""
import argparse
import itertools
import json
from pathlib import Path
import tempfile

from preflight import SCENES


def query_rows(folder, scene, limit=None):
    name = f"dfnet_refinew2c_mast3r_{scene}.txt"
    with (folder / "frames.jsonl").open() as frames, (folder / name).open() as poses:
        if limit is not None:
            frames = itertools.islice(frames, limit)
            poses = itertools.islice(poses, limit)
        for frame, pose in zip(frames, poses, strict=True):
            row = json.loads(frame)
            if row["image_name"] != pose.split()[0]:
                raise ValueError(f"Refinement pose and frame receipt disagree in {folder}")
            yield row["image_name"], frame, pose


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--scene", choices=SCENES, required=True)
    parser.add_argument("--prefix", type=Path, required=True)
    parser.add_argument("--suffix", type=Path, required=True)
    parser.add_argument("--prefix-count", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    queries = args.upstream / "datasets" / f"pgt_7scenes_{args.scene}" / "test" / "rgb"
    expected = sorted(path.name for path in queries.glob("*.color.png"))
    left = list(query_rows(args.prefix, args.scene, args.prefix_count))
    right = list(query_rows(args.suffix, args.scene))
    rows = left + right
    if len(left) != args.prefix_count or [row[0] for row in rows] != expected:
        raise ValueError("The two GS-CPR partitions must cover all official TEST queries in order")
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".step13a_join_", dir=args.output.parent) as temporary:
        stage = Path(temporary) / "joined"
        stage.mkdir()
        with (stage / "frames.jsonl").open("w") as frames, (
            stage / f"dfnet_refinew2c_mast3r_{args.scene}.txt"
        ).open("w") as poses:
            for _, frame, pose in rows:
                frames.write(frame)
                poses.write(pose)
        receipt = {"scene": args.scene, "frames": len(rows),
                   "query_ranges_zero_based_half_open": [[0, len(left)], [len(left), len(rows)]]}
        (stage / "partition_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        stage.rename(args.output)


if __name__ == "__main__":
    main()
