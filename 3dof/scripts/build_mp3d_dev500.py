#!/usr/bin/env python3
"""Build the fixed MP3D-dev500 metadata and trajectory figures."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.mp3d_dataset import MP3DDataset


RAW_ROOT = REPO_ROOT / "data" / "raw" / "mp3d" / "data" / "output"
DEV_ROOT = REPO_ROOT / "data" / "processed" / "mp3d_dev500"
FIGURE_ROOT = REPO_ROOT / "figures"
NUM_VIEWS = 500
STRIDE = 60


def split_for_sample(sample_index: int) -> str:
    if sample_index % 10 == 0:
        return "test"
    if sample_index % 10 == 5:
        return "val"
    return "train"


def write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def build_metadata(dataset: MP3DDataset) -> tuple[dict, dict]:
    image_ids = [1 + STRIDE * sample_index for sample_index in range(NUM_VIEWS)]
    frames = []
    split_image_ids = {"train": [], "val": [], "test": []}
    split_sample_indices = {"train": [], "val": [], "test": []}

    for sample_index, image_id in enumerate(image_ids):
        split = split_for_sample(sample_index)
        x, z, yaw_degree = dataset.pose(image_id)
        frame = {
            "sample_index": sample_index,
            "image_id": image_id,
            "image_path": str(dataset.image_path(image_id)),
            "x": x,
            "z": z,
            "yaw_degree": yaw_degree,
            "split": split,
        }
        frames.append(frame)
        split_image_ids[split].append(image_id)
        split_sample_indices[split].append(sample_index)

    metadata = {
        "dataset": "mp3d_dev500",
        "num_views": NUM_VIEWS,
        "source": {
            "raw_root": str(dataset.raw_root),
            "pose_file": str(dataset.pose_path),
            "pose_format": "[x, z, yaw_degree]",
            "sampling": "image_id = 1 + 60 * k, k = 0,...,499",
        },
        "camera": dataset.camera_metadata(),
        "frames": frames,
    }
    split = {
        "dataset": "mp3d_dev500",
        "num_views": NUM_VIEWS,
        "rule": {
            "test": "sample_index % 10 == 0",
            "val": "sample_index % 10 == 5",
            "train": "otherwise",
        },
        "train": split_image_ids["train"],
        "val": split_image_ids["val"],
        "test": split_image_ids["test"],
        "sample_indices": split_sample_indices,
    }
    return metadata, split


def make_figures(metadata: dict) -> None:
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    frames = metadata["frames"]
    colors = {"train": "#2563eb", "val": "#f59e0b", "test": "#dc2626"}
    markers = {"train": ".", "val": "s", "test": "^"}

    x = [frame["x"] for frame in frames]
    z = [frame["z"] for frame in frames]

    fig, ax = plt.subplots(figsize=(8, 6), dpi=160)
    ax.plot(x, z, color="#9ca3af", linewidth=1.2, alpha=0.9, zorder=1)
    for split in ("train", "val", "test"):
        selected = [frame for frame in frames if frame["split"] == split]
        ax.scatter(
            [frame["x"] for frame in selected],
            [frame["z"] for frame in selected],
            s=25 if split != "train" else 16,
            c=colors[split],
            marker=markers[split],
            label=split,
            alpha=0.9,
            zorder=2,
        )
    ax.scatter([x[0]], [z[0]], s=90, c="#111827", marker="*", label="start", zorder=3)
    ax.scatter([x[-1]], [z[-1]], s=70, c="#111827", marker="X", label="end", zorder=3)
    ax.set_xlabel("x")
    ax.set_ylabel("z")
    ax.set_title("MP3D-dev500 camera trajectory")
    ax.grid(True, alpha=0.25)
    ax.set_aspect("equal", adjustable="box")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(FIGURE_ROOT / "mp3d_dev500_trajectory.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4), dpi=160)
    ax.plot([frame["sample_index"] for frame in frames], [frame["yaw_degree"] for frame in frames], color="#111827", linewidth=1.2)
    ax.set_xlabel("sample index")
    ax.set_ylabel("yaw (degree)")
    ax.set_title("MP3D-dev500 yaw")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURE_ROOT / "mp3d_dev500_yaw.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    dataset = MP3DDataset(RAW_ROOT, validate_images=True)
    if len(dataset) != 30000:
        raise RuntimeError(f"Expected 30000 source poses, found {len(dataset)}")

    metadata, split = build_metadata(dataset)
    DEV_ROOT.mkdir(parents=True, exist_ok=True)
    write_json(DEV_ROOT / "metadata.json", metadata)
    write_json(DEV_ROOT / "split.json", split)
    make_figures(metadata)
    print(f"Wrote {DEV_ROOT / 'metadata.json'}")
    print(f"Wrote {DEV_ROOT / 'split.json'}")
    print(f"Wrote {FIGURE_ROOT / 'mp3d_dev500_trajectory.png'}")
    print(f"Wrote {FIGURE_ROOT / 'mp3d_dev500_yaw.png'}")


if __name__ == "__main__":
    main()

