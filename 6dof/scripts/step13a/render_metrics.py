"""Score frozen Scaffold-GS at estimated TEST cameras and as a separate PGT reference."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import torch

from official import patched_upstream, render
from pose_metrics import METHODS, table
from preflight import SCENES, read_split
from src.gs.losses import psnr, ssim
from src.gs.perceptual import make_lpips


def query_poses(upstream, scene, sequences_dir):
    scenes = upstream / "datasets"
    prepared = scenes / f"pgt_7scenes_{scene}" / "test"
    official_ids = read_split(scenes / "7scenes_source" / scene / "TestSplit.txt")
    paths = sorted(sequences_dir.glob("seq-*.npz"))
    if not official_ids or {path.stem for path in paths} != official_ids:
        raise ValueError(f"Missing fixed TEST sequence predictions in {sequences_dir}")
    by_method = defaultdict(dict)
    all_names = set()
    for path in paths:
        with np.load(path, allow_pickle=False) as package:
            names = package["image_name"]
            if not len(names) or any(name in all_names for name in names):
                raise ValueError(f"Empty or duplicate query frames: {path}")
            all_names.update(names)
            selection = sorted({(len(names) - 1) * j // 4 for j in range(5)})
            for index in selection:
                name = names[index]
                for method in METHODS:
                    by_method[method][name] = package[method][index]
                by_method["PGT"][name] = np.loadtxt(
                    prepared / "poses" / name.replace(".color.png", ".pose.txt")
                )
    if all_names != {p.name for p in (prepared / "rgb").glob("*.color.png")}:
        raise ValueError("Pose outputs must cover the complete fixed TEST query set")
    return prepared / "rgb", by_method


def write_pose_file(path, cams):
    with path.open("w") as out:
        for name, c2w in sorted(cams.items()):
            w2c = np.linalg.inv(c2w)
            x, y, z, w = Rotation.from_matrix(w2c[:3, :3]).as_quat()
            camera_name = name.replace("-frame-", "/frame-")
            line = " ".join(str(v) for v in (w, x, y, z, *w2c[:3, 3]))
            out.write(f"{camera_name} {line}\n")


def load_rgb(path, device):
    with Image.open(path) as image:
        return torch.from_numpy(np.array(image.convert("RGB"))).to(device).float().div_(255)[None]


@torch.no_grad()
def view_metrics(reference, image, lpips_model):
    if reference.shape != image.shape:
        raise ValueError(f"RGB resolution differs: {reference.shape} vs {image.shape}")
    # Local variance subtracts nearly equal terms in flat areas. Score in FP64
    # so reduced-precision CUDA convolutions cannot amplify that cancellation.
    structural = float(ssim(image.double(), reference.double()))
    if not -1.000001 <= structural <= 1.000001:
        raise ValueError(f"Invalid SSIM: {structural}")
    return {
        "PSNR": float(psnr(image, reference)), "SSIM": structural,
        "LPIPS": float(lpips_model(image.permute(0, 3, 1, 2) * 2 - 1,
                                  reference.permute(0, 3, 1, 2) * 2 - 1).mean()),
    }


def images_exist(directory, names):
    return all((directory / name.replace("-frame-", "/frame-")).is_file() for name in names)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--scene", choices=SCENES, required=True)
    parser.add_argument("--estimated", type=Path, required=True)
    parser.add_argument("--baseline-renders", type=Path, required=True)
    parser.add_argument("--vgg-weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    upstream = args.upstream.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    rgb, estimates = query_poses(upstream, args.scene, args.estimated)
    lpips, lpips_receipt = make_lpips(torch.device("cuda"), pretrained=args.vgg_weights)
    rows, summary, qualitative = [], [], []
    with patched_upstream(upstream) as overlay:
        for method, cams in estimates.items():
            directory = args.baseline_renders.resolve() if method == "B0" else output / method
            if method != "B0" and not directory.exists():
                path = output / f"{method}_render_w2c.txt"
                write_pose_file(path, cams)
                render(upstream, overlay, args.scene, directory, prediction_file=path)
            if not images_exist(directory, cams):
                raise FileNotFoundError(f"Missing {method} render images in {directory}")
            metrics = []
            for name in sorted(cams):
                raw = load_rgb(rgb / name, "cuda")
                synthesized = directory / name.replace("-frame-", "/frame-")
                result = view_metrics(raw, load_rgb(synthesized, "cuda"), lpips)
                metrics.append(result)
                rows.append({"scene": args.scene, "method": method, "image_name": name, **result})
            summary.append({"scene": args.scene, "method": method, "views": len(cams),
                            "camera_mode": "PGT_reference" if method == "PGT" else "estimated",
                            **{k: np.mean([m[k] for m in metrics]) for k in metrics[0]}})
            # Fixed scene choice and query-frame positions before any metric inspection.
            if args.scene in ("chess", "office", "stairs"):
                first_sequence = min(cams)[:6]
                names = sorted(n for n in cams if n.startswith(first_sequence))
                for name in (names[0], names[len(names) // 2], names[-1]):
                    qualitative.append({"scene": args.scene, "method": method, "image_name": name,
                                        "reference_rgb": str(rgb / name),
                                        "synthesized_rgb": str(directory / name.replace("-frame-", "/frame-"))})
    table(output / "rendering_metrics.csv", summary)
    table(output / "per_frame_rendering_metrics.csv", rows)
    table(output / "lpips_receipt.csv", [lpips_receipt])
    if qualitative:
        table(output / "qualitative_frame_manifest.csv", qualitative)


if __name__ == "__main__":
    main()
