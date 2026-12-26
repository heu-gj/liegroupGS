"""Train paired historical D0/D1 objectives on official 7-Scenes TRAIN PGT."""
import argparse
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
import torch

from preflight import HORIZONS, SCENES, UPSTREAM_SHA, file_record, git, read_split

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
from step12a.refine import d1_loss, latent
from priors import load_step6a
from run_po3dgs_6dof import atomic_save, state_digest
from src.se3_deeplie_v1.representation import relative_left

SEED = 401
STEPS = 5000
STEM = re.compile(r"(seq-\d{2})-frame-(\d{6})\.pose\.txt")


def train_poses(upstream, scene):
    base = upstream / "datasets"
    split = read_split(base / "7scenes_source" / scene / "TrainSplit.txt")
    if not split:
        raise FileNotFoundError(f"Official TRAIN split unavailable for {scene}")
    poses, frame_ids, sequences = [], [], []
    sequences_dir = base / f"pgt_7scenes_{scene}" / "train"
    for path in sorted((sequences_dir / "poses").glob("*.pose.txt")):
        name = STEM.fullmatch(path.name)
        if name is None or name[1] not in split:
            raise ValueError(f"Unexpected file outside the official TRAIN split: {path}")
        rgb = sequences_dir / "rgb" / path.name.replace(".pose.txt", ".color.png")
        if not rgb.is_file():
            raise FileNotFoundError(rgb)
        pose = np.loadtxt(path, dtype=np.float32)
        if (pose.shape != (4, 4) or not np.isfinite(pose).all()
                or not np.allclose(pose[3], [0, 0, 0, 1])
                or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(pose[:3, :3]), 1, atol=1e-5)):
            raise ValueError(f"Invalid C2W pose: {path}")
        poses.append(pose)
        sequences.append(name[1])
        frame_ids.append(int(name[2]))
    if set(sequences) != split:
        raise ValueError(f"Prepared TRAIN poses do not cover the official split for {scene}")
    for seq in split:
        raw = base / "7scenes_source" / scene / seq
        source_ids = {int(item.name[6:12]) for item in raw.glob("frame-*.color.png")}
        prepared_ids = {idx for name, idx in zip(sequences, frame_ids) if name == seq}
        if source_ids != prepared_ids:
            raise ValueError(f"Incomplete TRAIN frames: {scene}/{seq}")
    return torch.from_numpy(np.stack(poses)), frame_ids, sequences


def windows(frame_ids, sequences):
    by_key = {(seq, frame): idx for idx, (seq, frame) in enumerate(zip(sequences, frame_ids))}
    columns = {}
    for k in HORIZONS:
        rows = [[by_key[seq, frame + j] for j in range(k + 1)]
                for seq, frame in by_key
                if all((seq, frame + j) in by_key for j in range(k + 1))]
        columns[k] = torch.as_tensor(rows, dtype=torch.int64).reshape(-1, k + 1)
    return columns


def draw(pool, scene):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 600101, SCENES.index(scene)]))
    adj = rng.integers(len(pool[1]), size=(STEPS, 48))
    long = {k: rng.integers(len(pool[k]), size=(STEPS, 16)) for k in (2, 3, 5)}
    first_rows = {start: index for index, (start, _) in enumerate(pool[1].tolist())}
    aligned = [np.vectorize(first_rows.__getitem__)(pool[k].numpy()[long[k], 0]) for k in long]
    extra = np.random.default_rng(np.random.SeedSequence([SEED, 8, 10, SCENES.index(scene)]))
    for k in (8, 10):
        if len(pool[k]):
            long[k] = extra.integers(len(pool[k]), size=(STEPS, 16))
    return np.concatenate([adj, *aligned], axis=1), long


@torch.no_grad()
def evaluate_train(model, poses, pool):
    values = latent(model, {"T": poses})
    for k in HORIZONS:
        terms = []
        for rows in pool[k].split(1024):
            if not len(rows):
                continue
            first, last = poses[rows[:, 0]], poses[rows[:, -1]]
            residual = model(last) - model.action(relative_left(first, last), model(first))
            terms.append(residual.square().sum(-1))
        values[f"k{k}_train_raw_L2_rmse"] = (
            float(torch.cat(terms).mean().sqrt()) if terms else None
        )
    return values


def train(h, settings, root, model, method, poses, pool, batch_ids, long_ids, identity):
    root.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    log_path = root / "training.jsonl"
    resume = root / "resume.pt"
    final = root / "step5000.pt"
    start = 0
    duration = 0.0
    if resume.is_file() or final.is_file():
        saved = torch.load(final if final.is_file() else resume, map_location=poses.device, weights_only=True)
        if saved["identity"] != identity:
            raise ValueError(f"Saved model identity differs in {root}")
        model.load_state_dict(saved["model"], strict=True)
        if final.is_file():
            return saved["summary"] | {"checkpoint": file_record(final)}
        optimizer.load_state_dict(saved["optimizer"])
        start, duration = saved["step"], saved["seconds"]
    if log_path.is_file():
        with log_path.open() as stream:
            logs = [json.loads(line) for line in stream]
        if any(row["step"] > start for row in logs):
            log_path.write_text("".join(json.dumps(row) + "\n" for row in logs if row["step"] <= start))
    started = time.perf_counter()
    with log_path.open("a", buffering=1) as log:
        for step in range(start, STEPS):
            batch = poses[pool[1][batch_ids[step]]]
            extra = {k: poses[pool[k][indices[step]]] for k, indices in long_ids.items()
                     if method == "D1" or k < 8}
            optimizer.zero_grad(set_to_none=True)
            if method == "D0":
                loss, parts, eq_adjacent, eq_multi = h.losses(model, "C1", batch, extra, settings)
                motion = (eq_adjacent + eq_multi) / 2
            else:
                loss, parts, motion, _ = d1_loss(model, batch, extra, settings)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), settings["clip"], error_if_nonfinite=True)
            optimizer.step()
            if step == 0 or (step + 1) % 100 == 0:
                row = {"step": step + 1, "loss": float(loss.detach()), "motion": float(motion.detach()),
                       "gradient_l2": float(grad)}
                row.update({key: float(value.detach()) for key, value in parts.items()})
                log.write(json.dumps(row, allow_nan=False) + "\n")
            if (step + 1) % 500 == 0:
                atomic_save(resume, {"identity": identity, "step": step + 1,
                                     "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                     "seconds": duration + time.perf_counter() - started})
    summary = evaluate_train(model, poses, pool) | {
        "method": method, "step": STEPS, "seconds": duration + time.perf_counter() - started
    }
    if not np.isfinite(summary["rms"]) or summary["rms"] <= 0:
        raise ValueError(f"Degenerate TRAIN latent scale for {identity}")
    atomic_save(final, {"identity": identity, "model": model.state_dict(), "summary": summary})
    return summary | {"checkpoint": file_record(final)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--historical-6dof", type=Path, required=True)
    parser.add_argument("--scene", choices=SCENES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if git(args.upstream, "rev-parse", "HEAD") != UPSTREAM_SHA:
        raise ValueError("Unexpected GS-CPR commit")
    args.output.mkdir(parents=True, exist_ok=True)
    h, protocol = load_step6a(args.historical_6dof.resolve())
    settings = protocol["training"]
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if "A100" not in torch.cuda.get_device_name():
        raise RuntimeError("Step13A requires an A100")
    poses, ids, seqs = train_poses(args.upstream, args.scene)
    pool = windows(ids, seqs)
    if any(not len(pool[k]) for k in HORIZONS):
        raise ValueError(f"Unobserved requested TRAIN horizons: {[k for k in HORIZONS if not len(pool[k])]}")
    batch, long = draw(pool, args.scene)
    normalizer = h.normalizer({"T": poses})
    if normalizer["scale"] <= 0:
        raise ValueError("Degenerate TRAIN normalization")
    manifest_path = args.output / "train_windows.npz"
    if not manifest_path.is_file():
        np.savez_compressed(manifest_path, frame_id=ids, sequence_id=seqs, batch_ids=batch,
                            **{f"window_k{k}": v.numpy() for k, v in pool.items()},
                            **{f"batch_k{k}": v for k, v in long.items()})
    with np.load(manifest_path, allow_pickle=False) as receipt:
        expected = {"frame_id": ids, "sequence_id": seqs, "batch_ids": batch,
                    **{f"window_k{k}": v.numpy() for k, v in pool.items()},
                    **{f"batch_k{k}": v for k, v in long.items()}}
        if any(not np.array_equal(receipt[key], values) for key, values in expected.items()):
            raise ValueError("Existing TRAIN window manifest has changed")
    models = {}
    poses = poses.cuda()
    for method in ("D0", "D1"):
        model = h.clean_model("C", normalizer, SEED).cuda()
        identical_inputs = {"seed": SEED, "scene": args.scene, "initialization": state_digest(model.state_dict()),
                            "train_pose_matrices": state_digest({"train_pgt": poses}),
                            "train_windows": file_record(manifest_path), "settings": settings}
        models[method] = train(h, settings, args.output / method, model, method, poses, pool,
                               batch, long, identical_inputs | {"method": method})
    result = identical_inputs | {
        "train_frames": len(ids), "sequence_count": len(set(seqs)),
        "window_counts": {k: len(v) for k, v in pool.items()},
        "normalizer": {k: v.tolist() for k, v in normalizer.items()}, "models": models,
        "latent_rms_definition": "L2 norm after subtracting TRAIN latent centroid, RMS over TRAIN frames",
    }
    (args.output / "prior_summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
