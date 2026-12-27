"""Optional Step14A D1 inventory across all scenes and seeds. Historical D1 checkpoints are read-only."""

import hashlib, json
from pathlib import Path
import torch

root = Path(__file__).resolve().parents[2]
from src.se3_deeplie_v1.representation import PoseRepresentation

name = "step14A_vggt_deeplie_pose_refinement_v1"
out = root / "results" / name
out.mkdir(parents=True, exist_ok=True)

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**23), b""):
            h.update(chunk)
    return h.hexdigest()


def save(key, data):
    (out / (key + ".json")).write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )


splitfile = (
    root / "results/step9_preflight_replica_recovery_v1/train_val_split_manifest.json"
)


def capture(scene):
    a = json.loads(splitfile.read_text())["scenes"][scene]
    base = Path(a["root"])
    path = base / "transforms.json"
    assert sha(path) == a["transforms_sha256"]
    frames = json.loads(path.read_text())["frames"]
    assert len(frames) == 255
    for split, n in [("train", 14), ("val", 3)]:
        assert len(a["split"][split]) == n
        for tid, ids in a["split"][split].items():
            seq = [
                f for f in frames if f["trajectory_id"] == tid and f["split"] == split
            ]
            assert [f["frame_id"] for f in seq] == ids and [
                f["trajectory_frame"] for f in seq
            ] == list(range(15))
            yield base, split, tid, seq


@torch.no_grad()
def history():
    records = []
    for scene in ("office_2", "office_3", "office_4"):
        t = torch.tensor(
            [
                f["T_c2w"]
                for _, s, _, seq in capture(scene)
                if s == "train"
                for f in seq
            ],
            dtype=torch.float32,
        )
        center = t[:, :3, 3].mean(0)
        scale = (t[:, :3, 3] - center).square().sum(1).mean().sqrt()
        for seed in (401, 502, 603):
            part = Path(scene) / f"seed{seed}"
            run = "step12A_deeplie_long_horizon_refinement_v1"
            path = (
                root.parents[1]
                / "LiePoseGS-step12a/6dof/outputs"
                / run
                / "formal"
                / part
                / "D1_step8000.pt"
            )
            ref = json.loads(
                (root / "results" / run / "cells" / part / "D1.json").read_text()
            )
            digest = sha(path)
            assert digest == ref["checkpoints"]["8000"]
            x = torch.load(path, map_location="cpu", weights_only=True)
            assert x["identity"] == ref["checkpoint_meta"] and x["step"] == 8000
            m = PoseRepresentation("C", center, scale)
            m.load_state_dict(x["model"], strict=True)
            torch.testing.assert_close(m.normalizer.center, center)
            torch.testing.assert_close(m.normalizer.scale, scale)
            z = m(t)
            rms = float((z.double() - z.double().mean(0)).square().sum(1).mean().sqrt())
            assert abs(rms - ref["train_latent"]["rms"]) < 3e-6
            S = m.gauge()
            orth = float((S.T @ S - torch.eye(16)).abs().max())
            A, B = t[0], t[1]
            M = m.motion_matrix
            err = float((M(A @ B) - M(A) @ M(B)).abs().max())
            assert max(orth, err) < 1e-5 and z.shape == (210, 16)
            records.append(
                dict(
                    path=str(path),
                    sha256=digest,
                    identity=x["identity"],
                    strict=True,
                    latent_dim=16,
                    params=m.parameter_counts(),
                    center=m.normalizer.center.tolist(),
                    scale=float(m.normalizer.scale),
                    train_rms=rms,
                    orthogonal_max=orth,
                    composition_max=err,
                    optimizer_states=len(x["optimizer"]["state"]),
                    optimizer_reused=False,
                    correction_head=False,
                )
            )
    save("d1_inventory", records)


if __name__ == "__main__":
    torch.set_num_threads(2)
    history()
