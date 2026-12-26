"""Replay historical noisy VAL cameras once, independently of graph fitting."""
import numpy as np
import torch

from run import ROOT, STEP9, RECEIPT, camera_path, MASK_SEEDS, SEEDS, read, load_data, atom_json
from run_po3dgs_6dof import noisy_cameras, state_digest
from priors import pose_index
from common import sha

def replay():
    torch.set_num_threads(4)
    history = ROOT / "results" / STEP9
    lock = history / "step9_1" / "protocol_lock.json"
    protocol = read(lock)
    cfg = protocol["downstream"]
    data = load_data(protocol)
    rows = []
    for scene in MASK_SEEDS:
        gt = pose_index(data[scene][0]["val"])["T"]
        for seed in SEEDS:
            source = history / "step9_2" / scene / f"seed{seed}" / "initialization.json"
            init = read(source)
            stream = init["rng_streams"]["val_noise"]
            noisy, _ = noisy_cameras(gt, dict(cfg, seed=stream))
            path = camera_path(scene, seed)
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                with path.open("xb") as file:
                    np.save(file, noisy.numpy(), allow_pickle=False)
            archived = torch.from_numpy(np.load(path, allow_pickle=False))
            expected = init["val_noisy_cameras"]
            actual = state_digest({"camera": noisy})
            stored = state_digest({"camera": archived})
            ok = expected == actual == stored and torch.equal(archived, noisy)
            rows.append(dict(scene=scene, seed=seed, stream=stream, generator_seed=stream+1701,
                             historical_sha256=expected, replay_sha256=actual, archived_state_sha256=stored,
                             file_sha256=sha(path), path=str(path.relative_to(ROOT)), passed=ok))
            print(scene, seed, ok, actual, flush=True)
    passed = all(row["passed"] for row in rows)
    atom_json(RECEIPT, dict(passed=passed, step9_protocol_sha256=sha(lock), translation_noise_rms_m=cfg["translation_noise_rms_m"],
                             rotation_noise_rms_deg=cfg["rotation_noise_rms_deg"], cells=rows))
    if not passed:
        raise SystemExit("Historical digests differ. No graph optimization.")


if __name__ == "__main__":
    replay()
