"""Post-Pilot scoring only. Run as python -m step14as.frame_check PATH_TO_RUN."""
from pathlib import Path
import sys

import numpy as np

from .run import ROOT, NAME, RADIUS, assets, sha, read, relative, save_csv


def replay(work):
    out = ROOT / "results" / NAME / "pilot"
    assert read(out / "decision.json")["status"] == "pilot_complete"
    entry, _ = assets.history(ROOT)
    gt = assets.labels(Path(entry["root"]), entry, "val")
    scales = read(RADIUS / "frozen_scales.json")["VAL"]["B0-R"]
    expected = read(out / "per_frame_radius_replay.json")["direct_rmse_mm"]["VAL"]
    src = work / "VAL_B0.npz"
    assert sha(src) == read(out / "frozen_pose_manifest.json")[src.name]
    rows = []
    with np.load(src) as data:
        assert set(data.files) == set(gt) == set(scales)
        for key in sorted(gt):
            xyz = data[key][:, :3, 3] * scales[key]
            errors = np.linalg.norm(xyz - relative(gt[key])[:, :3, 3], axis=1) * 1000
            np.testing.assert_allclose(np.mean(errors**2)**.5, expected[key]["B0-R"],
                                       atol=1e-5, rtol=0)
            ids = entry["split"]["val"][key]
            assert len(ids) == len(errors) == 15
            for i, frame_id in enumerate(ids):
                rows.append(dict(trajectory=key, frame_id=frame_id, index=i,
                                 radius_scale=scales[key], position_error_mm=errors[i]))
    pooled = np.mean([r["position_error_mm"]**2 for r in rows])**.5
    assert len(rows) == 45 and round(pooled, 2) == 220.03
    print("B0-R VAL pooled RMSE (mm)", pooled)
    save_csv(out / "radius_val_frames.csv", rows)


if __name__ == "__main__":
    replay(Path(sys.argv[1]))
