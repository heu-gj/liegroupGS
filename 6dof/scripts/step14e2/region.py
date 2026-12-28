"""Offline spatial support of TRAIN frames 232–239 in known VAL cameras.

Run only after the common checkpoint seal and the P2_shared endpoint renders.
The masks depend only on the reference TRAIN geometry and query cameras.
"""

import csv
import numpy as np

from .common import H, HR, R, RUNS, W, digest, read, require, sealed, sha, table, write

HEIGHT, WIDTH = 120, 160
TAIL = np.arange(232, 240)


def backproject(depth, K, c2w):
    """OpenCV optical-axis depth, half-pixel centres, metres in TRAIN frame 0."""
    y, x = np.indices(depth.shape[1:])
    grid = np.stack([x + 0.5, y + 0.5, np.ones_like(x)], axis=-1)
    out = []
    for z, k, t in zip(depth, K, c2w, strict=True):
        keep = np.isfinite(z) & (z > 0)
        rays = grid[keep] @ np.linalg.inv(k).T
        out.append((rays * z[keep, None]) @ t[:3, :3].T + t[:3, 3])
    return np.concatenate(out)


def zbuffer(points, query, K):
    """Minimum positive camera z in each half-open pixel footprint."""
    zmin = np.full(HEIGHT * WIDTH, np.inf)
    project = K @ np.linalg.inv(query)[:3]
    for start in range(0, len(points), 192000):
        batch = points[start : start + 192000]
        x, y, z = project[:, :3] @ batch.T + project[:, 3, None]
        inside = (z > 0) & (x >= 0) & (y >= 0) & (x < z * WIDTH) & (y < z * HEIGHT)
        z = z[inside]
        col = (x[inside] / z).astype(np.int64)
        row = (y[inside] / z).astype(np.int64)
        np.minimum.at(zmin, row * WIDTH + col, z)
    return zmin.reshape(HEIGHT, WIDTH)


def partition(tail_z, rest_z):
    nearest = np.minimum(tail_z, rest_z)
    # Ignore collisions behind the nearest TRAIN projection. No query depth.
    supported = np.isfinite(nearest)
    limit = nearest + np.maximum(0.02, 0.01 * nearest)
    tail = supported & (tail_z <= limit)
    rest = supported & (rest_z <= limit)
    np.testing.assert_array_equal(tail | rest, supported)
    return {
        "full": np.ones_like(tail),
        "tail": tail,
        "other": ~tail,
        "tail_shared": tail & rest,
        "tail_only": tail & ~rest,
        "other_supported": ~tail & rest,
        "unsupported": ~supported,
    }


def masks(query, k, ids, gt):
    path = H / "Oracle.npz"
    require(
        sha(path) == read(HR / "Oracle_init.json")["scene_sha"], "Changed TRAIN Oracle"
    )
    is_tail = np.isin(ids, TAIL)
    np.testing.assert_array_equal(ids[is_tail], TAIL)
    with np.load(path) as oracle:
        np.testing.assert_array_equal(oracle["ids"], ids)
        depth, K, c2w = (oracle[name] for name in ("depth", "K", "c2w"))
    np.testing.assert_allclose(gt, c2w, atol=1e-7)
    np.testing.assert_allclose(K, np.broadcast_to(k, K.shape), atol=1e-7)
    assert depth.shape == (210, HEIGHT, WIDTH)
    buffers, counts = [], []
    for use in (is_tail, ~is_tail):
        xyz = backproject(depth[use], K[use], c2w[use])
        counts.append(len(xyz))
        buffers.append(np.stack([zbuffer(xyz, camera, k) for camera in query]))
        del xyz
    return partition(*buffers), counts


def score(count, squared, absolute):
    """Values are sums over pixels of channel-mean errors for each view."""
    use = count > 0
    pixels = int(count.sum())
    row = dict(
        views=len(count),
        nonempty_views=int(use.sum()),
        pixels=pixels,
        coverage=pixels / (len(count) * HEIGHT * WIDTH),
        min_pixels=int(count.min()),
        max_pixels=int(count.max()),
        pooled_psnr_db=None,
        pooled_mae=None,
        mean_view_psnr_db=None,
        mean_view_mae=None,
    )
    if pixels:
        row.update(
            pooled_psnr_db=-10 * np.log10(max(squared.sum() / pixels, 1e-8)),
            pooled_mae=absolute.sum() / pixels,
            mean_view_psnr_db=np.mean(
                -10 * np.log10((squared[use] / count[use]).clip(min=1e-8))
            ),
            mean_view_mae=np.mean(absolute[use] / count[use]),
        )
    return row


def main():
    sealed()
    from step14e1.evaluate import _reference

    ids, tracks, gt, query, k, rgb, metadata = _reference()
    np.testing.assert_array_equal(ids[tracks == "traj_015"][-8:], TAIL)
    frames = np.array([q["frame"] for q in metadata["val"]])
    names = np.array([q["trajectory"] for q in metadata["val"]])
    assert len(frames) == 45 and np.all(np.diff(frames) > 0)
    assert len(np.unique(names)) == 3
    areas, counts = masks(query, k, ids, gt)
    source = W / "renders.npz"
    all_views = np.arange(len(frames))
    groups = [("all", "", all_views)] + [
        (name, "", np.flatnonzero(names == name)) for name in np.unique(names)
    ]
    views = [(name, frame, [i]) for i, (name, frame) in enumerate(zip(names, frames))]
    # Verify the same evaluation bank and ordering used for the global table.
    with (R / "per_view.csv").open() as f:
        baseline = {
            (r["run"], int(r["frame"])): float(r["psnr"])
            for r in csv.DictReader(f)
            if r["protocol"] == "P2_shared"
            and int(r["width"]) == WIDTH
            and int(r.get("step", 3000)) == 3000
            and r["run"] in RUNS
        }
    assert len(baseline) == len(RUNS) * len(frames)
    rows, details = [], []
    with np.load(source) as bank:
        target = bank["GT"].astype(float)
        np.testing.assert_allclose(target, rgb["val"] / 255.0, atol=1e-7)
        for run in RUNS:
            rendered = bank[run]
            assert rendered.shape == target.shape == (45, HEIGHT, WIDTH, 3)
            assert 0 <= rendered.min() and rendered.max() <= 1
            delta = rendered - target
            mse = np.square(delta).mean(axis=3)
            mae = np.abs(delta).mean(axis=3)
            np.testing.assert_allclose(
                -10 * np.log10(mse.mean(axis=(1, 2)).clip(min=1e-8)),
                [baseline[run, i] for i in frames],
                atol=1e-4,
            )
            for name, mask in areas.items():
                n = mask.sum(axis=(1, 2))
                sq = (mask * mse).sum(axis=(1, 2))
                ae = (mask * mae).sum(axis=(1, 2))
                for entries, dest in ((groups, rows), (views, details)):
                    for track, frame, idx in entries:
                        dest.append(
                            dict(
                                run=run,
                                protocol="P2_shared",
                                width=WIDTH,
                                step=3000,
                                region=name,
                                trajectory=track,
                                frame=frame,
                                **score(n[idx], sq[idx], ae[idx]),
                            )
                        )
    for row in rows:
        if row["trajectory"] == "all" and row["region"] == "tail":
            print(row)
    table("region_summary.csv", rows)
    table("region_frames.csv", details)
    write(
        R / "region_audit.json",
        dict(
            seal_sha256=sha(R / "frozen_manifest.json"),
            renders_sha256=sha(source),
            train_oracle_sha256=sha(H / "Oracle.npz"),
            val_camera_sha256=digest(query),
            val_frames=frames.tolist(),
            train_tail=TAIL.tolist(),
            positive_depth_samples_tail_rest=counts,
            mask_sha256={name: digest(mask) for name, mask in areas.items()},
            projection="Project all positive finite TRAIN reference depths from half-pixel centres into known query cameras. Use minimum positive z per 160 x 120 pixel. No VAL depths, fitted transforms, predictions or image errors enter these masks.",
            regions="Tail support requires the closest projection from TRAIN 232–239 within max(0.02 m, 1% of nearest TRAIN z) of the nearest TRAIN projection. Tail_shared also has non-tail support within tolerance. Tail_only lacks that support. Other is the complement of tail and includes unsupported pixels. Unsupported has no projected TRAIN samples.",
            metrics="RGB [0,1], pixel errors averaged over channels. Pooled PSNR uses all masked pixels and 1e-8 MSE floor. Mean view metrics give equal weight to each nonempty view. Empty supports have blank scores. The same VAL view can contain multiple regions.",
            limits="Spatial co-visibility proxy only. Point projection can leave holes and misses occlusion by unseen surfaces. Tail_only does not imply causal attribution. TRAIN views overlap, and camera updates and Gaussian optimization affect the whole scene.",
        ),
    )


if __name__ == "__main__":
    main()
