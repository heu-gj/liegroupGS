"""CPU check on a textured plane. No Replica data, trained network or 3DGS."""
import json
from pathlib import Path

import numpy as np

from .cloud import fuse, unproject

H, W, F = 48, 64, 58.0
K0 = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1.0]])


def plane(cams, i, y, x):
    """Independent ray intersection with z - 0.13 x + 0.07 y = 3."""
    rays = np.stack([(x + 0.5 - W / 2) / F, (y + 0.5 - H / 2) / F, np.ones(len(x))], 1)
    rays = np.einsum("nij,nj->ni", cams[i, :3, :3], rays)
    center, normal = cams[i, :3, 3], np.array([-0.13, 0.07, 1.0])
    z = (3 - center @ normal) / (rays @ normal)
    p = center + z[:, None] * rays
    u, v = p[:, 0], p[:, 1]
    rgb = 0.5 + 0.45 * np.sin(np.stack([11 * u, 16 * v, 14 * u + 8 * v], 1))
    return p, z, rgb


def project(p, cams):
    q = np.einsum("...i,...ij->...j", p - cams[..., :3, 3], cams[..., :3, :3]) @ K0.T
    assert np.all(q[:, 2] > 0)
    return q[:, :2] / q[:, 2:] - 0.5


def splat(uv, rgb):
    """Weighted screen-space Gaussian average, with no opacity or occlusion model."""
    sums = np.zeros((H * W, 4))
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            x, y = (np.rint(uv).astype(int) + [dx, dy]).T
            ok = (x >= 0) & (x < W) & (y >= 0) & (y < H)
            d2 = (uv[:, 0] - x) ** 2 + (uv[:, 1] - y) ** 2
            weight = np.exp(-0.5 * d2[ok] / 0.6**2)
            for c in range(4):
                value = weight if c == 3 else weight * rgb[ok, c]
                sums[:, c] += np.bincount((y * W + x)[ok], value, minlength=H * W)
    return sums[:, :3] / np.maximum(sums[:, 3:], 1e-12), float(np.mean(sums[:, 3] > 0))


def main():
    t = np.linspace(-1, 1, 15)
    true = np.tile(np.eye(4), (15, 1, 1))
    true[:, 0, 3] = 0.3 * t
    raw = true.copy()
    raw[:, 0, 3] += 0.06 * np.sin(2 * np.pi * t)
    a = 0.015 * np.sin(3 * np.pi * t)
    raw[:, 0, 0] = raw[:, 2, 2] = np.cos(a)
    raw[:, 0, 2], raw[:, 2, 0] = np.sin(a), -np.sin(a)
    target = np.eye(4)
    target[:3, 3] = [0.015, 0.04, 0]
    i, y, x = np.indices((15, H, W)).reshape(3, -1)
    k = np.tile(K0, (15, 1, 1))
    p, z, rgb = plane(true, i, y, x)
    reference = plane(target[None], i[:H * W], y[:H * W], x[:H * W])[2]
    np.testing.assert_allclose(unproject(true, k, i, y, x, z), p, atol=1e-6)
    noisy = z * (1 + 0.012 * np.sin(2.3 * i) + np.random.default_rng(401).normal(0, 0.004, z.shape))
    merged, support = fuse(true, k, noisy.reshape(15, H, W), i, y, x)
    assert np.isfinite(merged).all() and np.all((support >= 0) & (support <= 6))
    assert np.any(support >= 2)
    np.testing.assert_allclose(merged[support < 2], noisy[support < 2], atol=1e-6)
    results = {}
    for name, source, active, depth in [
        ("raw", raw, raw, noisy),
        ("camera_only", raw, true, noisy),
        ("rebuild", true, true, noisy),
        ("rebuild_fused", true, true, merged),
    ]:
        xyz = unproject(source, k, i, y, x, depth)
        uv = project(xyz, target)
        rendered, coverage = splat(uv, rgb)
        results[name] = dict(
            source_median_px=float(np.median(np.linalg.norm(project(xyz, active[i]) - np.stack([x, y], 1), axis=1))),
            target_rmse_px=float(np.sqrt(np.mean(np.sum((uv - project(p, target)) ** 2, axis=1)))),
            target_rgb_mae=float(np.mean(np.abs(rendered - reference))),
            target_coverage=coverage,
        )
    assert results["camera_only"]["target_rgb_mae"] == results["raw"]["target_rgb_mae"]
    assert results["rebuild"]["source_median_px"] < 1e-5
    report = dict(
        scope="Synthetic CPU smoke only. Exact oracle correction, one plane, no VGGT, DeepLie, Replica or 3DGS training.",
        rendering="One unseen camera, normalized 2D Gaussian weights, sigma 0.6 px, full RGB [0,1] MAE including black holes. No visibility model.",
        controls="Before training, changing only source cameras leaves the target render of an unchanged cloud identical.",
        seed=401, views=15, size_wh=[W, H], points=len(z), fraction_supported=float(np.mean(support >= 2)),
        metrics=results,
    )
    out = Path(__file__).resolve().parents[2] / "results/step14E2D2/synthetic.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main()
