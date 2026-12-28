"""Post-run checks on the sealed arrays, files and public tables. No label reads."""

from PIL import Image
import fitz
from .run import ARMS, RROOT, W, F, OUT, read, write, pd, np, sha
from .evaluate import frozen_arrays, METHODS, FIELDS, SPLITS, TOL


def table(key):
    return pd.read_csv(OUT / f"{key}.csv")


def main():
    arrays = frozen_arrays()
    assert len(arrays) == 38
    entries = read(OUT / "checkpoint_manifest.json")
    log = []
    for phase, n in [("smoke", 100), ("pilot", 1000)]:
        assert set(entries[phase]) == set(ARMS)
        for name, asset in entries[phase].items():
            assert asset["steps"] == n and sha(asset["path"]) == asset["sha"]
            data = table(f"{name}_{phase}")
            assert data.step.tolist() == list(range(1, n + 1))
            if n == 1000:
                assert table(f"{name}_smoke").equals(data.head(100))
            log.append(
                dict(
                    phase=phase,
                    method=name,
                    steps=n,
                    gpu=asset["gpu"],
                    concurrent_workers=asset["workers"],
                    seconds=asset["seconds"],
                    peak_MB=asset["peak_MB"],
                    clip_rate=asset["clip_fraction"],
                    max_post_clip=data.post.max(),
                    first_50_mean=data.total.head(50).mean(),
                    last_50_mean=data.total.tail(50).mean(),
                    checkpoint_sha=asset["sha"],
                    state_digest=asset["state"],
                )
            )
    pd.DataFrame(log).to_csv(OUT / "training_audit.csv", index=False)
    for key, name in [
        ("gradient", "gradient_diagnostics"),
        ("cosine", "gradient_cosine"),
    ]:
        for arm in ARMS:
            rows = table(name).query("method==@arm")
            assert set(rows.step) == {0, 100, 250, 500, 750, 1000}
            smoke = table("smoke_" + name).query("method==@arm").reset_index(drop=True)
            pd.testing.assert_frame_equal(
                smoke, rows[rows.step <= 100].reset_index(drop=True), check_exact=True
            )
    t = table("per_trajectory_metrics")
    z = table("scale_decomposition")
    assert np.allclose(
        z.translation_rmse_mm**2,
        z.removable_rms_mm**2 + z.residual_rms_mm**2,
        rtol=1e-10,
    )
    for split, n in zip(SPLITS, [14, 3]):
        rows = t[t.split == split]
        assert len(rows) == n * len(METHODS)
        pooled = table(split.lower() + "_pose_metrics").set_index("method")
        for metric in FIELDS:
            actual = rows.pivot(index="trajectory", columns="method", values=metric)
            np.testing.assert_allclose(
                (actual.pow(2).mean() ** 0.5).sort_index(), pooled[metric].sort_index()
            )
    stab = table("trajectory_stability")
    assert len(stab) == 3 * len(table("paired_comparison").query("split=='VAL'"))
    archived = pd.read_csv(RROOT / "per_trajectory_metrics.csv").query("split=='VAL'")
    rows = pd.concat([rows, archived], ignore_index=True)
    assert len(table("u_vs_r_comparison")) == 2 * 18 * 6
    deploy = read(OUT / "inference_manifest.json")
    assert set(deploy["models"]) == set(ARMS) and len(deploy["poses"]) == 36
    for item in deploy["models"].values():
        assert sha(item["checkpoint"]) == item["sha256"]
    for item in deploy["poses"].values():
        assert sha(item["path"]) == item["sha256"] and item["max_abs_first_c2w"] == 0
    for metric, sub in stab.groupby("metric"):
        vals = rows.pivot(index="trajectory", columns="method", values=metric)
        for omit, d in sub.groupby("omitted"):
            rms = vals.drop(omit).pow(2).mean() ** 0.5
            gain = rms.loc[d.reference].to_numpy() - rms.loc[d.candidate].to_numpy()
            np.testing.assert_allclose(gain, d.gain, atol=1e-10)
            np.testing.assert_allclose(
                100 * gain / rms.loc[d.reference].to_numpy(), d.percent, atol=1e-10
            )
            assert np.all((gain > TOL[metric]) == d.improves)
    latent = table("latent_statistics")
    assert len(latent) == 48 and (latent.latent_dim == 16).all()
    assert latent.noncollapsed.all() and latent.equivariance_passed.all()
    assert latent.min_rank.min() == 6 and latent.max_fd_abs.max() < 1e-6
    figs = {}
    for png in sorted(F.glob("*.png")):
        pdf = png.with_suffix(".pdf")
        with Image.open(png) as image:
            image.load()
            assert np.allclose(image.info["dpi"], 300, atol=0.01)
            size = image.size
        with fitz.open(pdf) as doc:
            assert doc.page_count == 1 and doc[0].get_drawings() and doc[0].get_text()
            images = len(doc[0].get_images())
            assert images == 0
        figs[png.stem] = dict(
            pixels=size,
            dpi=300,
            raster_objects_in_pdf=images,
            png=sha(png),
            pdf=sha(pdf),
        )
    assert len(figs) == 15
    angles = table("motion_direction")
    assert len(angles) == 19 * 19 * 6
    assert angles["direction_rms_deg"].between(0, 180).all()
    assert angles["rms_center_size_ratio"].gt(0).all()
    write(
        OUT / "result_checks.json",
        dict(
            sealed_exports=len(arrays),
            deployment_bundles=18,
            exact_deployment_replays=36,
            checkpoints=len(log),
            total_steps=sum(a["steps"] for a in log),
            prefix_replay=True,
            gradients_replayed=True,
            stability_rows=len(stab),
            latent_rows=len(latent),
            pooled_and_scale_identity=True,
            figures=figs,
        ),
    )
    print(
        len(log),
        "checkpoints,",
        len(stab),
        "deletion rows,",
        len(figs),
        "figure pairs verified",
    )


if __name__ == "__main__":
    main()
