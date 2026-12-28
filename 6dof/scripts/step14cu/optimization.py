"""Derive full-TRAIN diagnostics from the fixed gradient probes, without scoring."""

from .run import OUT, ARMS, OLD, V0, W, sha, read, write, pd, np


def main():
    g = pd.read_csv(OUT / "gradient_diagnostics.csv")
    cos = pd.read_csv(OUT / "gradient_cosine.csv")
    cals = read(OUT / "gradient_calibration.json")
    manifest = read(OUT / "checkpoint_manifest.json")
    old = pd.read_csv(OLD / "gradient_diagnostics.csv").query("phase=='pilot' and k<=1")
    terms = [
        "pose",
        "motion",
        "latent",
        "reconstruction",
        "metric",
        "variance_floor",
        "corr",
    ]
    history = {}
    ratios = []
    for phase in ["smoke", "pilot"]:
        for n in ARMS:
            r = manifest[phase][n]
            assert sha(r["path"]) == r["sha"] and r["passed"]
            assert r["initial"] == read(OUT / "model_config.json")[n]["initial"]
            assert r["steps"] == (100 if phase == "smoke" else 1000)
            log = pd.read_csv(OUT / f"{n}_{phase}.csv")
            assert len(log) == r["steps"] and np.isfinite(log.values).all()
            assert log.post.max() < 1.00001
            c = cals[n]
            np.testing.assert_allclose(
                log.total, sum(log[k] * w for k, w in c["weights"].items()), rtol=5e-6
            )
            if phase == "smoke":
                continue
            if n in V0:
                match = pd.read_csv(OLD / f"{n[:4]}_pilot.csv")
                for col, original in [
                    ("total", "total"),
                    ("pre", "grad_before_clip"),
                    ("encoder", "encoder"),
                    ("head", "head"),
                ] + [(t, t) for t in terms]:
                    if n[2] == "G" and col in (
                        "encoder",
                        "reconstruction",
                        "variance_floor",
                        "latent",
                        "metric",
                    ):
                        continue
                    np.testing.assert_array_equal(log[col], match[original])
                hist = old[old.method == n[:4]].query(
                    "term not in ['translation','rotation']"
                )
                probe = g[g.method == n]
                merged = hist.merge(probe, on=["term", "step"], validate="one_to_one")
                assert len(merged) == (6 if n[2] == "G" else 14)
                np.testing.assert_allclose(
                    merged.gradient, merged.raw_y, rtol=1e-6, atol=1e-8
                )
                history[n] = dict(
                    all_1000_loss_and_gradient_rows=True,
                    full_train_pose_gradient=float(
                        merged.query("term=='pose' and step==1000").gradient.iloc[0]
                    ),
                    model_digest_match=r["historical_hash_match"],
                )
            for step in [0, 100, 250, 500, 750, 1000]:
                block = g[(g.method == n) & (g.step == step)].set_index("term")
                assert (block.loc[["translation", "rotation"], "raw"] > 0).all()
                np.testing.assert_allclose(
                    block.loc["pose", "loss"],
                    np.dot(
                        block.loc[["translation", "rotation"], "weight"],
                        block.loc[["translation", "rotation"], "loss"],
                    ),
                    rtol=2e-5,
                )
                np.testing.assert_allclose(
                    block.loc["total", "post_clip"],
                    min(1, block.loc["total", "raw"]),
                    atol=2e-6,
                )
                if step == 0:
                    base = cals[n]
                    target = (
                        base["gt"] ** 2
                        + base["gr"] ** 2
                        + 2 * base["gt"] * base["gr"] * base["cos"]
                    ) ** 0.5
                    np.testing.assert_allclose(
                        target, block.loc["pose", "raw"], rtol=2e-5
                    )
                vals = dict(
                    method=n,
                    step=step,
                    raw_t_to_r=block.at["translation", "raw"]
                    / block.at["rotation", "raw"],
                    weighted_t_to_r=block.at["translation", "weighted"]
                    / block.at["rotation", "weighted"],
                    t_r_cos=cos[
                        (cos.method == n)
                        & (cos.step == step)
                        & (cos.left == "translation")
                        & (cos.right == "rotation")
                    ]["cos"].iat[0],
                    penalty_over_pose=block.at["corr", "weighted"]
                    / block.at["pose", "weighted"],
                    raw_penalty_cos=block.at["corr", "cos_pose"],
                    signed_penalty_projection=block.at["corr", "weighted"]
                    * block.at["corr", "cos_pose"]
                    / block.at["pose", "weighted"],
                    cumulative_clip_rate=block.at["total", "clip_fraction"],
                )
                ratios.append(vals)
    pd.DataFrame(ratios).to_csv(OUT / "gradient_balance_diagnostics.csv", index=False)
    write(OUT / "training_replay.json", history)


if __name__ == "__main__":
    main()
