"""Assemble disjoint pose-only inputs. C labels remain unopened here."""

from .common import *
from step14e1.paths import train_ids, split


def main():
    history = read(R / "history.json")
    routes = read(R / "routes.json")
    new_rows = {
        int(x["frame_id"]): x for x in csv.DictReader((R / "routes_frames.csv").open())
    }
    labels = {}
    preds = {}
    index = []
    sources = {}
    raw = read(OLD / "results/step14E1/vggt_high.json")
    for k, n in SETS.items():
        if k == "A":
            archive = history["A_pose_cache"]
            truth = history["A_gt_cache"]
            with np.load(checked(archive)) as z:
                ids, p = z["ids"], z["c2w"]
            np.testing.assert_array_equal(ids, train_ids())
            old = sorted(split()["split"]["train"])
            images = raw["inputs"]
        else:
            run = read(R / f"vggt_{k}.json")
            archive = run["output"]
            with np.load(checked(archive)) as z:
                ids, p = z["ids"], z["c2w"]
            assert run["order"] == digest(ids)
            images = run["images"]
            origin = routes["sets"][k]
            assert origin["rgb"] == run["input"] and run["scene_forwards"] == 1
            truth = origin["gt"]
            for x in images:
                row = new_rows[x["id"]]
                assert (
                    x["rgb_sha256"] == row["native_rgb_sha256"]
                    and x["track"] == row["track"]
                )
        assert len(set(ids)) == n * 15 == len(images)
        np.testing.assert_array_equal(ids, [x["id"] for x in images])
        assert p.shape == (n * 15, 4, 4) and np.isfinite(p).all()
        np.testing.assert_allclose(np.linalg.det(p[:, :3, :3]), 1, atol=1e-5)
        for i, x in enumerate(images):
            index.append(
                dict(
                    dataset=k,
                    track=f"{k}{i//15:02d}",
                    source_track=old[i // 15] if k == "A" else x["track"],
                    within=i % 15,
                    frame=int(ids[i]),
                    png_sha256=x.get("sha256", x.get("png_sha256")),
                    c2w_sha256=digest(p[i]),
                )
            )
        sources[k] = dict(poses=archive, reference=truth, order=digest(ids))
        if k == "C":
            sources[k]["sealed_input"] = save(W / "test_input.npz", ids=ids, pose=p)
            continue
        with np.load(checked(truth)) as z:
            np.testing.assert_array_equal(ids, z["ids"])
            g = z["c2w"]
        assert g.shape == p.shape
        labels[k + "_gt"] = g
        preds[k + "_pose"] = p
        preds[k + "_ids"] = ids
    assert len(set(x["frame"] for x in index)) == 690
    table("frame_manifest.csv", index)
    inputs = save(W / "train.npz", **labels, **preds)
    write(
        R / "sources.json",
        dict(
            sources=sources,
            train=inputs,
            frames=sha(R / "frame_manifest.csv"),
            manifest=sha(R / "routes.json"),
            plan=sha(R / "plan.json"),
        ),
    )


if __name__ == "__main__":
    main()
