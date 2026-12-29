"""Freeze complete prediction banks without opening the supervision array."""

import sys
from .inference import load, refine
from .plan import *
import torch
from .train import named, steps


def raw():
    p = W / "data.npz"
    assert sha(p) == read(R / "data.json")["file"]["sha256"]
    with np.load(p) as z:
        return z["pose"].reshape(3, 14, 15, 4, 4), z["visual"].reshape(3, 14, 15, 8)


def checkpoint(phase, m, k):
    src = ("pilotD" if m in PILOT_D else "pilotE") if phase == "pilot" else phase
    return next(
        x
        for x in read(R / ("weights_" + src + ".json"))[m]["checkpoints"]
        if x["step"] == k
    )


@torch.no_grad()
def run(section):
    torch.backends.cuda.matmul.allow_tf32 = False
    x, v = raw()
    bank = {}
    meta = []

    def append(phase, method, k, d, p, g):
        key = f"{phase}_{method}_{k}_{DOMAINS[d]}"
        assert key + "__pose" not in bank
        p = p.reshape(210, 4, 4)
        assert np.isfinite(p).all()
        np.testing.assert_allclose(np.linalg.det(p[:, :3, :3]), 1, atol=1e-5)
        if method != "S5":
            np.testing.assert_allclose(x[d, :, 0], p[::15], atol=1e-7, rtol=0)
        gate = g.reshape(210, 2)
        assert np.isfinite(gate).all() and gate.min() >= 0 and gate.max() <= 1
        bank[key + "__pose"] = p
        bank[key + "__gate"] = gate
        bank[key + "__fold"] = np.repeat(folds(phase), 15)
        meta.append(
            dict(
                phase=phase,
                method=method,
                step=k,
                domain=DOMAINS[d],
                key=key,
                pose_sha=digest(p),
                gate_sha=digest(gate),
            )
        )

    for phase in (["pilot", "oof"] if section == "outer" else [section]):
        mix = phase == "mix"
        domains = range(3) if mix else [0]
        for d in domains:
            append(phase, "A0", 1000, d, x[d], np.ones((210, 2)))
        if not mix:
            assert (
                sha(E / "poses.npz") == read(ER / "pose_seal.json")["poses"]["sha256"]
            )
            append(
                phase,
                "A1",
                1000,
                0,
                np.load(E / "poses.npz")["C1-R3"],
                np.ones((210, 2)),
            )
            assert sha(E / "S5.npz") == read(ER / "S5_init.json")["scene_sha"]
            append(
                phase, "S5", 1000, 0, np.load(E / "S5.npz")["c2w"], np.ones((210, 2))
            )
        for m in (["M0"] + named("mix") if mix else named(phase)):
            for k in steps(phase, m):
                ck = (
                    checkpoint("oof", "F3", 1000)
                    if m == "M0"
                    else checkpoint(phase, m, k)
                )
                model = load(ck["path"], ck["sha256"], fold="all")
                assert not any(p.requires_grad for p in model.parameters())
                for d in domains:
                    tx = torch.as_tensor(x[d], device="cuda")
                    tv = torch.as_tensor(v[d], device="cuda", dtype=torch.float32)
                    test = folds(phase)
                    # Repeat visual inputs only. Select exactly the excluded tracks.
                    a, b, c = model.output(
                        tx.expand(model.b, -1, -1, -1, -1),
                        tv.expand(model.b, -1, -1, -1),
                    )
                    held = np.maximum(test, 0)
                    pred = a.cpu().numpy()[held, np.arange(14)]
                    gate = c.cpu().numpy()[held, np.arange(14)]
                    if m in ["D1", "D1M"]:
                        np.testing.assert_array_equal(
                            pred[..., :3, 3], x[d, ..., :3, 3]
                        )
                    if m == "D2":
                        np.testing.assert_array_equal(
                            pred[..., :3, :3], x[d, ..., :3, :3]
                        )
                    append(phase if k == 1000 else "stability", m, k, d, pred, gate)
    p = W / (section + "_bank.npz")
    if p.exists():
        with np.load(p) as z:
            assert set(z.files) == set(bank)
            for name, a in bank.items():
                np.testing.assert_array_equal(a, z[name])
    else:
        with p.open("xb") as f:
            np.savez(f, **bank)
    write(R / (section + "_seal.json"), dict(**artifact(p), rows=meta))
    print("sealed", section, len(meta))
    if section == "full":
        allrows = []
        arrays = {}
        for part in ["outer", "mix", "full"]:
            doc = read(R / (part + "_seal.json"))
            assert sha(doc["path"]) == doc["sha256"]
            allrows += doc["rows"]
            with np.load(doc["path"]) as z:
                assert not set(arrays) & set(z.files)
                arrays.update(dict(z))
        np.testing.assert_array_equal(
            arrays["mix_M0_1000_high__pose"], arrays["oof_F3_1000_high__pose"]
        )
        p = W / "predictions.npz"
        with p.open("xb") as f:
            np.savez(f, **arrays)
        write(
            R / "prediction_seal.json",
            dict(
                **artifact(p),
                rows=allrows,
                training_data=sha(R / "data.json"),
                prior=sha(ER / "weights.json"),
            ),
        )
        print("complete", len(allrows))


if __name__ == "__main__":
    run(sys.argv[1])
