"""Audit the five learned core heads at the locked endpoint. No parameter updates."""

import sys
import torch
from step14a.metrics import errors
from step14e1.sim3 import Similarity
from .common import *
from .plan import CONFIG, folds
from .train import identity
from .inference import load
from .data import get_data, supervision, relative, radius

CORE = ["A0", "A2", "A3", "A4", "F2", "F3"]


def inputs():
    paths = [
        R / p
        for p in [
            "plan.json",
            "folds.json",
            "numerical.json",
            "history.json",
            "data.json",
        ]
    ]
    for m in CORE[1:]:
        paths.extend(
            W / "pilot" / m / p for p in ["1000.pt", "curve.npy", "record.json"]
        )
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def summary(a):
    return np.sqrt(np.mean(a**2, 0)).tolist()


@torch.no_grad()
def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    data = get_data()
    doc = read(R / "data.json")
    assert doc["held_gt_nan_invariance"] and doc["right_log_exp_max"] < 1e-5
    assert all(doc[k] == sha(R / (k + ".json")) for k in ["plan", "folds"])
    tests = read(R / "numerical.json")
    assert tests["d1_action_max_error"] < 1e-5
    for a, b in [("A3", "A4"), ("F2", "F3")]:
        assert CONFIG[a] == dict(CONFIG[b], kind="M")
        assert tests["models"][a]["trainable"] == tests["models"][b]["trainable"]
    X = data["pose"][0].reshape(14, 15, 4, 4)
    V = data["visual"][0].reshape(14, 15, 8)
    gt = data["gt"]
    labels = folds("pilot")
    assert np.array_equal(labels, np.arange(14) % 3)
    maps = []
    for f in range(3):
        tr, te, y, p = supervision(data, "pilot", f)
        masked = dict(data, gt=gt.copy())
        masked["gt"].reshape(14, 15, 4, 4)[te] = np.nan
        _, _, yy, pp = supervision(masked, "pilot", f)
        assert pp == p
        np.testing.assert_array_equal(y, yy)
        assert set(tr).isdisjoint(te) and len(tr) + len(te) == 14
        maps.append(
            Similarity(p["scale"], np.array(p["rotation"]), np.array(p["translation"]))
        )
    sealed = R / "prediction_seal.json"
    if sealed.exists():
        assert sha(W / "predictions.npz") == read(sealed)["sha256"]
    records = []
    for m in CORE:
        if m == "A0":
            pred = np.broadcast_to(X, (3,) + X.shape)
            g = None
        else:
            z = tests["models"][m]
            assert z["initial_zero"] and min(z["grad_second"].values()) > 0
            rec = read(W / "pilot" / m / "record.json")
            assert rec["scripts"] == identity() and rec["data"] == sha(R / "data.json")
            assert rec["steps"] == 1000 and rec["folds"] == [0, 1, 2]
            assert rec["held"] == [
                np.flatnonzero(labels == f).tolist() for f in range(3)
            ]
            assert sha(rec["curve"]["path"]) == rec["curve"]["sha256"]
            trace = np.load(rec["curve"]["path"])
            assert trace.shape == (1000, 3, 15) and np.isfinite(trace).all()
            ck = rec["checkpoints"][-1]
            assert ck["step"] == 1000
            net = load(ck["path"], ck["sha256"], fold="all")
            pred, _, g = net.output(
                torch.tensor(X, device="cuda").expand(3, -1, -1, -1, -1),
                torch.tensor(V, dtype=torch.float32, device="cuda").expand(
                    3, -1, -1, -1
                ),
            )
            pred, g = pred.cpu().numpy(), g.cpu().numpy()
            assert np.isfinite(g).all() and g.min() >= 0 and g.max() <= 1
        np.testing.assert_allclose(np.linalg.det(pred[..., :3, :3]), 1, atol=1e-5)
        final = pred[labels, np.arange(14)]
        np.testing.assert_array_equal(final[:, 0], X[:, 0])
        if sealed.exists():
            with np.load(W / "predictions.npz") as bank:
                np.testing.assert_array_equal(
                    final.reshape(210, 4, 4), bank[f"pilot_{m}_1000_high__pose"]
                )
        fit = []
        held = np.empty((210, 2))
        for f, mp in enumerate(maps):
            x = mp.poses(pred[f].reshape(210, 4, 4))
            t, r = errors(gt, x)
            errs = np.c_[t * 1000, r]
            take = np.repeat(labels == f, 15)
            held[take] = errs[take]
            fit.append(errs[~take])
            for part, mask in [("fit", ~take), ("held", take)]:
                a, b = summary(errs[mask])
                records.append(
                    dict(
                        method=m,
                        fold=f,
                        part=part,
                        n=int(mask.sum()),
                        t_mm=a,
                        r_deg=b,
                        train_scale=mp.scale,
                    )
                )
        if m == "A0":
            base = held.copy()
        a, b = summary(np.concatenate(fit))
        records.append(dict(method=m, fold="all", part="fit", n=420, t_mm=a, r_deg=b))
        a, b = summary(held)
        u = relative(X)[..., :3, 3].reshape(14, -1)
        d = relative(final)[..., :3, 3].reshape(14, -1) - u
        radial = np.sum((u * d).sum(1) ** 2 / (u * u).sum(1))
        o = dict(
            method=m,
            fold="all",
            part="held",
            n=210,
            t_mm=a,
            r_deg=b,
            ratio=np.median(radius(relative(final)) / radius(relative(X))),
            nonradial_fraction=1 - radial / (d * d).sum() if m != "A0" else None,
        )
        if m.startswith("F"):
            gate = g[labels, np.arange(14)][:, 1:].reshape(-1, 2)
            for j, k in enumerate(["t", "r"]):
                o[k + "_gate_mean"] = gate[:, j].mean().item()
                o[k + "_gate_sd"] = gate[:, j].std().item()
        records.append(o)
        print(m, np.round([*summary(np.concatenate(fit)), a, b, o["ratio"]], 5))
        tail = np.isin(data["ids"], np.arange(232, 240))
        assert tail.sum() == 8
        for part, sel in [("other202", ~tail), ("last8", tail)]:
            t, r = summary(held[sel])
            records.append(
                dict(
                    method=m,
                    fold="all",
                    part=part,
                    n=int(sel.sum()),
                    t_mm=t,
                    r_deg=r,
                    worse_t=int((held[sel, 0] > base[sel, 0] + 1e-4).sum()),
                    worse_r=int((held[sel, 1] > base[sel, 1] + 1e-6).sum()),
                )
            )
    table("pilot_core.csv", records)
    write(
        R / "pilot_review.json",
        dict(
            inputs=inputs(),
            scripts=identity(),
            csv=sha(R / "pilot_core.csv"),
            checked_against_seal=sealed.exists(),
            prior=read(R / "history.json")["prior_exposure"],
            purpose="Numerical integrity only. Read pilot_acceptance.md before assigning any further folds. Never select a model from held scores.",
        ),
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        doc = read(R / "pilot_review.json")
        assert doc["inputs"] == inputs() and doc["scripts"] == identity()
        assert doc["csv"] == sha(R / "pilot_core.csv")
    else:
        main()
