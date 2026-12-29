"""After sealing only, contrast training and held errors of the same fold models."""

import torch
from step14a.metrics import errors
from step14e1.sim3 import Similarity
from .predict import raw, checkpoint, load
from .common import *


@torch.no_grad()
def main():
    assert sha(W / "predictions.npz") == read(R / "prediction_seal.json")["sha256"]
    torch.backends.cuda.matmul.allow_tf32 = False
    x, v = raw()
    with np.load(W / "data.npz") as data:
        gt = data["gt"]
    maps = {
        row["fold"]: Similarity(
            row["mapping"]["scale"],
            np.asarray(row["mapping"]["rotation"]),
            np.asarray(row["mapping"]["translation"]),
        )
        for row in read(R / "folds.json")
        if row["phase"] == "oof"
    }
    ref = torch.tensor(x[0], device="cuda").expand(14, -1, -1, -1, -1)
    vis = torch.tensor(v[0], device="cuda", dtype=torch.float32).expand(14, -1, -1, -1)
    details = []
    summary = []
    for m in ["F2", "F3"]:
        for k in [100, 300, 600, 1000, 3000]:
            ck = checkpoint("oof", m, k)
            model = load(ck["path"], ck["sha256"], fold="all")
            pred = model.output(ref, vis)[0].cpu().numpy().reshape(14, 210, 4, 4)
            held = np.repeat(np.arange(14), 15)
            s = "oof" if k == 1000 else "stability"
            with np.load(W / "predictions.npz") as bank:
                np.testing.assert_allclose(
                    pred[held, np.arange(210)],
                    bank[f"{s}_{m}_{k}_high__pose"],
                    atol=1.0e-7,
                )
            agg = {"fit": [], "held": []}
            for fold, mapping in maps.items():
                for part, sel in [("fit", held != fold), ("held", held == fold)]:
                    t, r = errors(gt[sel], mapping.poses(pred[fold, sel]))
                    vec = np.stack([t * 1000, r], axis=1)
                    agg[part].append(vec)
                    rmse = np.sqrt((vec**2).mean(0))
                    details.append(
                        dict(
                            method=m,
                            step=k,
                            fold=fold,
                            part=part,
                            n=len(t),
                            t_mm=rmse[0],
                            r_deg=rmse[1],
                        )
                    )
            row = dict(method=m, step=k)
            for part, vec in agg.items():
                rmse = np.sqrt((np.concatenate(vec) ** 2).mean(0))
                row[part + "_mm"], row[part + "_deg"] = rmse
            summary.append(row)
    table("stability.csv", summary)
    table("stability_folds.csv", details)


if __name__ == "__main__":
    main()
