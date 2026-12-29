"""Check every optimizer trace and checkpoint before allowing its use."""

import sys
from .train import *


def collect(section):
    phase = "pilot" if section.startswith("pilot") else section
    methods = {"pilotD": PILOT_D, "pilotE": PILOT_E}.get(section, named(phase))
    curves = []
    rows = []
    grads = []
    archive = {}
    for m in methods:
        entry = directory(phase, m) / "record.json"
        item = read(entry)
        assert item["scripts"] == identity() and item["data"] == sha(R / "data.json")
        assert item["folds"] == (
            [0] if phase == "smoke" else np.unique(folds(phase)).tolist()
        )
        assert [c["step"] for c in item["checkpoints"]] == steps(phase, m)
        for rec in [item["curve"], *item["checkpoints"]]:
            assert sha(rec["path"]) == rec["sha256"]
        for rec in item["checkpoints"]:
            o = torch.load(rec["path"], map_location="cpu", weights_only=True)
            assert o["phase"] == phase and o["method"] == m and o["config"] == CONFIG[m]
            assert all(v.isfinite().all() for v in o["state"].values())
            assert o["folds"] == item["folds"] and rec["step"] == o["step"]
        archive[m] = dict(
            **{k: v for k, v in item.items() if k != "gradients"},
            record=artifact(entry)
        )
        c = np.load(item["curve"]["path"])
        assert c.shape == (item["steps"], len(item["folds"]), 15)
        assert (
            np.isfinite(c).all()
            and (c[:, :, 0] > 0).all()
            and c[:, :, 14].min() >= 0
            and c[:, :, 14].max() <= 1
        )
        grads.extend(dict(phase=phase, method=m, **g) for g in item["gradients"])
        for j, f in enumerate(item["folds"]):
            count = len(item["folds"])
            rows.append(
                dict(
                    phase=phase,
                    method=m,
                    fold=f,
                    steps=len(c),
                    start=c[0, j, 0],
                    last=c[-1, j, 0],
                    last100=c[-100:, j, 0].mean(),
                    min_grad=c[:, j, 13].min(),
                    max_grad=c[:, j, 13].max(),
                    gate_start=c[0, j, -1],
                    gate_last=c[-1, j, -1],
                    joint_batch_seconds=item["train_s"],
                    batch_models=count,
                    peak_mib=item["peak_mib"],
                )
            )
            for k, r in enumerate(c[:, j], 1):
                if phase not in ("smoke", "full") and k > 1 and k % 20:
                    continue
                curves.append(
                    dict(
                        method=m,
                        fold=f,
                        step=k,
                        **dict(
                            zip(
                                [
                                    "total",
                                    *TERMS,
                                    *["k" + str(v) for v in LAGS],
                                    "grad",
                                    "gate",
                                ],
                                r,
                                strict=True,
                            )
                        )
                    )
                )
    table("training_" + section + ".csv", rows)
    table("curves_" + section + ".csv", curves)
    if grads:
        table("gradients_" + section + ".csv", grads)
    if section == "full":
        old = []
        for source in ["pilotD", "pilotE"]:
            old.extend(
                list(csv.DictReader((R / ("gradients_" + source + ".csv")).open()))
            )
        table("gradients.csv", old + grads)
    write(R / ("weights_" + section + ".json"), archive)
    print(
        section,
        len(rows),
        "models",
        sum(z["steps"] for z in rows),
        "steps",
        len(curves),
        "logged",
    )


if __name__ == "__main__":
    for section in sys.argv[1:]:
        collect(section)
