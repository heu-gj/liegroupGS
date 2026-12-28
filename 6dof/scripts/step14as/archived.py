"""A standalone, frozen radius-only baseline on genuine Step14A trajectory summaries.

Prediction reads a single VGGT-only field. Archived GT-dependent diagnostics are
read by the scorer and the TRAIN supervision path only, never the predictor.
"""
import csv
from pathlib import Path

import numpy as np

from step14a import assets
from step14a.assets import read, require, sha, write
from . import NAME, SOURCE
from .scale import Target, crossfit, gate, predict, score_scales

AUDIT_SHA = "ea4a789adec8bc3c9315d5687720f6d1072a8ce8dbc3ace1d9833f2d04ba7884"
REVIEW_SHA = "432a38b3005cf9ee19fdd894fd9a9b1788326b83b34ce525e15101c717da5531"
COLUMNS = ("log_radius_vggt_native",)


def features(rows):
    # This radius uses only raw, centered camera positions, independent of GT.
    return {k: {COLUMNS[0]: float(np.log(r["rms_radius_vggt_native"]))} for k, r in rows.items()}


def archived_target(row):
    """Reconstruct the scalar-only error curve from Step14A sufficient statistics.

    SE3 offset d1 = mean(g) - Q mean(x), Sim3 offset ds = mean(g) - s Q mean(x).
    They used the same rotation Q. Use offsets only to evaluate squared errors.
    No alignment, fitted scale or transform is applied to any prediction.
    """
    rigid, sim = row["se3_diagnostic"], row["sim3_diagnostic"]
    require(sim and abs(sim["scale_to_gt"]-1) > 1e-6, "Insufficient archived statistics")
    np.testing.assert_allclose(rigid["rotation"], sim["rotation"], rtol=0, atol=1e-12)
    qx = (np.array(rigid["offset_m"]) - sim["offset_m"]) / (sim["scale_to_gt"]-1)
    y = qx + rigid["offset_m"]
    a = float(row["rms_radius_vggt_native"]**2 + qx @ qx)
    c = float(row["rms_radius_gt_m"]**2 + y @ y)
    b = .5*(a+c-row["raw"]["translation_rmse_m"]**2)
    return Target(a, b, c)


def audit(root):
    folder = root / "results" / assets.NAME
    source, control = folder/"vggt_scale_audit.json", folder/"scale_review_train_only.json"
    require((sha(source),sha(control)) == (AUDIT_SHA, REVIEW_SHA), "Step14A records changed")
    entry, _ = assets.history(root)
    rows, previous = read(source), read(control)["paths"]
    require(set(rows["TRAIN"]) == set(previous) == set(entry["split"]["train"])
            and set(rows["VAL"]) == set(entry["split"]["val"]), "Unexpected trajectories")
    train = {k: archived_target(r) for k,r in rows["TRAIN"].items()}
    for k,t in train.items():
        np.testing.assert_allclose(t.projection, previous[k]["own_projection_scale"], atol=1e-10, rtol=0)
        np.testing.assert_allclose(np.sqrt(t.squared_error(previous[k]["held_out_train_scale"]))*1e3,
                                   previous[k]["held_out_train_rmse_mm"], atol=1e-7, rtol=0)
    return rows, train, entry


def derive(root, out):
    rows, train, entry = audit(root)
    fit = crossfit(features(rows["TRAIN"]), train, COLUMNS, entry["split"]["train"])
    decision = gate(fit, train)
    write(out/"radius_model.json", fit)
    write(out/"radius_train_only_gate.json", decision)
    # Fix *all* scales, including VAL, before accessing VAL scoring statistics.
    val_radius = predict(fit["final"], features(rows["VAL"]))
    locked = {"TRAIN": {"B0": dict.fromkeys(train,1.), "B0-S":fit["oof_shared"], "B0-R":fit["oof_learned"]},
              "VAL": {"B0":dict.fromkeys(val_radius,1.), "B0-S":dict.fromkeys(val_radius,fit["final"]["shared"]),
                      "B0-R":val_radius}}
    write(out/"frozen_scales.json", locked)
    scores = {}
    paths = []
    for s in ("TRAIN","VAL"):
        target = train if s == "TRAIN" else {k: archived_target(r) for k,r in rows[s].items()}
        scores[s] = {m:score_scales(target, z) for m,z in locked[s].items()}
        for k in sorted(target):
            paths.append(dict(split=s, trajectory=k, **{m+"_scale":z[k] for m,z in locked[s].items()},
                              **{m+"_rmse_mm":z["per_path_mm"][k] for m,z in scores[s].items()}))
    with (out/"paired_radius.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=paths[0].keys(),lineterminator="\n")
        w.writeheader()
        w.writerows(paths)
    result = dict(source_commit=SOURCE, source_audit_sha256=AUDIT_SHA, source_review_sha256=REVIEW_SHA,
                  scope="historical summary replay, no new VGGT or correction training",
                  cell=assets.CELL, first_frame_fixed=True, raw_one_native_unit_as_one_meter=True,
                  sole_predictor="log centered VGGT camera radius in native units",
                  target="log TRAIN first-frame projection scalar",
                  verification="all 14 archived projection scalars and held-out errors reproduced",
                  train_only_double_criterion=decision["passed"], controls_main_experiment=False,
                  scoring="post-freeze scalar error from raw MSE, radii and common-rotation fit offsets",
                  scores=scores)
    write(out/"radius_results.json",result)
    return result


if __name__ == "__main__":
    base = Path(__file__).resolve().parents[2]
    dest = base / "results" / NAME / "radius_ablation"
    result = derive(base,dest)
    for s,methods in result["scores"].items():
        for m,values in methods.items():
            print(s,m,{k:v for k,v in values.items() if k!="per_path_mm"})
