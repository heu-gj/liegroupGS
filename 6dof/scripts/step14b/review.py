"""Post-hoc diagnostics from the two immutable archives. No networks or training."""
import csv
from math import sqrt

import numpy as np

from step14a.assets import read, require, sha, write
from step14as import archived
from step14as.scoring import T, R, S, MT, MR, MS, RT, RR, RS
from . import ROOT, OLD, NAME, SOURCE, verify_archive

METHODS = ("B0-L", "B0-R", "B1", "B2", "B3")
RES, SCALE = "residual_rms_mm", "removable_rms_mm"
FIELDS = (T, R, S, MT, MR, MS, RES, SCALE)


def decompose(rmse_mm, shape, gt_radius_squared_mm):
    """Pythagorean decomposition of fixed-gauge position MSE for nonzero radii."""
    require(0 <= shape <= 2 and gt_radius_squared_mm > 0 and rmse_mm >= 0, "Invalid path")
    cosine = 1 - 0.5*shape**2
    floor = gt_radius_squared_mm * (1 - max(0., cosine)**2)
    diff = rmse_mm**2 - floor
    require(diff >= -1e-6, "Inconsistent metric and shape errors")
    return sqrt(floor), sqrt(max(diff, 0.))


def rows(name):
    with (OLD/name).open(newline="") as f:
        return list(csv.DictReader(f))


def save(dest, data):
    with dest.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def audit_logs():
    code = read(OLD/"protocol.json")["code_sha256"]
    require(all(sha(ROOT/f) == h for f, h in code.items()), "Step14A-S source drift")
    plan = read(OLD/"correction_protocol.json")
    pilot = read(OLD/"pilot_metrics.json")
    require(pilot["passed"] and read(OLD/"smoke_metrics.json")["passed"], "Missing training gates")
    weights, clipped = {}, {}
    spans = plan["motion_and_latent_horizons"]
    for m in ("B1", "B2", "B3"):
        smoke, log = [rows(f"{m}_{p}_training.csv") for p in ("smoke", "pilot")]
        require(len(smoke) == 100 and len(log) == 1000 and smoke == log[:100], "Log mismatch")
        clipped[m] = sum(float(x["gradient_before_clip"]) > plan["clip"] for x in log)
        weights[m] = {k: pilot["arms"][m]["calibration"]["weights"][k] / len(spans[m])
                      for k in ("motion", "latent")}
    return dict(verified_source_files=len(code), smoke_matches_pilot_prefix=True,
                pilot_steps_above_clip=clipped, supervision=spans, context=plan["context_horizons"],
                coefficient_per_active_span=weights,
                B3_over_B2_k1={k:v/weights["B2"][k] for k,v in weights["B3"].items()})


def audit_paths():
    old, _, _ = archived.audit(ROOT)
    replay = read(OLD/"per_frame_radius_replay.json")["direct_rmse_mm"]
    records, deleted, contributions = [], [], []
    result = {}
    for split in ("TRAIN","VAL"):
        data = rows(split.lower()+"_pose_metrics.csv")
        lookup = {(r["method"],r["trajectory"]):r for r in data}
        ids = sorted(old[split])
        result[split] = {}
        for m in METHODS:
            source = "B0-L" if m == "B0-R" else m
            group = []
            for i in ids:
                raw = lookup[source,i]
                require(int(raw["frames"]) == 15 and raw["split"] == split, "Unexpected path")
                z = {k:float(raw[k]) for k in (T,R,S,MT,MR,MS)}
                if m == "B0-R":
                    # R and L multiply the same positions by one positive factor per path.
                    # Relative translation RPE in mm cannot be inferred for R here.
                    z[T] = replay[split][i][m]
                    z[MT] = None
                target = archived.archived_target(old[split][i])
                z[RES], z[SCALE] = decompose(z[T],z[S],target.c*1e6)
                if m in ("B0-L","B0-R"):
                    expected = 1000*sqrt(max(0.,target.squared_error(target.projection)))
                    np.testing.assert_allclose(z[RES], expected, atol=1e-5, rtol=0)
                group.append(dict(split=split,trajectory=i,method=m,**z))
            records.extend(group)
            for drop in [None, *ids]:
                keep = [x for x in group if x["trajectory"] != drop]
                p = {k:sqrt(sum(x[k]**2 for x in keep)/len(keep)) if keep[0][k] is not None else None
                     for k in FIELDS}
                if drop is None:
                    result[split][m] = p
                    if m != "B0-R":
                        for k in (T,R,S,MT,MR,MS):
                            np.testing.assert_allclose(p[k],float(lookup[m,"ALL"][k]),atol=1e-8,rtol=0)
                else:
                    deleted.append(dict(split=split,excluded=drop,method=m,**p))
    val = result["VAL"]
    for ref in ("B0-L","B1"):
        a,b = val[ref],val["B2"]
        for k in (T,R,S):
            gain = a[k]**2-b[k]**2
            for i in sorted(old["VAL"]):
                path = {x["method"]:x for x in records if x["split"]=="VAL" and x["trajectory"]==i}
                part = (path[ref][k]**2-path["B2"][k]**2)/len(old["VAL"])
                contributions.append(dict(reference=ref,candidate="B2",trajectory=i,metric=k,
                                          mse_gain=gain,path_contribution=part,fraction=part/gain))
        result.setdefault("fraction_of_position_mse_gain",{})["B2_vs_"+ref] = {
            k:(a[k]**2-b[k]**2)/(a[T]**2-b[T]**2) for k in (RES,SCALE)}
    return result,records,deleted,contributions


def raw_bound():
    """Single local twist per non-reference frame, 4 x 50 mm per component."""
    p = read(OLD/"correction_protocol.json")
    require(p["update"]=="T @ Exp([rho,phi])", "Wrong group update")
    max_rms = sqrt(3 * 14/15)*4000*p["twist_units"]["translation_m"]
    base = read(OLD/"per_frame_radius_replay.json")["direct_rmse_mm"]
    return dict(max_rms_position_change_mm=max_rms,
                raw_as_metres_lower_bound_mm={
                    s:sqrt(sum(max(0.,x["B0"]-max_rms)**2 for x in rows.values())/len(rows))
                    for s,rows in base.items()})


def horizon_differences():
    x = {(r["trajectory"],int(r["k"]),r["method"]): r
         for r in rows("multihorizon_rpe.csv") if r["split"] == "VAL"}
    return [dict(trajectory=i,k=k,**{field:float(x[i,k,"B3"][field])-float(x[i,k,"B2"][field])
                                     for field in (RT,RR,RS)}) for i,k,m in sorted(x) if m=="B2"]


def main():
    verify_archive()
    result, paths, deleted, contrib = audit_paths()
    result.update(source=SOURCE, logs=audit_logs(),single_update_bound=raw_bound(),training_launched=False,
                  scope="Post-hoc review only. No VAL fit used for a prediction.")
    h = horizon_differences()
    dest = ROOT/"results"/NAME/"review"
    write(dest/"review.json",result)
    for filename, data in (("paths",paths),("leave_one_out",deleted),("contributions",contrib),
                           ("val_rpe_B3_minus_B2",h)):
        save(dest/(filename+".csv"),data)
    print(dest)


if __name__ == "__main__":
    main()
