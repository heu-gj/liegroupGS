"""Lock direct long-baseline measurements and report their feasibility."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import sys

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SCRIPTS / p) for p in ("step12b", "step9_2", "step9_1")] + [str(SCRIPTS)]

import cv2
import numpy as np
import torch
from campaign import SCENES, STEP9_1, load_data, read
from common import ROOT, sha, write_json
from src.cameras.se3 import inverse, se3_log
from step9_prepare import connectivity, measure_edges

BASE = "26196f826a2413ef7f8decac73dc0d80958ee14b"
NAME = "step12C_horizon_aligned_deeplie_refinement_v1"
RESULTS = ROOT / "results" / NAME
OUTPUTS = ROOT / "outputs" / NAME
FIGURES = ROOT / "figures" / NAME
HORIZONS = (5,8,10)
METHODS = ("P0","P1","P2","P3")


def table(name, rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (RESULTS/f"{name}.csv").open("w",newline="") as file:
        writer=csv.DictWriter(file,keys,lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def historical():
    lock=read(STEP9_1/"protocol_lock.json")
    val=read(STEP9_1/"val_pose_evaluation_protocol.json")
    if sha(STEP9_1/"val_pose_evaluation_protocol.json")!=lock["val_protocol_sha256"]:
        raise ValueError("Step9 VAL protocol has changed")
    return lock,val,load_data(lock)


def pose_free(ds, split):
    keys=("frame_id","trajectory_id","trajectory_frame","split","rgb","depth")
    if any(f["split"]!=split for f in ds.frames):
        raise ValueError("Unexpected split")
    return dict(K=ds.metadata["K"],width=ds.width,height=ds.height,
                frames=[{k:f[k] for k in keys} for f in ds.frames])


def graph_rows(scene,split,frames,local,long):
    tracks=defaultdict(list)
    for f in frames:
        tracks[f["trajectory_id"]].append(f)
    rows=[]
    for group,edges in (("local",local),("long",long),("consolidated",local+long)):
        for track,fs in sorted(tracks.items()):
            es=[e for e in edges if e["trajectory_id"]==track]
            pairs=[(e["frame_i"],e["frame_j"]) for e in es]
            sizes=connectivity(fs,pairs)
            rows.append(dict(scene=scene,split=split,graph=group,trajectory=track,nodes=len(fs),edges=len(es),
                             components=len(sizes),largest_component=max(sizes),component_sizes=" ".join(map(str,sizes)),
                             isolated_nodes=sizes.count(1),nodes_with_edges=len({v for pair in pairs for v in pair}),
                             **{f"offset{k}":sum(e["temporal_offset"]==k for e in es) for k in (1,2,3,*HORIZONS)}))
    return rows


def posthoc(data, graphs):
    rows=[]
    for s in SCENES:
        val=data[s][0]["val"]
        ids={f["frame_id"]:j for j,f in enumerate(val.frames)}
        gt=torch.tensor(np.stack([val.camera(i) for i in range(len(val))]),dtype=torch.float64)
        for e in graphs["val"][s]["edges"]:
            z=torch.as_tensor(e["T_ij_obs"],dtype=torch.float64)
            true=inverse(gt[ids[e["frame_i"]]]) @ gt[ids[e["frame_j"]]]
            d=inverse(true) @ z
            log=se3_log(d)
            rows.append(dict(scene=s,trajectory=e["trajectory_id"],k=e["temporal_offset"],edge_id=e["edge_id"],
                translation_error_m=float(d[:3,3].norm()),translation_log_error_m=float(log[:3].norm()),
                rotation_error_deg=float(torch.rad2deg(log[3:].norm())),inliers=e["inliers"],reprojection_rmse_px=e["rmse"]))
    table("long_baseline_gt_diagnostic",rows)


def prepare(reference):
    lock,val_protocol,data=historical()
    if sha(reference)!=val_protocol["rgbd"]["step5a_protocol_sha256"]:
        raise ValueError("Incorrect Step5A reference")
    cfg=read(reference)
    cfg["pairs"]["offsets"]=list(HORIZONS)
    RESULTS.mkdir(parents=True,exist_ok=True)
    OUTPUTS.mkdir(parents=True,exist_ok=True)
    graphs=defaultdict(dict)
    statistics, components = [], []
    screen={}
    for s in SCENES:
        datasets,old_train,old_val,obs=data[s]
        screen[s]={}
        for split,old in (("train",old_train),("val",old_val)):
            cv2.setNumThreads(val_protocol["rgbd"]["opencv_threads"])
            cv2.setRNGSeed(val_protocol["rgbd"]["opencv_rng"])
            ds=datasets[split]
            graph,attempts=measure_edges(ds.root,pose_free(ds,split),cfg,split)
            edges=graph["edges"]
            graphs[split][s]=dict(**graph,attempts=attempts,base_graph_sha256=obs[split]["sha256"])
            tracks=Counter(e["trajectory_id"] for e in edges)
            screen[s][split]=dict(candidates=len(attempts),accepted=len(edges),covered_tracks=len(tracks),
                                  by_horizon=graph["by_offset"],covered_track_ids=sorted(tracks))
            for r in attempts:
                statistics.append(dict(scene=s,**r))
            components.extend(graph_rows(s,split,ds.frames,old["edges"],edges))
        a,b=screen[s]["train"],screen[s]["val"]
        screen[s]["feasible"]=b["accepted"]>=8 and b["covered_tracks"]>=2 and a["accepted"]>0
        print(s,screen[s],flush=True)
    digests={}
    for split in ("train","val"):
        path=RESULTS/f"long_baseline_{split}_edges.json"
        write_json(path,graphs[split])
        digests[split]=sha(path)
    table("long_baseline_edge_statistics",statistics)
    table("graph_connectivity",components)
    write_json(RESULTS/"protocol_lock.json",dict(base=BASE,scenes=SCENES,step9_lock_sha256=sha(STEP9_1/"protocol_lock.json"),
        horizons=HORIZONS,methods=METHODS,feasibility="VAL at least 8 edges across at least 2 trajectories; nonempty TRAIN for calibration",
        measurement=dict(full_config=cfg,step5a_protocol_sha256=sha(reference),opencv=cv2.__version__,
                         rng_seed=val_protocol["rgbd"]["opencv_rng"],threads=val_protocol["rgbd"]["opencv_threads"],
                         source="Step9 measure_edges, independent RGB-D endpoint PnP, pose-stripped TRAIN/VAL separated"),
        long_edge_sha256=digests,screen=screen,GT_used_for_edge_selection_or_weights=False,
        optimization=dict(smoke_steps=30,formal_steps=300,local_weight="Step9 locked lambda_geo", long_gradient_budget=.05,
            calibration="For each cell, first 8 distinct TRAIN cameras incident to a long edge in locked photometric order. "
                         "Compare per-camera 6-vector blocks of the corresponding full long-graph factor gradient and the "
                         "individual camera photo gradient at historical noisy TRAIN poses with the frozen G1 map. "
                         "Match medians. No observations retuned.",
            optimizer="Step9 right-local Adam, same translational/rotational step sizes and correction caps",
            frozen_gaussians="Step9 G1 final checkpoint for each cell",start="Step9 noisy VAL cameras identical SHA-256"),
        decision=dict(pairing="P3 compared separately against P2, P1 and P0. Thresholds remain 5/9 and 2 scenes.",
                      pose="Both RMSE improve in at least 5 cells and their mean paired changes both improve in at least 2 scenes.",
                      rendering="At least two estimated-camera metrics improve in at least 5 cells.",
                      rpe="Flag systematic degradation if the mean relative increase exceeds 3% and a majority of completed cells "
                          "worsen for either component at any k=5/8/10. Threshold fixed before VAL scoring.",
                      incomplete="The nine-cell criterion cannot establish success if the experiment is incomplete."),
        test_access=False,no_gaussian_or_prior_updates=True))
    posthoc(data,graphs)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--step5a",type=Path,required=True)
    prepare(p.parse_args().step5a)
