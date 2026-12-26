"""Read-only Step11B factor audit. Only synthetic inputs enter the solver."""
import argparse
import subprocess
from collections import defaultdict
import csv
from pathlib import Path
import sys

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SCRIPTS / name) for name in ("step9_2", "step9_1", "step11b")] + [str(SCRIPTS)]

import cv2
import numpy as np
from scipy.stats import spearmanr
import torch

from common import ROOT, sha, write_json
from formal import load_data, initial_priors
from priors import load_step6a, pose_index
from run_po3dgs_6dof import state_digest
from smoke import NAME as STEP9, read
from graph import Factors, METHODS, CONDITIONS, KINDS, components, huber_blocks, solve
from evaluation import rigid_align, collect_pose, pose_row, squared_error
from src.cameras.se3 import inverse, se3_exp, se3_log, rotation_geodesic
from step6B_multiview_geometry_v1.matches import pnp

BASE = "11be3b86f9edef9aaebc5e7bf24824a7d63d55c3"
NAME = "step11C_pose_graph_factor_audit_v1"
HISTORY = "step11B_deeplie_pose_graph_optimization_v1"
RESULTS = ROOT / "results" / NAME
FIGURES = ROOT / "figures" / NAME
FILES = ROOT / "results" / HISTORY
MOTION = ["rho_x_m", "rho_y_m", "rho_z_m", "phi_x_deg", "phi_y_deg", "phi_z_deg"]


def table(name, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with (RESULTS / f"{name}.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def source_audit(datasets, pnp_sha):
    links = {
        "step5a_pnp": ("scripts/rgbd_se3_pose_graph_pilot_v1/estimate_edges.py", 77, "Lift camera j depth into X_j and project to pixels i; PnP returns i-from-j."),
        "step9_observed_edge": ("scripts/step9_prepare.py", 143, "Historical Step9 passes j-camera points and i-image pixels to the reused PnP."),
        "pnp_implementation": ("scripts/step6B_multiview_geometry_v1/matches.py", 26, "Refines X_i = R X_j + t and stores [R,t] directly."),
        "step7_physical": ("scripts/step7a_constraints.py", 48, "Uses Log(Z_obs^-1 T_i^-1 T_j) with 0.05 m and 5 degree coordinate scales."),
        "step9_deeplie": ("scripts/step7a_constraints.py", 60, "Conjugates the right relative transform to world-left T_i Z_obs T_i^-1."),
        "step9_mlp": ("scripts/step9_1/downstream.py", 19, "Predicts from f(T_i) and right relative transform, passed to predict."),
        "step9_mlp_log": ("scripts/step9_1/priors.py", 55, "Applies the SE(3) log to the right relative matrix inside predict."),
        "pgo_physical": ("scripts/step11b/graph.py", 30, "Uses the same signed scaled physical residual and directly reuses both Step9 latent vector definitions."),
        "pgo_pose_update": ("scripts/step11b/graph.py", 130, "Parameterizes all free poses relative to their noisy initial T with right multiplication; smallest ID per actual graph component is fixed."),
        "pose_api": ("src/cameras/se3.py", 1, "OpenCV camera-to-world, column vectors, xi=[rho(m),phi(rad)], right-local T @ Exp(xi)."),
        "pgo_evaluation": ("scripts/step11b/evaluation.py", 13, "Translation Kabsch alignment with det +1, all poses of each trajectory together; RPE from relative transforms."),
    }
    checks = {}
    for scene, (ds, _, _, _) in datasets.items():
        inv_errors, axis_errors = [], []
        for f in ds["val"].frames:
            t = np.asarray(f["T_c2w"])
            inv_errors.append(np.max(np.abs(t @ np.asarray(f["T_w2c"]) - np.eye(4))))
            if "T_c2w_habitat_opengl" in f:
                axis_errors.append(np.max(np.abs(np.asarray(f["T_c2w_habitat_opengl"]) @ np.diag([1,-1,-1,1]) - t)))
        checks[scene] = dict(camera_inverse_max_abs=float(max(inv_errors)),
                             stored_opengl_to_cv_max_abs=float(max(axis_errors)) if axis_errors else None,
                             declared=ds["val"].metadata.get("coordinate_convention"))
    write_json(RESULTS / "coordinate_convention_audit.json", dict(
        baseline=BASE, agrees="T_c2w and Z_ij = inverse(T_i) @ T_j, mapping coordinates from camera j into i",
        action="C1 world-left via conjugation; MLP right relative input; right-local updates for all PGO methods",
        observation_error="Audit Log(inv(Z_gt) @ Z_obs). PGO uses Log(inv(Z_obs) @ Z_pred). At GT these logs have opposite signs.",
        sources={k:dict(file=f,line=n,sha256=sha(ROOT/f),finding=v) for k,(f,n,v) in links.items()},
        capture_checks=checks, step5a_protocol_sha256=pnp_sha, test_access=False))
    return all(v["camera_inverse_max_abs"] < 1e-6 and
               (v["stored_opengl_to_cv_max_abs"] or 0.) < 1e-6 for v in checks.values())


def synthetic(reference):
    torch.manual_seed(1103)
    cv2.setRNGSeed(0)
    pose = se3_exp(torch.tensor([[.3,-.1,.1,.1,.2,.05],[.45,-.08,.17,.07,.17,-.08],
                                 [.64,.04,.1,-.06,.14,.09],[.92,.14,.21,.08,-.07,.2]], dtype=torch.double))
    pairs = [(0,1),(1,2),(2,3),(0,2),(1,3),(0,3)]
    def edges(pairs):
        return [dict(edge_id=f"{i}-{j}",frame_i=i,frame_j=j,temporal_offset=abs(i-j),
                     T_ij_obs=(inverse(pose[i]) @ pose[j]).tolist()) for i,j in pairs]
    ids = list(range(len(pose)))
    error = torch.tensor([.02,-.016,.04,.07,.025,-.03], dtype=torch.double)
    start = pose @ se3_exp(torch.stack([torch.zeros_like(error),error,-error,.5*error]))
    single = Factors(ids, edges([(0,1)]))
    targeted = pose.clone()
    targeted[1] = targeted[1] @ se3_exp(error)
    expected = error / error.new_tensor([.05]*3 + [np.pi/36]*3)
    direction = float((single.residual(targeted,"SE3",{})[0]-expected).abs().max())
    z = inverse(pose[0]) @ pose[1]
    k = np.array([[135.,0.,80.],[0.,137.,60.],[0.,0.,1.]])
    points_j = torch.rand((80,3),dtype=torch.double) * torch.tensor([1.,1.,2.]) + torch.tensor([-.5,-.5,2.])
    points_i = points_j @ z[:3,:3].T + z[:3,3]
    def estimate(source, target, transform):
        src, dst = source.numpy(), target.numpy()
        projected = dst @ k.T
        uv = projected[:,:2] / projected[:,2:] - .5
        quality, _, matrix = pnp(uv,src,np.ones(len(src),dtype=bool),dict(reference,K=k))
        if matrix is None:
            raise ValueError("Exact synthetic RGB-D PnP failed")
        delta = se3_log(inverse(transform) @ torch.from_numpy(matrix))
        return dict(**quality,translation_error_m=float(delta[:3].norm()),rotation_error_deg=float(torch.rad2deg(delta[3:].norm())))
    results = {}
    for name, pairset in (("forward",pairs),("reverse",[(j,i) for i,j in pairs])):
        ee=edges(pairset)
        init_r = float(Factors(ids,ee).residual(pose,"SE3",{}).abs().max())
        restored, fit = solve(ids,start,ee,METHODS[0],{},{"SE3":{"scale":1.}})
        t,r=squared_error(restored,pose)
        results[name]=dict(zero_residual_max_abs=init_r, translation_max_m=float(t.sqrt().max()),
                           rotation_max_deg=float(r.sqrt().max()), anchor_exact=torch.equal(restored[0],pose[0]),
                           fit=fit)
    pnp_results = {"forward":estimate(points_j,points_i,z),"reverse":estimate(points_i,points_j,inverse(z))}
    align = rigid_align(se3_exp(error) @ pose,pose)
    align_error = max(float(v.sqrt().max()) for v in squared_error(align,pose))
    exp_error=float((se3_log(se3_exp(error))-error).abs().max())
    ok = (direction<1e-10 and exp_error<1e-10 and align_error<1e-7 and
          all(r["zero_residual_max_abs"]<1e-10 and r["anchor_exact"] and r["fit"]["converged"] and
              r["translation_max_m"]<1e-7 and r["rotation_max_deg"]<1e-5 for r in results.values()) and
          all(r["translation_error_m"]<1e-6 and r["rotation_error_deg"]<1e-5 for r in pnp_results.values()))
    write_json(RESULTS/"synthetic_graph_recovery.json",dict(passed=ok,frames=len(pose),direction_max_error=direction,
              log_exp_max_error=exp_error,kabsch_max_error=align_error,solver=results,pnp=pnp_results,
              note="Only these synthetic graphs are solved in Step11C. The reverse measurement is inverse(Z_ij)."))
    return ok


def edges_for(method, edges):
    kind = KINDS[method]
    if kind=="SE3":
        return [("SE3",edges)]
    return [("SE3",[e for e in edges if e["temporal_offset"]==1])] + (
        [(kind,[e for e in edges if e["temporal_offset"] in (2,3)])] if kind else [])


def motion_errors(ids, edges, poses, target):
    factors=Factors(ids,edges)
    prediction=inverse(poses[factors.i]) @ poses[factors.j]
    return se3_log(inverse(target) @ prediction)


def motion_norm(x):
    return x[:,:3].norm(dim=-1).numpy(), torch.rad2deg(x[:,3:].norm(dim=-1)).numpy()


def describe(a, prefix):
    if not len(a):
        return {}
    return {prefix+"_"+name:float(v) for name,v in zip(("mean","median","p90","p95","max"),
            (np.mean(a), *np.percentile(a,[50,90,95]),np.max(a)))}


def edge_audit(data, masks):
    rows, by = [], defaultdict(list)
    for scene, (ds,_,graph,_) in data.items():
        val=pose_index(ds["val"])
        ids=val["id"].tolist()
        gt=val["T"].double()
        edges=graph["edges"]
        f=Factors(ids,edges)
        expected=inverse(gt[f.i]) @ gt[f.j]
        error=se3_log(inverse(expected) @ f.z)
        wrong=se3_log(inverse(expected) @ inverse(f.z))
        t,r=motion_norm(error)
        wt,wr=motion_norm(wrong)
        motion_gt=se3_log(expected)
        motion_t,motion_r=motion_norm(motion_gt)
        conv=torch.cat([error[:,:3], torch.rad2deg(error[:,3:])],dim=-1)
        drop=set(masks[scene]["removed_edge_ids"])
        for i,e in enumerate(edges):
            offset,track=e["temporal_offset"],e["trajectory_id"]
            base=dict(scene=scene, track=track, offset=offset, edge_id=e["edge_id"], frame_i=e["frame_i"], frame_j=e["frame_j"],
                      translation_m=t[i],rotation_deg=r[i],inverted_control_translation_m=wt[i],inverted_control_rotation_deg=wr[i],
                      gt_translation_m=motion_t[i],gt_rotation_deg=motion_r[i],
                      translation_along_gt_motion_m=float(error[i,:3] @ motion_gt[i,:3] / max(motion_t[i],1e-12)),
                      rotation_along_gt_motion_deg=float(torch.rad2deg(error[i,3:] @ motion_gt[i,3:] /
                                                                     motion_gt[i,3:].norm().clamp_min(1e-12))),
                      inliers=e["inliers"],
                      inlier_ratio=e["ratio"],reprojection_rmse_px=e["rmse"],
                      **dict(zip(MOTION,conv[i].tolist())))
            for cond in ("full","sparse"):
                if cond=="sparse" and e["edge_id"] in drop:
                    continue
                rows.append(dict(condition=cond,**base))
                for s,tr,k in ((scene,track,offset),(scene,"ALL",offset),("ALL","ALL",offset),
                               (scene,track,0),(scene,"ALL",0),("ALL","ALL",0)):
                    by[s,cond,tr,k].append(base)
    summaries=[]
    for (s,c,tr,k), group in sorted(by.items()):
        item=dict(scene=s,condition=c,track=tr,offset=k,unique_edges=len(group))
        for field in ("translation_m","rotation_deg","gt_translation_m","gt_rotation_deg",
                      "inverted_control_translation_m","inverted_control_rotation_deg","reprojection_rmse_px"):
            item.update(describe([x[field] for x in group],field))
        for field in (*MOTION,"translation_along_gt_motion_m","rotation_along_gt_motion_deg"):
            a=np.array([x[field] for x in group])
            positive=int((a>0).sum())
            nonzero=int((a!=0).sum())
            item.update({field+"_signed_mean":float(a.mean()),field+"_signed_median":float(np.median(a)),
                         field+"_positive_fraction":positive/nonzero if nonzero else None})
        summaries.append(item)
    table("rgbd_edge_gt_error",rows)
    table("edge_error_by_offset",summaries)
    return rows,summaries


def decode_archive(path, expected):
    if sha(path) != expected["file_sha256"]:
        raise ValueError(f"Archive file hash differs: {path}")
    m=torch.from_numpy(np.load(path,allow_pickle=False))
    if state_digest({"camera":m}) != expected["historical_sha256"]:
        raise ValueError("Noisy input differs from historical digest")
    return m.double()


def scopes(ids, edges):
    connected=components(ids,edges)
    largest=max(connected,key=len)
    observed=sorted(n for part in connected if len(part)>1 for n in part)
    return connected, largest, observed


def subset_scores(pred, gt, ids, largest, observed):
    lookup={n:i for i,n in enumerate(ids)}
    records = []
    for scope, group in (("largest_component",largest),("observed_nodes",observed)):
        if not group:
            continue
        idx=[lookup[n] for n in group]
        # Horizons always refer to original time indices, never to compressed subsequence order.
        if scope=="largest_component" and len(idx)>1:
            records.append(dict(scope=scope,**pose_row(scope,"ATE",0,[squared_error(rigid_align(pred[idx],gt[idx]),gt[idx])])))
        for k in (1,2,3,5):
            a=[n for n in idx if n+k in idx]
            if a:
                b=[n+k for n in a]
                record=pose_row(scope,"RPE",k,[squared_error(inverse(pred[a]) @ pred[b], inverse(gt[a]) @ gt[b])])
                records.append(dict(scope=scope,**record))
    return records


def correlation(x,y):
    value=spearmanr(x,y).statistic
    return float(value) if np.isfinite(value) else None


def optimization_audit(args, data):
    cells=[read(p) for p in sorted((FILES/"cells").glob("*/seed*.json"))]
    prior_base = args.model_history / "6dof" / "outputs" / STEP9 / "step9_2"
    prior_report = ROOT / "results" / STEP9 / "step9_2"
    archive_root=args.history / "6dof"
    replay={(r["scene"],r["seed"]):r for r in read(FILES/"val_noisy_replay.json")["cells"]}
    h,_=load_step6a(args.source)
    comparisons, connectivity_rows, component_rows, rendered = [],[],[],[]
    checks=dict(poses_reproduced=0,historical_metric_max_abs=0.,historical_cost_max_abs=0.,anchor_or_isolated_changes=0,
                topology_mismatches=0,factor_assignment_mismatches=0,render_result_max_abs=0.,source_sha256={})
    def csv_rows(name):
        path=FILES/f"{name}.csv"
        checks["source_sha256"][name]=sha(path)
        with path.open(newline="") as f:
            return list(csv.DictReader(f))
    metrics=("translation_rmse_m","rotation_rmse_deg")
    historical_poses={(r["scene"],int(r["seed"]),r["condition"],r["method"],r["track"],r["metric"],int(r["offset"])):r
                      for r in csv_rows("trajectory_ate_rpe")}
    historical_fit={(r["scene"],int(r["seed"]),r["condition"],r["method"],r["track"]):r for r in csv_rows("optimization_metrics")}
    historical_renders={(r["scene"],int(r["seed"]),r["condition"],r["method"]):r for r in csv_rows("rendering_metrics")}
    hist_topology={(r["scene"],r["condition"],r["track"]):r for r in csv_rows("val_graph_statistics")}
    scales=read(FILES/"factor_scale_calibration.json")
    masks=read(FILES/"edge_dropout_manifest.json")
    for cell in cells:
        scene,seed=cell["scene"],cell["seed"]
        path=Path(scene)/f"seed{seed}"
        datasets,_,graph,_=data[scene]
        val=pose_index(datasets["val"])
        gt=val["T"].double()
        all_ids=val["id"].tolist()
        tracks={tr:np.flatnonzero(val["trajectory"]==tr).tolist() for tr in sorted(set(val["trajectory"]))}
        asset=replay[scene,seed]
        noisy=decode_archive(archive_root/asset["path"],asset)
        disk=archive_root/"outputs"/HISTORY/"formal"/path
        model_hashes=cell["asset"]["prior_step5000_sha256"]
        for m,digest in model_hashes.items():
            if sha(prior_base/path/f"{m}_prior_step5000.pt")!=digest:
                raise ValueError(f"Historical {m} digest mismatch")
        priors=initial_priors(h,datasets["train"],scene,seed,"cpu",prior_base/path,prior_report/path)
        priors={k:(m.double(),r) for k,(m,r) in priors.items()}
        estimates_path=disk/"pgo_val_cameras.pt"
        if sha(estimates_path)!=cell["asset"]["poses_sha256"]:
            raise ValueError("Historical optimized pose archive differs")
        estimates=torch.load(estimates_path,map_location="cpu",weights_only=True)
        fit_map={(r["condition"],r["method"],r["track"]):r for r in cell["optimization"]}
        condition_edges={"full":graph["edges"],"sparse":[e for e in graph["edges"]
                          if e["edge_id"] not in set(masks[scene]["removed_edge_ids"])]}
        by_stage={"reference/Noisy":noisy, **estimates}
        for key,poses in by_stage.items():
            cond,method=key.split("/")
            for r in collect_pose(poses,gt,tracks):
                match=historical_poses[scene,seed,cond,method,r["track"],r["metric"],r["offset"]]
                checks["historical_metric_max_abs"]=max(checks["historical_metric_max_abs"],
                    max(abs(float(match[k])-r[k]) for k in metrics))
                checks["poses_reproduced"]+=1
        for cond in CONDITIONS:
            for track, ix in tracks.items():
                ids=[all_ids[i] for i in ix]
                sub=[e for e in condition_edges[cond] if e["trajectory_id"]==track]
                parts,_,_=scopes(ids,sub)
                hist=hist_topology[scene,cond,track]
                if (len(ids),len(sub),len(parts))!=tuple(int(hist[k]) for k in ("nodes","edges","components")):
                    checks["topology_mismatches"]+=1
                for method in METHODS:
                    prefix=dict(scene=scene,seed=seed,condition=cond,track=track,method=method)
                    sol=estimates[f"{cond}/{method}"][ix]
                    n,g=noisy[ix],gt[ix]
                    batches=edges_for(method,sub)
                    used=[edge for _,es in batches for edge in es]
                    parts,largest,observed=scopes(ids,used)
                    idmap={v:i for i,v in enumerate(ids)}
                    anchors=[idmap[p[0]] for p in parts]
                    isolated=[idmap[p[0]] for p in parts if len(p)==1]
                    moved=(sol-n).abs().amax(dim=(1,2))>1e-10
                    nfit = fit_map[cond,method,track]
                    check=historical_fit[scene,seed,cond,method,track]
                    counts=(len(used),len(parts),len(largest),len(isolated),len(observed),len(ids)-len(parts),int(moved.sum()))
                    expected=tuple(int(check[k]) for k in ("edges","components","largest_component","isolated_nodes",
                                   "observed_nodes","free_variables_nodes","pose_changed_nodes"))
                    if counts!=expected or [ids[i] for i in anchors]!=list(map(int,check["anchors"].split())):
                        checks["topology_mismatches"]+=1
                    if len({e["edge_id"] for e in used})!=len(used) or tuple(sum(len(es) for k,es in batches if (k=="SE3")==flag)
                            for flag in (True,False))!=tuple(nfit[k] for k in ("physical_edges","latent_edges")):
                        checks["factor_assignment_mismatches"]+=1
                    changes=int(moved[anchors].sum())
                    checks["anchor_or_isolated_changes"]+=changes
                    alignment=rigid_align(sol,g)
                    align_angle=float(torch.rad2deg(rotation_geodesic(sol[:1,:3,:3],alignment[:1,:3,:3])).item())
                    align_noisy=rigid_align(n,g)
                    noisy_angle=float(torch.rad2deg(rotation_geodesic(n[:1,:3,:3],align_noisy[:1,:3,:3])).item())
                    s= torch.linalg.svdvals((sol[:,:3,3]-sol[:,:3,3].mean(0)).T @ (g[:,:3,3]-g[:,:3,3].mean(0)))
                    anchor_t,anchor_r=squared_error(n[anchors],g[anchors])
                    connectivity_rows.append(dict(**prefix,nodes=len(ids),edges=len(used),components=len(parts),
                        component_sizes=" ".join(str(len(p)) for p in parts),largest_component=len(largest),isolated_nodes=len(isolated),
                        observed_nodes=len(observed),observed_fraction=len(observed)/len(ids),fixed_anchors=len(anchors),
                        anchor_ids=" ".join(str(ids[i]) for i in anchors),isolated_ids=" ".join(str(ids[i]) for i in isolated),
                        free_nodes=len(ids)-len(anchors),pose_changed_nodes=int(moved.sum()),changed_anchors=changes,
                        anchor_noisy_translation_rmse_m=float(anchor_t.mean().sqrt()),anchor_noisy_rotation_rmse_deg=float(anchor_r.mean().sqrt()),
                        optimized_alignment_rotation_deg=align_angle,noisy_alignment_rotation_deg=noisy_angle,
                        alignment_cross_cov_singular_1=float(s[0]),alignment_cross_cov_singular_2=float(s[1]),
                        alignment_cross_cov_singular_3=float(s[2]),jacobian_rank=nfit.get("jacobian_rank"),variables=nfit.get("variables")))
                    bundle=[(kind,Factors(ids,es)) for kind,es in batches if es]
                    common=Factors(ids,used)
                    true=inverse(g[common.i]) @ g[common.j]
                    cost={}
                    for stage, pred in (("noisy",n),("optimized",sol),("gt_reference",g)):
                        row=dict(**prefix, stage=stage, edge_count=len(used), physical_edges=nfit["physical_edges"],
                                 latent_edges=nfit["latent_edges"], full_stage_solved=stage=="optimized")
                        values={}
                        for kind,f in bundle:
                            vector=f.residual(pred,kind,priors)
                            scale=scales[f"{scene}/seed{seed}"][kind]["scale"]
                            robust=huber_blocks(vector,scale)
                            values[kind]=float(robust.square().sum()/2)
                            row.update({kind+"_factor_block_rmse":float(vector.square().sum(-1).mean().sqrt()),
                                        kind+"_huber_cost":values[kind],kind+"_calibration_scale":scale,
                                        kind+"_huber_cost_per_edge":values[kind]/len(f.edges),
                                        kind+"_above_huber_fraction":float((vector.norm(dim=-1)>scale).double().mean())})
                        cost[stage]=sum(values.values())
                        row["objective"]=cost[stage]
                        if used:
                            for key,target in (("obs",common.z),("gt",true)):
                                t,r=motion_norm(motion_errors(ids,used,pred,target))
                                row.update({f"edge_{key}_translation_rmse_m":float(np.sqrt(np.mean(t**2))),
                                            f"edge_{key}_rotation_rmse_deg":float(np.sqrt(np.mean(r**2)))})
                        for q in collect_pose(pred,g,{track:list(range(len(ids)))}):
                            if q["track"]=="ALL":
                                continue
                            for k in metrics:
                                row[f"{q['metric']}{q['offset']}_{k}"]=q[k]
                            component_rows.append({**q, **prefix, "stage":stage, "scope":"whole_trajectory"})
                        for item in subset_scores(pred,g,ids,largest,observed):
                            component_rows.append({**item, **prefix, "stage":stage})
                        comparisons.append(row)
                    checks["historical_cost_max_abs"]=max(checks["historical_cost_max_abs"],
                        abs(cost["noisy"]-float(check["start_cost"])),abs(cost["optimized"]-float(check["final_cost"])))
        views=read(disk/"per_view_rendering.json")
        rendered_ids=set(all_ids)
        for row in cell["render"]:
            if row["method"] not in ("GT","Noisy",METHODS[0],METHODS[-1]):
                continue
            key=(scene,seed,row["condition"],row["method"])
            vals=historical_renders[key]
            pixels=views[f"{row['condition']}/{row['method']}"]["per_view"]
            if len(pixels)!=len(rendered_ids) or {r["frame_id"] for r in pixels}!=rendered_ids:
                raise ValueError(f"Historical rendering has unexpected camera IDs: {key}")
            reference=historical_renders[scene,seed,"reference","Noisy"]
            out=dict(scene=scene,seed=seed,condition=row["condition"],method=row["method"],samples=row["samples"])
            for m in ("PSNR","SSIM","LPIPS"):
                out[m]=row[m]
                out["change_vs_noisy_"+m]=row[m]-float(reference[m])
                checks["render_result_max_abs"]=max(checks["render_result_max_abs"],abs(row[m]-float(vals[m])),
                    abs(row[m]-float(np.mean([view[m] for view in pixels]))))
            rendered.append(out)
        print("Audited",scene,seed,flush=True)
    for file,data_rows in (("optimization_vs_gt_error",comparisons),("connectivity_diagnostic",connectivity_rows),
                           ("component_pose_metrics",component_rows),("rendering_recheck",rendered)):
        table(file,data_rows)
    return comparisons,connectivity_rows,component_rows,rendered,checks


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("history","model-history","source"):
        parser.add_argument("--"+key,type=Path,required=True)
    args=parser.parse_args()
    for key in ("history","model_history","source"):
        setattr(args,key,getattr(args,key).resolve())
    if subprocess.run(["git","merge-base","--is-ancestor",BASE,"HEAD"],cwd=ROOT).returncode:
        raise ValueError("Unexpected historical baseline")
    torch.set_num_threads(2)
    write_json(RESULTS/"audit_scope.json",dict(baseline=BASE,historical_optimization_rerun=False,synthetic_only_solve=True,
               test_access=False,training=False,val_gt_used_only_for_posthoc_diagnostics=True))
    protocol=read(ROOT/"results"/STEP9/"step9_1"/"protocol_lock.json")
    val_protocol=read(ROOT/"results"/STEP9/"step9_1"/"val_pose_evaluation_protocol.json")
    ref=args.source/"outputs/rgbd_se3_pose_graph_pilot_v1/protocol_lock.json"
    if sha(ref)!=val_protocol["rgbd"]["step5a_protocol_sha256"]:
        raise ValueError("Frozen Step5A PnP protocol differs")
    data=load_data(protocol)
    convention_ok=source_audit(data,sha(ref))
    synthetic_ok=synthetic(read(ref))
    edge_rows,edge_summary=edge_audit(data,read(FILES/"edge_dropout_manifest.json"))
    comparisons,graph_rows,component_rows,rendered,checks=optimization_audit(args,data)
    from diagnostic_report import publish
    publish(convention_ok,synthetic_ok,checks,edge_rows,edge_summary,comparisons,graph_rows,component_rows,rendered)


if __name__=="__main__":
    main()
