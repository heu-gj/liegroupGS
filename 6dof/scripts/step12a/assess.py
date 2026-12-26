"""Compare frozen C1, D0 and D1 at the fixed final endpoints."""
import argparse
from pathlib import Path

import numpy as np
import torch

from refine import (RESULTS, OUTPUTS, CELLS, METHODS, SCENES, HORIZONS, assets, historical, latent,
                    load_step6a, motion_data, direction_masks, relative_left, read, sha, table, write_json)
from src.cameras.se3 import se3_exp

BASELINE = "C1-step5000"
KINDS = (BASELINE, *METHODS)
SCORES = ("raw_L2_rmse", "fixed_train_RMS_rmse", "current_train_RMS_rmse")


def rms(x):
    return float(x.square().mean().sqrt())


def paired_scores(error, groups, fixed, current):
    splits = [error[np.flatnonzero(groups==name)] for name in sorted(set(groups))]
    macro = float(np.mean([rms(a) for a in splits]))
    return scores(macro,fixed,current)


def scores(raw,fixed,current):
    return dict(zip(SCORES,(raw,raw/fixed,raw/current)))


def jacobians(model, data, prefix):
    t=data["T"].double()
    model=model.double().requires_grad_(False)
    u=torch.zeros((len(t),6),dtype=torch.double,requires_grad=True)
    z=model(t@se3_exp(u))
    (j,)=torch.autograd.grad(z.sum(0),u,grad_outputs=torch.eye(z.shape[-1],dtype=z.dtype),is_grads_batched=True)
    j=j.transpose(0,1).detach()
    with torch.no_grad():
        axes=torch.eye(6,dtype=t.dtype)*1e-6
        fd=(model(t[:,None]@se3_exp(axes))-model(t[:,None]@se3_exp(-axes))).transpose(1,2)/2e-6
        delta=(j-fd).abs().amax(dim=(1,2))
        sig=torch.linalg.svdvals(j)
        ranks=(sig>sig[:,:1]*1e-7).sum(-1)
        rows=[]
        for i,(s,k) in enumerate(zip(sig,ranks)):
            row=dict(**prefix,frame_id=int(data["id"][i]),track=str(data["trajectory"][i]),rank=int(k),
                     local_condition_number=float(s[0]/s[-1]) if s[-1]>0 else None,
                     finite_difference_max_abs=float(delta[i]),
                     **{f"sigma_{n+1}":float(v) for n,v in enumerate(s)})
            row.update({f"axis_gain_{ax}":float(j[i,:,n].norm()) for n,ax in
                        enumerate(("tx","ty","tz","rx","ry","rz"))})
            rows.append(row)
    return rows


@torch.no_grad()
def windows_eval(h, model, val, fixed, current, prefix):
    model=model.double().requires_grad_(False)
    rows,directions,identity=[],[],[]
    test=torch.eye(4,dtype=torch.double)
    for k,(idx,tracks) in h.window_pool(val,"val").items():
        x=val["T"][idx].double()
        zi,zt=model(x[:,0]),model(x[:,-1])
        full=relative_left(x[:,0],x[:,-1])
        direct=model.action(full,zi)
        recursive=h.transport(model,zi,h.left_steps(x))
        leg=h.left_steps(x)
        composed=leg[:,0]
        for i in range(1,k):
            composed=leg[:,i]@composed
        via_composition=model.action(composed,zi)
        same=model.action(test,zi)
        direct_error=(direct-zt).norm(dim=-1)
        recursive_error=(recursive-zt).norm(dim=-1)
        reverse=(model.action(relative_left(x[:,-1],x[:,0]),zt)-zi).norm(dim=-1)
        for target, select in [("ALL",np.ones(len(idx),dtype=bool)),
                               *[(str(track),tracks==track) for track in sorted(set(tracks))]]:
            for variant,error in (("direct",direct_error),("recursive",recursive_error)):
                rows.append(dict(**prefix,k=k,track=target,variant=variant,windows=int(select.sum()),
                                 **paired_scores(error[select],tracks[select],fixed,current)))
        for pair,name in (((same-zi).norm(dim=-1),"identity"),((recursive-via_composition).norm(dim=-1),"group_composition"),
                          ((recursive-direct).norm(dim=-1),"recursive_vs_direct"),
                          ((via_composition-direct).norm(dim=-1),"measured_composition_vs_direct"),
                          (direct_error,"learned_direct_endpoint"),(recursive_error,"learned_recursive_endpoint")):
            identity.append(dict(**prefix,k=k,check=name,windows=len(idx),raw_rms=rms(pair),max_L2=float(pair.max())))
        for sign,indices,errors in (("forward",idx,direct_error),("reversed_same_window",idx[:,::-1].copy(),reverse)):
            axes,dist,angle=motion_data(val,indices)
            for name,mask in direction_masks(axes,dist,angle).items():
                if mask.any():
                    directions.append(dict(**prefix,k=k,subset=name,orientation=sign,windows=int(mask.sum()),
                                           trajectories=len(set(tracks[mask])),mean_translation_m=float(dist[mask].mean()),
                                           mean_rotation_deg=float(angle[mask].mean()),
                                           **paired_scores(errors[mask],tracks[mask],fixed,current)))
                else:
                    directions.append(dict(**prefix,k=k,subset=name,orientation=sign,windows=0,trajectories=0))
        axes,dist,angle=motion_data(val,idx)
        for name,mask in direction_masks(axes,dist,angle).items():
            if not mask.any():
                continue
            a=paired_scores(direct_error[mask],tracks[mask],fixed,current)
            b=paired_scores(reverse[mask],tracks[mask],fixed,current)
            directions.append(dict(**prefix,k=k,subset=name,orientation="forward_reverse_same_pairs",
                                   windows=int(mask.sum()),trajectories=len(set(tracks[mask])),
                                   **{f"forward_{key}":value for key,value in a.items()},
                                   **{f"reverse_{key}":value for key,value in b.items()}))
    return rows,directions,identity


def evaluate_cell(h, settings, args, scene, seed, data):
    folder=RESULTS/"cells"/scene/f"seed{seed}"
    path=folder/"evaluation.json"
    if path.exists():
        previous=read(path)
        if previous.get("version")==2:
            return previous
    model, _, receipt, _=historical(h,settings,args,data,scene,seed)
    fixed=receipt["history_rms"]
    actual=latent(model,data["train"])["rms"]
    if abs(actual-fixed)>3e-6:
        raise ValueError(f"Step9 centered TRAIN RMS replay differs: {scene}/{seed}")
    predictions,dynamics,ranks,jacs,directions,consistency=[],[],[],[],[],[]
    for method in KINDS:
        if method!=BASELINE:
            result=read(folder/f"{method}.json")
            out=OUTPUTS/"formal"/scene/f"seed{seed}"/f"{method}_step8000.pt"
            if sha(out)!=result["checkpoints"]["8000"]:
                raise ValueError("Fixed final checkpoint hash mismatch")
            model=model.float()
            pack=torch.load(out,map_location="cpu",weights_only=True)
            if pack["identity"]!=result["checkpoint_meta"] or pack["step"]!=8000:
                raise ValueError(f"Expected fixed final state, {scene}/{seed}/{method}")
            model.load_state_dict(pack["model"])
        prefix=dict(scene=scene,seed=seed,method=method,checkpoint_step=5000 if method==BASELINE else 8000)
        scopes={}
        for split in ("train","val"):
            values=latent(model.float(),data[split])
            scopes[split]=values["rms"]
            dynamics.append(dict(**prefix,split=split,rms=values["rms"],historical_fixed_train_rms=fixed,
                                 raw_coordinate_rms=values["raw_coordinate_rms"]))
            ranks.append(dict(**prefix,split=split,effective_rank=values["effective_rank"],covariance_trace=values["trace"],
                              **{f"eigenvalue_{i+1}":v for i,v in enumerate(values["covariance_eigenvalues"])}))
            jacs.extend(jacobians(model,data[split],dict(**prefix,split=split)))
        p,d,g=windows_eval(h,model,data["val"],fixed,scopes["train"],prefix)
        predictions.extend(p)
        directions.extend(d)
        consistency.extend(g)
    value=dict(version=2,scene=scene,seed=seed,predictions=predictions,scales=dynamics,ranks=ranks,jacobians=jacs,
               directions=directions,consistency=consistency)
    temp=path.with_suffix(".tmp")
    write_json(temp,value)
    temp.replace(path)
    print(f"Evaluated {scene}/seed{seed}",flush=True)
    return value


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--history",type=Path,required=True)
    parser.add_argument("--scene",choices=SCENES)
    parser.add_argument("--tables",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(2)
    h,prior=load_step6a(args.source.resolve())
    _,datasets=assets()
    evaluated=[]
    for scene,seed in CELLS:
        if args.scene and scene!=args.scene:
            continue
        folder=RESULTS/"cells"/scene/f"seed{seed}"
        if all((folder/f"{m}.json").exists() for m in METHODS):
            evaluated.append(evaluate_cell(h,prior["training"],args,scene,seed,datasets[scene]))
    if args.tables:
        if len(evaluated)!=len(CELLS):
            raise ValueError("Final report requires all nine paired cells")
        from publish12a import finish
        finish(evaluated)


if __name__=="__main__":
    main()
