#!/usr/bin/env python3
"""Step 16 confidence-adaptive Deep Lie latent refinement."""
from __future__ import annotations
import argparse, csv, hashlib, json, os, sys, time
from pathlib import Path
from typing import Any
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from scripts.evaluate_e3_protocol_v2_unknown_pose import read_json, write_json, resolve, pose_metrics, render_metrics, camera_sensitivity, direct_unknown_pose


def config_paths(c):
    return {k: resolve(c[k]) for k in ("dataset_root","core_protocol","checkpoint","interface","direct_checkpoint","step12_train_cache","step12_train_targets","validation_manifest","deep_lie_manifest")} | {"output": resolve(c["output_dir"])}


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024), b""): h.update(b)
    return h.hexdigest()


def spearman(x,y):
    x=np.asarray(x); y=np.asarray(y)
    if len(x)<2 or np.std(x)==0 or np.std(y)==0: return 0.0
    rx=np.argsort(np.argsort(x)); ry=np.argsort(np.argsort(y))
    return float(np.corrcoef(rx,ry)[0,1])


def audit(config_path, output):
    c=read_json(config_path); p=config_paths(c); checks=[]
    def ck(n,v,d): checks.append({"name":n,"passed":bool(v),"detail":d})
    ck("protocol_name",c.get("protocol_version")=="Step16_confidence_adaptive",str(c.get("protocol_version")))
    ck("independent_output","Step16_confidence_adaptive" in str(p["output"]),str(p["output"]))
    for n,q in p.items(): ck("path_exists:"+n,q.exists(),str(q))
    try:
        import torch
        from src.pose_encoder import ContinuousPoseDecoder, LegacySingleSceneBackbone
        from src.gs.lie_constraints import FrozenPoseConstraints
        iface=torch.load(p["interface"],map_location="cpu",weights_only=False)
        enc=LegacySingleSceneBackbone(); enc.load_state_dict(iface["encoder_state_dict"])
        dpsi=ContinuousPoseDecoder(); dpsi.load_state_dict(iface["pose_decoder_state_dict"])
        constraints=FrozenPoseConstraints(p["interface"],p["direct_checkpoint"],"cpu")
        for q in list(enc.parameters())+list(dpsi.parameters())+list(constraints.parameters()): q.requires_grad_(False)
        frozen=all(not q.requires_grad for q in list(enc.parameters())+list(dpsi.parameters())+list(constraints.parameters()))
        ck("frozen_original_networks",frozen,"Pose Encoder/Dpsi/Deep Lie frozen")
        x=torch.zeros(1,3,128,128)
        with torch.no_grad(): loc,view=enc(x); out=dpsi(torch.cat((loc,view),-1))
        ck("code_interface",tuple(loc.shape)==(1,96) and tuple(view.shape)==(1,96) and tuple(out.shape)==(1,4),str((tuple(loc.shape),tuple(view.shape),tuple(out.shape))))
    except Exception as e: ck("interface_load",False,type(e).__name__+": "+str(e))
    split=read_json(p["dataset_root"]/"split.json"); core=read_json(p["core_protocol"]); train=set(core["train_ids"]); val=set(core["val_ids"]); test=set(core["test_ids"])
    ck("split_disjoint",not(train&val or train&test or val&test),f"{len(train)}/{len(val)}/{len(test)}")
    ck("test_not_train",not(test&train),"test IDs excluded from train")
    source=(ROOT/"scripts/step16_confidence_adaptive.py").read_text()
    ck("no_test_gt_in_confidence_training","test" not in source.split("def train_confidence_head",1)[-1].split("def calibration",1)[0],"confidence training block has no test path")
    ck("no_render_loss_refinement","render_loss" not in source.split("def refine_one",1)[-1].split("def select_validation",1)[0],"refinement objective is latent+prior only")
    ck("no_test_time_rgb_refinement",c.get("test_time_rgb_refinement") is False,"disabled")
    protected={}
    for n,q in {"e3_checkpoint":p["checkpoint"],"v2_summary":ROOT/"outputs/E3_protocol_v2_unknown_pose/full_summary.json","step15e_summary":ROOT/"outputs/E3_protocol_v2_unknown_pose/Step15E_latent_refinement/summary.json","interface":p["interface"]}.items():
        if q.exists(): protected[str(q.relative_to(ROOT))]=sha256(q)
    ck("protected_fingerprints",len(protected)==4,str(len(protected)))
    out={"protocol_version":c["protocol_version"],"status":"audit_passed" if all(x["passed"] for x in checks) else "audit_failed","checks":checks,"protected_sha256":protected,"manual_checks_required":["Run GPU2 with gsplat.","Verify validation calibration is accepted before test files are written."]}
    write_json(output/"protocol_audit.json",out); return out


class ConfidenceHead:
    def __init__(self, torch, dim, hidden):
        self.torch=torch
        self.model=torch.nn.Sequential(torch.nn.Linear(dim,hidden),torch.nn.ReLU(),torch.nn.Linear(hidden,3))
    def parameters(self): return self.model.parameters()
    def to(self,device): self.model.to(device); return self
    def __call__(self,x): return self.model(x)
    def state_dict(self): return self.model.state_dict()
    def load_state_dict(self,x): return self.model.load_state_dict(x)


def wrap_yaw(t, torch): return torch.remainder(t+180.0,360.0)-180.0


def load_ctx(c,device):
    import torch
    from scripts.train_3dgs import load_poses,load_target_images
    from src.data.mp3d_dataset import MP3DDataset
    from src.gs.gaussian_model import GaussianModel
    from src.gs.lie_constraints import FrozenPoseConstraints
    from src.pose_encoder import ContinuousPoseDecoder,LegacySingleSceneBackbone
    p=config_paths(c); ds=MP3DDataset(p["dataset_root"]); split=read_json(p["dataset_root"]/"split.json"); core=read_json(p["core_protocol"])
    iface=torch.load(p["interface"],map_location="cpu",weights_only=False)
    enc=LegacySingleSceneBackbone().to(device).eval(); enc.load_state_dict(iface["encoder_state_dict"])
    dpsi=ContinuousPoseDecoder().to(device).eval(); dpsi.load_state_dict(iface["pose_decoder_state_dict"])
    constraints=FrozenPoseConstraints(p["interface"],p["direct_checkpoint"],device)
    for q in list(enc.parameters())+list(dpsi.parameters())+list(constraints.parameters()): q.requires_grad_(False)
    ck=torch.load(p["checkpoint"],map_location=device,weights_only=False); model=GaussianModel.from_checkpoint(ck,device).eval()
    for q in model.parameters(): q.requires_grad_(False)
    return torch,ds,split,core,enc,dpsi,constraints,model,load_poses,load_target_images


def train_confidence_head(c,ctx,device,output):
    import torch
    p=config_paths(c); cache=torch.load(p["step12_train_cache"],map_location="cpu",weights_only=False); targets=torch.load(p["step12_train_targets"],map_location="cpu",weights_only=False)
    images=cache["images"]; poses=targets["poses"]
    enc,dpsi=ctx[4],ctx[5]; n=len(images); bs=int(c["confidence_batch_size"]); scales=torch.tensor(c["physical_scales"],device=device)
    with torch.no_grad():
        codes=[]; direct=[]
        for i in range(0,n,bs):
            x=images[i:i+bs].to(device); loc,view=enc(x); codes.append(torch.cat((loc,view),-1)); direct.append(dpsi(torch.cat((loc,view),-1)))
        codes=torch.cat(codes); direct=torch.cat(direct); target=poses.to(device).clone(); target[:,2]=torch.remainder(target[:,2],360)
        decoded=torch.cat((direct[:,:2]+1.0, torch.remainder(torch.rad2deg(torch.atan2(direct[:,3],direct[:,2])),360.0)[:,None]),-1)
        err=target-decoded; err[:,2]=wrap_yaw(err[:,2],torch); norm_err=err/scales
    best=None; candidates=[]
    g=torch.Generator(device="cpu").manual_seed(int(c["seed"])+16)
    for lr in c["confidence_train_lr_candidates"]:
        head=ConfidenceHead(torch,int(c["confidence_code_dim"]),int(c["confidence_hidden_dim"])).to(device); opt=torch.optim.Adam(head.parameters(),lr=float(lr));
        for step in range(int(c["confidence_train_steps"])):
            idx=torch.randint(n,(min(bs,n),),generator=g,device="cpu").to(device); logv=head(codes[idx]).clamp(float(c["confidence_logvar_min"]),float(c["confidence_logvar_max"]))
            loss=0.5*(norm_err[idx].square()*torch.exp(-logv)+logv).mean(); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): pred=head(codes).clamp(float(c["confidence_logvar_min"]),float(c["confidence_logvar_max"])); nll=0.5*(norm_err.square()*torch.exp(-pred)+pred).mean()
        candidates.append({"lr":lr,"train_nll":float(nll),"head_state":head.state_dict()})
    chosen=min(candidates,key=lambda x:x["train_nll"]); head=ConfidenceHead(torch,int(c["confidence_code_dim"]),int(c["confidence_hidden_dim"])).to(device); head.load_state_dict(chosen["head_state"])
    torch.save({"model":head.state_dict(),"config":c,"selected_lr":chosen["lr"]},output/"confidence_head.pt")
    return head


def calibration(c,ctx,head,device,output):
    import torch, numpy as np
    from scripts.train_3dgs import load_target_images,load_poses
    torch_,ds,split,core,enc,dpsi,constraints,model,load_poses,load_images=ctx
    ids=[int(x) for x in core["val_ids"]]; images=load_images(ds,ids,c["width"],c["height"],device); gt=load_poses(ds,ids,device)
    with torch.no_grad():
        normalized=images.permute(0,3,1,2)*2.0-1.0; loc,view=enc(normalized); code=torch.cat((loc,view),-1); raw=dpsi(code); pred=torch.cat((raw[:,:2]+1.0,torch.remainder(torch.rad2deg(torch.atan2(raw[:,3],raw[:,2])),360.0)[:,None]),-1); e=gt-pred; e[:,2]=wrap_yaw(e[:,2],torch); logv=head(code).clamp(float(c["confidence_logvar_min"]),float(c["confidence_logvar_max"])); sigma=torch.exp(0.5*logv)*torch.tensor(c["physical_scales"],device=device)
        abs_e=e.abs(); score=sigma.mean(-1); err=abs_e.mean(-1); corr=spearman(score.cpu().numpy(),err.cpu().numpy()); cov68=(abs_e<=sigma).float().mean(0); cov95=(abs_e<=1.96*sigma).float().mean(0)
    result={"status":"calibrated" if corr>0.0 and torch.isfinite(sigma).all() else "calibration_failed","validation_count":len(ids),"mean_spearman_sigma_vs_abs_error":corr,"coverage_68":cov68.cpu().tolist(),"coverage_95":cov95.cpu().tolist(),"sigma_min":sigma.min(0).values.cpu().tolist(),"sigma_max":sigma.max(0).values.cpu().tolist(),"sigma_mean":sigma.mean(0).cpu().tolist(),"axes":["x_m","z_m","yaw_degree"]}
    write_json(output/"confidence_calibration.json",result); return result

def refine_one(torch,constraints,initial,location,view,steps,lr,prior_sigma=None,lambda_prior=0.0,eps=1e-6):
    pose=torch.nn.Parameter(initial.detach().clone()); opt=torch.optim.Adam([pose],lr=float(lr)); before=float(constraints.code_loss(pose,location,view).detach()); logs=[]; failure=None; started=time.perf_counter()
    if prior_sigma is not None: sigma=prior_sigma.detach().clone().clamp_min(eps)
    for step in range(1,int(steps)+1):
        opt.zero_grad(set_to_none=True); latent=constraints.code_loss(pose,location,view)
        if prior_sigma is None or lambda_prior==0: prior=latent.new_zeros(())
        else:
            delta=pose-initial; delta[:,2]=torch.remainder(delta[:,2]+180.0,360.0)-180.0; prior=0.5*((delta/sigma).square().sum(-1)).mean()
        total=latent+float(lambda_prior)*prior
        if not torch.isfinite(total): failure="nonfinite_loss"; break
        total.backward()
        if pose.grad is None or not torch.isfinite(pose.grad).all(): failure="invalid_pose_gradient"; break
        opt.step()
        with torch.no_grad(): pose[0,2].remainder_(360.0)
        if step in (1,int(steps)): logs.append({"step":step,"latent_loss":float(latent.detach()),"prior_loss":float(prior.detach()),"total_loss":float(total.detach())})
    after=float(constraints.code_loss(pose,location,view).detach()) if failure is None else None
    if failure is None and not torch.isfinite(pose).all(): failure="nonfinite_pose"
    return pose.detach(),{"before_latent_loss":before,"after_latent_loss":after,"final_prior_loss":float(prior.detach()) if 'prior' in locals() else None,"logs":logs,"failure":failure,"seconds":time.perf_counter()-started}


def select_validation(c,ctx,head,device,output):
    torch,ds,split,core,enc,dpsi,constraints,model,load_poses,load_images=ctx; ids=[int(x) for x in core["val_ids"]]; images=load_images(ds,ids,c["width"],c["height"],device)
    with torch.no_grad(): normalized=images.permute(0,3,1,2)*2.0-1.0; loc,view=enc(normalized); code=torch.cat((loc,view),-1); raw=dpsi(code); p0=torch.cat((raw[:,:2]+1.0,torch.remainder(torch.rad2deg(torch.atan2(raw[:,3],raw[:,2])),360.0)[:,None]),-1); sigma=torch.exp(0.5*head(code).clamp(float(c["confidence_logvar_min"]),float(c["confidence_logvar_max"]))) * torch.tensor(c["physical_scales"],device=device)
    # Validation residual spread defines the single global C prior; do not use test data.
    gt=load_poses(ds,ids,device); delta=gt-p0; delta[:,2]=wrap_yaw(delta[:,2],torch); global_sigma=delta.std(0,unbiased=True).clamp_min(torch.tensor(c["global_sigma_floor"],device=device)).clamp_max(torch.tensor(c["global_sigma_cap"],device=device))
    candidates=[]
    for lam in c["lambda_prior_candidates"]:
        vals_c=[]; vals_d=[]; fails=0
        for i in range(len(ids)):
            _,dc=refine_one(torch,constraints,p0[i:i+1],loc[i:i+1],view[i:i+1],c["refinement_steps"],c["refinement_lr"],global_sigma[None],lam)
            _,dd=refine_one(torch,constraints,p0[i:i+1],loc[i:i+1],view[i:i+1],c["refinement_steps"],c["refinement_lr"],sigma[i:i+1],lam)
            if dc["failure"] or dd["failure"]: fails+=1
            else: vals_c.append(dc["after_latent_loss"]); vals_d.append(dd["after_latent_loss"])
        candidates.append({"lambda_prior":lam,"C_mean_latent_loss":float(np.mean(vals_c)) if vals_c else None,"D_mean_latent_loss":float(np.mean(vals_d)) if vals_d else None,"common_mean_latent_loss":float(np.mean(vals_c+vals_d)) if vals_c and vals_d else None,"failure_count":fails})
    valid=[x for x in candidates if x["common_mean_latent_loss"] is not None]; selected=min(valid,key=lambda x:x["common_mean_latent_loss"]) if valid else None
    result={"protocol_version":c["protocol_version"],"validation_count":len(ids),"selection_metric":"mean latent loss across C and D on validation only","global_sigma":global_sigma.cpu().tolist(),"candidates":candidates,"selected":selected,"test_used":False}
    write_json(output/"validation_selection.json",result); return result


def bootstrap_ci(values,seed=16,n=2000):
    rng=np.random.default_rng(seed); v=np.asarray(values,float); means=[]
    for _ in range(n): means.append(float(v[rng.integers(0,len(v),len(v))].mean()))
    return {"mean":float(v.mean()),"ci95_low":float(np.percentile(means,2.5)),"ci95_high":float(np.percentile(means,97.5)),"n":int(len(v))}


def run_full(c,ctx,head,calibration_result,selection,output,device):
    import lpips, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    torch,ds,split,core,enc,dpsi,constraints,model,load_poses,load_images=ctx; ids=[int(x) for x in split["test"]]; images=load_images(ds,ids,c["width"],c["height"],device)
    with torch.no_grad(): normalized=images.permute(0,3,1,2)*2.0-1.0; loc,view=enc(normalized); code=torch.cat((loc,view),-1); raw=dpsi(code); p0=torch.cat((raw[:,:2]+1.0,torch.remainder(torch.rad2deg(torch.atan2(raw[:,3],raw[:,2])),360.0)[:,None]),-1); sigma=torch.exp(0.5*head(code).clamp(float(c["confidence_logvar_min"]),float(c["confidence_logvar_max"]))) * torch.tensor(c["physical_scales"],device=device)
    global_sigma=torch.tensor(selection["global_sigma"],device=device); lam=float(selection["selected"]["lambda_prior"]); steps=int(c["refinement_steps"]); lr=float(c["refinement_lr"])
    refined_b=[]; refined_c=[]; refined_d=[]; diags=[]
    for i,image_id in enumerate(ids):
        pb,db=refine_one(torch,constraints,p0[i:i+1],loc[i:i+1],view[i:i+1],steps,lr,None,0.0)
        pc,dc=refine_one(torch,constraints,p0[i:i+1],loc[i:i+1],view[i:i+1],steps,lr,global_sigma[None],lam)
        pd,dd=refine_one(torch,constraints,p0[i:i+1],loc[i:i+1],view[i:i+1],steps,lr,sigma[i:i+1],lam)
        refined_b.append(pb); refined_c.append(pc); refined_d.append(pd); diags.append({"image_id":image_id,"sigma":sigma[i].detach().cpu().tolist(),"confidence_score":float((-torch.log(sigma[i]).mean()).detach()),"B":db,"C":dc,"D":dd})
    pb=torch.cat(refined_b); pc=torch.cat(refined_c); pd=torch.cat(refined_d)
    gt=load_poses(ds,ids,device)
    perceptual=lpips.LPIPS(net=c["lpips_net"],version="0.1",verbose=False).to(device).eval().requires_grad_(False)
    ra=render_metrics(model,p0,images,ids,c,{"torch":torch},perceptual); rb=render_metrics(model,pb,images,ids,c,{"torch":torch},perceptual); rc=render_metrics(model,pc,images,ids,c,{"torch":torch},perceptual); rd=render_metrics(model,pd,images,ids,c,{"torch":torch},perceptual); ro=render_metrics(model,gt,images,ids,c,{"torch":torch},perceptual)
    pa=pose_metrics(p0,gt,torch); pba=pose_metrics(pb,gt,torch); pca=pose_metrics(pc,gt,torch); pda=pose_metrics(pd,gt,torch)
    sens=camera_sensitivity(model,pd[:1],c,torch); write_json(output/"render_camera_sensitivity.json",sens)
    def dif(a,b): return {k:float(b[k]-a[k]) for k in ("translation_rmse_m","translation_mae_m","rotation_geodesic_rmse_degree","rotation_geodesic_mae_degree")}
    records=[]
    for i,image_id in enumerate(ids):
        ea=pose_metrics(p0[i:i+1],gt[i:i+1],torch); eb=pose_metrics(pb[i:i+1],gt[i:i+1],torch); ec=pose_metrics(pc[i:i+1],gt[i:i+1],torch); ed=pose_metrics(pd[i:i+1],gt[i:i+1],torch)
        rows={m:{r["image_id"]:r for r in x["per_image"]}[image_id] for m,x in [("A",ra),("B",rb),("C",rc),("D",rd)]}
        records.append({"image_id":image_id,"A":ea,"B":eb,"C":ec,"D":ed,"renders":rows,"confidence":diags[i]})
    write_json(output/"per_view_results.json",{"protocol_version":c["protocol_version"],"records":records})
    comparisons={}
    for left,right in [("D","B"),("D","C")]:
        comparisons[f"{left}_vs_{right}"]={"translation_rmse_m":bootstrap_ci([r[left]["translation_rmse_m"]-r[right]["translation_rmse_m"] for r in records]),"rotation_rmse_degree":bootstrap_ci([r[left]["rotation_geodesic_rmse_degree"]-r[right]["rotation_geodesic_rmse_degree"] for r in records]),"PSNR":bootstrap_ci([r["renders"][left]["PSNR"]-r["renders"][right]["PSNR"] for r in records]),"SSIM":bootstrap_ci([r["renders"][left]["SSIM"]-r["renders"][right]["SSIM"] for r in records]),"LPIPS":bootstrap_ci([r["renders"][left]["LPIPS"]-r["renders"][right]["LPIPS"] for r in records])}
    with (output/"paired_comparison.csv").open("w",newline="") as f:
        fields=["image_id","A_translation_rmse","B_translation_rmse","C_translation_rmse","D_translation_rmse","A_rotation_rmse","B_rotation_rmse","C_rotation_rmse","D_rotation_rmse","A_PSNR","B_PSNR","C_PSNR","D_PSNR","confidence_score","sigma_x","sigma_z","sigma_yaw"]
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for r in records: w.writerow({"image_id":r["image_id"],"A_translation_rmse":r["A"]["translation_rmse_m"],"B_translation_rmse":r["B"]["translation_rmse_m"],"C_translation_rmse":r["C"]["translation_rmse_m"],"D_translation_rmse":r["D"]["translation_rmse_m"],"A_rotation_rmse":r["A"]["rotation_geodesic_rmse_degree"],"B_rotation_rmse":r["B"]["rotation_geodesic_rmse_degree"],"C_rotation_rmse":r["C"]["rotation_geodesic_rmse_degree"],"D_rotation_rmse":r["D"]["rotation_geodesic_rmse_degree"],"A_PSNR":r["renders"]["A"]["PSNR"],"B_PSNR":r["renders"]["B"]["PSNR"],"C_PSNR":r["renders"]["C"]["PSNR"],"D_PSNR":r["renders"]["D"]["PSNR"],"confidence_score":r["confidence"]["confidence_score"],"sigma_x":r["confidence"]["sigma"][0],"sigma_z":r["confidence"]["sigma"][1],"sigma_yaw":r["confidence"]["sigma"][2]})
    errors=np.array([r["A"]["translation_rmse_m"] for r in records]); scores=np.array([r["confidence"]["confidence_score"] for r in records]); plt.figure(figsize=(5,4)); plt.scatter(scores,errors,s=12); plt.xlabel("confidence score"); plt.ylabel("A translation error (m)"); plt.tight_layout(); plt.savefig(output/"confidence_vs_error.png",dpi=160); plt.close()
    summary={"protocol_version":c["protocol_version"],"status":"completed","test_count":len(ids),"calibration":calibration_result,"selection":selection,"A_direct":{"pose_metrics":pa,"render_metrics":ra["mean"]},"B_fixed_latent":{"pose_metrics":pba,"render_metrics":rb["mean"]},"C_fixed_prior":{"pose_metrics":pca,"render_metrics":rc["mean"]},"D_confidence_adaptive":{"pose_metrics":pda,"render_metrics":rd["mean"]},"oracle_camera":{"render_metrics":ro["mean"]},"paired_bootstrap":comparisons,"camera_sensitivity_passed":sens["passed"],"audit":{"test_gt_used_for_initialization":False,"test_gt_used_in_objective":False,"test_gt_used_for_confidence_training":False,"test_gt_used_for_checkpoint_selection":False,"test_target_pixels_used_for_pose_optimization":False,"test_time_rgb_refinement":False,"confidence_head_frozen_during_refinement":True,"original_networks_frozen":True,"gaussians_frozen":True,"training_started":False},"peak_cuda_memory_bytes":int(torch.cuda.max_memory_allocated(device))}
    write_json(output/"summary.json",summary)
    (output/"diagnosis.md").write_text(f"# Step16 diagnosis\n\nCalibration status: {calibration_result['status']}\n\nA translation RMSE: {pa['translation_rmse_m']:.6f} m\nB translation RMSE: {pba['translation_rmse_m']:.6f} m\nC translation RMSE: {pca['translation_rmse_m']:.6f} m\nD translation RMSE: {pda['translation_rmse_m']:.6f} m\n\nA rotation RMSE: {pa['rotation_geodesic_rmse_degree']:.6f} deg\nB rotation RMSE: {pba['rotation_geodesic_rmse_degree']:.6f} deg\nC rotation RMSE: {pca['rotation_geodesic_rmse_degree']:.6f} deg\nD rotation RMSE: {pda['rotation_geodesic_rmse_degree']:.6f} deg\n\nD is evaluated against B/C with paired bootstrap intervals. This remains a supervised-prior unknown-pose experiment, not fully unsupervised or pose-free.\n")
    return summary

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--config',type=Path,default=ROOT/'configs/Step16_confidence_adaptive.json'); parser.add_argument('--audit-only',action='store_true'); parser.add_argument('--run',action='store_true'); parser.add_argument('--smoke',action='store_true'); args=parser.parse_args()
    c=read_json(args.config.resolve()); output=resolve(c['output_dir']); output.mkdir(parents=True,exist_ok=True); audit_result=audit(args.config.resolve(),output)
    if audit_result['status']!='audit_passed': print(json.dumps(audit_result,indent=2)); return 2
    if args.audit_only: print(json.dumps(audit_result,indent=2)); return 0
    import torch
    visible=os.environ.get('CUDA_VISIBLE_DEVICES'); expected=str(c.get('physical_gpu',2)); gate={'passed':visible==expected and torch.cuda.is_available() and torch.cuda.device_count()>=1,'visible':visible,'expected':expected,'cuda_available':bool(torch.cuda.is_available()),'device_count':int(torch.cuda.device_count())}
    if not gate['passed']: result={'protocol_version':c['protocol_version'],'status':'blocked_gpu_unavailable','gpu_gate':gate,'training_started':False}; write_json(output/'smoke_summary.json',result); print(json.dumps(result,indent=2)); return 0
    device=torch.device('cuda:0'); torch.cuda.set_device(device); ctx=load_ctx(c,device)
    head=train_confidence_head(c,ctx,device,output); calibration_result=calibration(c,ctx,head,device,output)
    if calibration_result['status']!='calibrated': print(json.dumps({'status':'calibration_failed','calibration':calibration_result},indent=2)); return 3
    selection=select_validation(c,ctx,head,device,output)
    if not selection.get('selected'): return 3
    if args.smoke:
        # Smoke is validation-only and keeps the same frozen paths; full test is only --run.
        print(json.dumps({'status':'calibrated','validation_selection':selection,'calibration':calibration_result,'training_started':False},indent=2)); return 0
    if args.run:
        summary=run_full(c,ctx,head,calibration_result,selection,output,device); print(json.dumps(summary,indent=2)); return 0
    raise SystemExit('Use --audit-only, --smoke, or --run.')

if __name__=='__main__': raise SystemExit(main())
