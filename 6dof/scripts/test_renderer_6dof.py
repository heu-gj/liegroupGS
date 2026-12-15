#!/usr/bin/env python3
"""Actual CUDA gsplat image/projection and camera-gradient checks, six DOFs."""
import sys,json,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch,numpy as np
from src.cameras.se3 import se3_exp,update_pose,inverse
from src.gs.renderer_6dof import render_gaussians,project_points
from src.gs.gaussian_model import GaussianModel
from common import ROOT,read_config,write_json

def run():
 assert torch.cuda.is_available();torch.set_num_threads(4);torch.manual_seed(23);device='cuda';dtype=torch.float32
 n=35;xyz=torch.randn(n,3,device=device)*torch.tensor([.6,.45,.3],device=device);xyz[:,2]+=2.4
 colors=torch.rand(n,3,device=device)*.8+.1;scales=torch.rand(n,3,device=device)*.045+.04
 quats=torch.randn(n,4,device=device);quats/=quats.norm(dim=-1,keepdim=True)
 values=dict(means=xyz,quats=quats,scales=scales,opacities=torch.full((n,),.8,device=device),colors=colors)
 k=torch.tensor([[70.,0,48.],[0,70.,36.],[0,0,1]],device=device);t=torch.eye(4,device=device);checks={};width=96;height=72
 # Analytic single-point OpenCV geometry is independent of Exp/Log roundtrip.
 pts=torch.tensor([[0.,0.,2.],[.2,0.,2.],[0.,.2,2.]],device=device)
 uv,z=project_points(pts,t,k);expected=torch.tensor([[48.,36.],[55.,36.],[48.,43.]],device=device)
 checks['opencv_projection_max_pixels']=float((uv-expected).abs().max())
 offset=torch.zeros(6,device=device);offset[0]=.1;uvtx,_=project_points(pts,update_pose(t,offset),k)
 checks['positive_camera_x_shifts_image_left']=bool((uvtx[:,0]<uv[:,0]).all())
 offset.zero_();offset[1]=.1;uvty,_=project_points(pts,update_pose(t,offset),k)
 checks['positive_camera_y_shifts_image_up']=bool((uvty[:,1]<uv[:,1]).all())
 # Render a single off-axis Gaussian; centroid confirms renderer pixel axes and +Z visibility.
 one=dict(means=pts[1:2].clone(),quats=torch.tensor([[1.,0,0,0]],device=device),scales=torch.full((1,3),.04,device=device),opacities=torch.tensor([.9],device=device),colors=torch.ones(1,3,device=device))
 image,alpha,_=render_gaussians(one,t,k,width,height);a=alpha[0,:,:,0];yy,xx=torch.meshgrid(torch.arange(height,device=device)+.5,torch.arange(width,device=device)+.5,indexing='ij')
 centroid=torch.stack(((a*xx).sum(),(a*yy).sum()))/a.sum();checks['gsplat_centroid_pixel_error']=float((centroid-uv[1]).abs().max());checks['positive_z_gaussian_visible']=float(a.sum())>1
 image0=render_gaussians(values,t,k,width,height)[0].detach()
 truth=se3_exp(torch.tensor([.025,-.018,.012,.015,-.02,.012],device=device));target=render_gaussians(values,truth,k,width,height)[0].detach()
 xi=torch.zeros(6,device=device,requires_grad=True)
 def loss(v):return (render_gaussians(values,update_pose(t,v),k,width,height)[0]-target).square().mean()
 val=loss(xi);grad,=torch.autograd.grad(val,xi);rows=[]
 eps=.001
 for i,label in enumerate(['tx','ty','tz','rx','ry','rz']):
  step=torch.zeros_like(xi);step[i]=eps
  fd=float((loss(step)-loss(-step))/(2*eps));ad=float(grad[i]);rel=abs(ad-fd)/max(abs(ad),abs(fd),1e-7)
  delta=float((render_gaussians(values,update_pose(t,step),k,width,height)[0]-image0).abs().mean())
  rows.append(dict(dof=label,autograd=ad,finite_difference=fd,relative_error=rel,image_change_mean_abs=delta,
                   passed=bool(abs(ad)>1e-7 and delta>1e-6 and (rel<.08 or abs(ad-fd)<1e-5))))
 checks['six_dof_render_gradients']=all(r['passed'] for r in rows)
 # Identical saved state and optimizer state must reproduce both current rendering and next step.
 model=GaussianModel(xyz,colors,torch.full_like(xyz,.05));optimizer=torch.optim.Adam(model.parameters(),lr=.001)
 def step(m,o):
  o.zero_grad();pred=render_gaussians(m.values(),t,k,width,height)[0];l=(pred-target).square().mean();l.backward();o.step()
 step(model,optimizer);path=ROOT/read_config()['output_dir']/'validation/checkpoint_roundtrip.pt'
 torch.save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),'rng':torch.get_rng_state()},path)
 restored=GaussianModel(xyz,colors,torch.full_like(xyz,.05));payload=torch.load(path,map_location=device,weights_only=False);restored.load_state_dict(payload['model']);opt2=torch.optim.Adam(restored.parameters(),lr=.001);opt2.load_state_dict(payload['optimizer'])
 checks['checkpoint_render_max']=float((render_gaussians(model.values(),t,k,width,height)[0]-render_gaussians(restored.values(),t,k,width,height)[0]).abs().max())
 step(model,optimizer);step(restored,opt2);checks['checkpoint_resume_parameter_max']=max(float((v-restored.state_dict()[k1]).abs().max()) for k1,v in model.state_dict().items())
 # CPU/GPU projection comparison; gsplat has no equivalent formal CPU rasterizer.
 uv_cpu,_=project_points(pts.cpu(),truth.cpu(),k.cpu());uv_gpu,_=project_points(pts,truth,k);checks['cpu_gpu_projection_max_pixels']=float((uv_cpu-uv_gpu.cpu()).abs().max())
 passed=checks['opencv_projection_max_pixels']<1e-5 and checks['positive_camera_x_shifts_image_left'] and checks['positive_camera_y_shifts_image_up'] and checks['gsplat_centroid_pixel_error']<.15 and checks['positive_z_gaussian_visible'] and checks['six_dof_render_gradients'] and checks['checkpoint_render_max']<1e-7 and checks['checkpoint_resume_parameter_max']<1e-6 and checks['cpu_gpu_projection_max_pixels']<1e-4
 from PIL import Image
 Image.fromarray((image0[0].clamp(0,1).cpu().numpy()*255).astype(np.uint8)).save(path.parent/'synthetic_render.png')
 result={'passed':passed,'checks':checks,'six_dof':rows,'backend':'gsplat 1.4.0 CUDA','cpu_gpu_scope':'SE3 and projection; CUDA gsplat is verified by analytic projection, pixel centroids, and finite differences; no CPU replacement renderer','checkpoint_resume_tolerance':1e-6,'checkpoint_resume_tolerance_reason':'float32 CUDA rasterization backward uses atomic reductions; state and current rendering are exact, next-step parameters may differ at sub-micro precision','GPU':torch.cuda.get_device_name(0)}
 write_json(path.parent/'renderer.json',result);print(json.dumps(result,indent=2));assert passed
if __name__=='__main__':run()
