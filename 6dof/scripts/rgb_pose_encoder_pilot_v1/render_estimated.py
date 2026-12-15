"""Common frozen E0 model, estimated RGB-only cameras and separate GT oracle."""
import csv,json,time
import numpy as np,torch
from PIL import Image,ImageDraw
from src.rgb_pose_encoder_pilot_v1.common import *
from src.rgb_pose_encoder_pilot_v1.data import load_rgb,load_poses,frames
from src.gs.gaussian_model import GaussianModel
from src.gs.renderer_6dof import render_gaussians
from src.gs.losses import render_loss,psnr,ssim
from src.gs.perceptual import make_lpips

def main():
 assert torch.cuda.is_available();torch.set_num_threads(4);assert (OUT/'test_pose_summary.json').exists();lock=json.loads((OUT/'selection_lock.json').read_text());assert all(sha(ROOT/p)==h for p,h in lock['source_sha256'].items());source=ROOT/'outputs/replica_6dof_baseline_v1/pilot_seed0_v1';orig=json.loads((source/'summary.json').read_text());path=ROOT/orig['methods']['E0']['checkpoint'];assert sha(path)==orig['methods']['E0']['checkpoint_sha256'];payload=torch.load(path,map_location='cuda',weights_only=False);state=payload['gaussians'];m=GaussianModel(state['xyz'],state['color'].sigmoid(),state['log_scale'].exp());m.load_state_dict(state);m.requires_grad_(False);before=digest(m);root,meta,fs=frames('test');images,ids=load_rgb('test','cuda');target=(images*.5+.5).permute(0,2,3,1);gt=load_poses('test','cuda');k=torch.tensor(meta['K'],device='cuda');metric,provenance=make_lpips('cuda');metric.requires_grad_(False);write_json(OUT/'lpips_provenance.json',provenance);poses={kind:torch.load(OUT/kind/'test_RGB_only_predictions.pt',map_location='cuda',weights_only=False)['predicted_T_c2w'] for kind in ['A','B','C']};poses['oracle_camera']=gt;rows=[];imgs={};start=time.monotonic()
 with torch.no_grad():
  for mode,cameras in poses.items():
   rendered=[];t=time.monotonic()
   for i,f in enumerate(fs):
    pred=render_gaussians(m.values(),cameras[i],k,meta['width'],meta['height'])[0].clamp(0,1);truth=target[i:i+1];loss,_=render_loss(pred,truth,.2);lp=float(metric(pred.permute(0,3,1,2)*2-1,truth.permute(0,3,1,2)*2-1).mean());rows.append({'method':mode,'camera_mode':'oracle_camera' if mode=='oracle_camera' else 'estimated_camera_RGB_only','frame_id':f['frame_id'],'trajectory_id':f['trajectory_id'],'PSNR':float(psnr(pred,truth)),'SSIM':float(ssim(pred,truth)),'LPIPS':lp,'render_loss':float(loss)});rendered.append(pred[0].cpu().numpy())
   imgs[mode]=rendered;print('RENDERED',mode,time.monotonic()-t,flush=True)
 after=digest(m);assert before==after;assert all(p.grad is None for p in m.parameters());summary=[]
 for mode in poses:
  rr=[r for r in rows if r['method']==mode];summary.append({'method':mode,'camera_mode':rr[0]['camera_mode'],'frames':45,**{key:float(np.mean([r[key] for r in rr])) for key in ['PSNR','SSIM','LPIPS','render_loss']}})
 with (OUT/'estimated_camera_rendering.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
 with (OUT/'per_view_rendering.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 # Representative failures chosen only post-evaluation, no model changes.
 failing=[]
 for kind in ['A','B','C']:
  met=json.loads((OUT/kind/'test_metrics.json').read_text());idx=int(np.argmax(met['per_view_translation_m']));failing.append(idx)
 chosen=list(dict.fromkeys([0,22,44]+failing));W,H=160,120;gallery=Image.new('RGB',(5*W,len(chosen)*(H+24)));draw=ImageDraw.Draw(gallery)
 for ri,i in enumerate(chosen):
  pictures=[target[i].cpu().numpy()]+[imgs[mode][i] for mode in ['A','B','C','oracle_camera']]
  for ci,(label,im) in enumerate(zip(['test target','A estimated','B estimated','C estimated','GT oracle'],pictures)):
   gallery.paste(Image.fromarray((np.clip(im,0,1)*255).astype(np.uint8)),(ci*W,ri*(H+24)));draw.text((ci*W,ri*(H+24)+H),f'{ids[i]} {label}',fill='white')
 gallery.save(OUT/'estimated_vs_oracle_gallery.png');ref=orig['methods']['E0']['oracle_camera'];oracle=next(r for r in summary if r['method']=='oracle_camera');report={'completed':True,'source_E0_checkpoint':str(path.relative_to(ROOT)),'source_SHA256':sha(path),'frozen_Gaussian_digest_before':before,'frozen_Gaussian_digest_after':after,'same_K_and_renderer_all_methods':True,'K':meta['K'],'width':160,'height':120,'GPU':torch.cuda.get_device_name(0),'estimated_camera_pose_source':'persisted RGB-only predictions, no test GT initialization, alignment, optimization, or latent refinement','oracle_camera':'test GT used only for separate diagnostic rendering and final metrics','scene_scope':'E0 trained with GT TRAIN cameras; known built scene with unknown test camera estimation, not pose-free reconstruction','summary':summary,'original_oracle_delta':{key:oracle[key]-ref[key] for key in ['PSNR','SSIM','LPIPS']},'seconds':time.monotonic()-start,'Gaussian_optimized':False,'test_used_for_selection':False};write_json(OUT/'rendering_summary.json',report);print('FROZEN_ESTIMATED_CAMERA_RENDERING_COMPLETE')
if __name__=='__main__':main()
