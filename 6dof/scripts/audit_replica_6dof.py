#!/usr/bin/env python3
import sys,json,math,collections
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image,ImageDraw
from common import ROOT,read_config,write_json,sha

def project_overlap(a,b,root,k,hw):
    # Habitat pinhole depth is camera-forward z depth; sample actual pixels, reproject into B.
    h,w=hw;da=np.load(root/a['depth']);db=np.load(root/b['depth']);yy,xx=np.meshgrid(np.arange(3,h,6),np.arange(3,w,6),indexing='ij')
    za=da[yy,xx];pixels=np.stack((xx+.5,yy+.5,np.ones_like(xx)),-1);points=(pixels@np.linalg.inv(k).T)*za[...,None]
    ta=np.array(a['T_c2w']);tb=np.array(b['T_w2c']);world=points@ta[:3,:3].T+ta[:3,3];cam=world@tb[:3,:3].T+tb[:3,3];p=cam@k.T
    uv=p[...,:2]/np.maximum(p[...,2:],1e-8);uu=np.floor(uv[...,0]).astype(int);vv=np.floor(uv[...,1]).astype(int)
    mask=(cam[...,2]>.05)&(uu>=0)&(uu<w)&(vv>=0)&(vv<h)&(za>.05)
    ids=np.where(mask);good=np.abs(db[vv[ids],uu[ids]]-cam[...,2][ids])<(.03+.025*cam[...,2][ids])
    fraction=float(good.sum()/mask.size);color=[]
    if good.any():
      ia=np.array(Image.open(root/a['rgb']),dtype=float)/255;ib=np.array(Image.open(root/b['rgb']),dtype=float)/255
      color=np.abs(ia[yy[ids][good],xx[ids][good]]-ib[vv[ids][good],uu[ids][good]]).mean()
    return fraction,float(color) if len(str(color)) and np.isscalar(color) else None

def run():
 cfg=read_config();root=ROOT/cfg['dataset_dir'];meta=json.loads((root/'transforms.json').read_text());fs=meta['frames'];k=np.array(meta['K']);hw=(meta['height'],meta['width'])
 t=np.array([f['T_c2w'] for f in fs]);inv=np.array([f['T_w2c'] for f in fs]);r=t[:,:3,:3];angles=np.array([f['capture_roll_pitch_yaw_deg'] for f in fs]);checks={}
 checks['c2w_w2c_max']=float(np.max(np.abs(t@inv-np.eye(4))))
 checks['orthogonality_max']=float(np.max(np.abs(r.transpose(0,2,1)@r-np.eye(3))))
 checks['det_error_max']=float(np.max(np.abs(np.linalg.det(r)-1)))
 checks['opengl_opencv_conversion_max']=max(float(np.max(np.abs(np.array(f['T_c2w_habitat_opengl'])@np.diag([1,-1,-1,1])-np.array(f['T_c2w'])))) for f in fs)
 groups=collections.defaultdict(list)
 for f in fs:groups[f['trajectory_id']].append(f)
 dist=[];rot=[];overlaps=[]
 for tid,frames in groups.items():
  for a,b in zip(frames[:-1],frames[1:]):
   ta=np.array(a['T_c2w']);tb=np.array(b['T_c2w']);dist.append(float(np.linalg.norm(ta[:3,3]-tb[:3,3])));rot.append(float(np.degrees(np.arccos(np.clip((np.trace(ta[:3,:3].T@tb[:3,:3])-1)/2,-1,1)))))
   ov,ce=project_overlap(a,b,root,k,hw);overlaps.append({'frame_a':a['frame_id'],'frame_b':b['frame_id'],'depth_consistent_overlap':ov,'reprojected_rgb_mae':ce})
 splits={s:[f for f in fs if f['split']==s] for s in ['train','val','test']}
 trajectory_leak=any(len({f['split'] for f in frames})>1 for frames in groups.values())
 duplicates=len({f['rgb_sha256'] for f in fs})!=len(fs)
 cross=[]
 for sa,sb in [('train','val'),('train','test'),('val','test')]:
  aa=splits[sa];bb=splits[sb];ds=[];near=0
  for a in aa:
   at=np.array(a['T_c2w']);dd=[]
   for b in bb:
    bt=np.array(b['T_c2w']);d=np.linalg.norm(at[:3,3]-bt[:3,3]);angle=np.degrees(np.arccos(np.clip((np.trace(at[:3,:3].T@bt[:3,:3])-1)/2,-1,1)))
    if d<.05 and angle<5:near+=1
    dd.append(d)
   ds.append(min(dd))
  cross.append({'split_a':sa,'split_b':sb,'min_translation_separation_m':min(ds),'near_duplicate_pairs_under_5cm_5deg':near,'note':'same-scene geometry and visual overlap expected; trajectories and frame hashes are disjoint'})
 checks['file_hashes_match']=all(sha(root/f[key])==f[key+'_sha256'] for f in fs for key in ['rgb','depth'])
 checks['whole_trajectory_split_disjoint']=not trajectory_leak;checks['rgb_hashes_unique']=not duplicates
 def stats(x):
  x=np.array(x);return {'min':float(x.min()),'max':float(x.max()),'mean':float(x.mean()),'std':float(x.std()),'p10':float(np.quantile(x,.1)),'p50':float(np.median(x)),'p90':float(np.quantile(x,.9))}
 capture_axes=['roll','pitch','yaw'];distribution={'translation_world_m':{axis:stats(t[:,i,3]) for i,axis in enumerate(['x','y','z'])},'capture_rotation_deg':{axis:stats(angles[:,i]) for i,axis in enumerate(capture_axes)},'adjacent_translation_m':stats(dist),'adjacent_rotation_geodesic_deg':stats(rot),'adjacent_depth_overlap':stats([x['depth_consistent_overlap'] for x in overlaps])}
 clearance=ROOT/cfg['output_dir']/'validation/camera_clearance.json';clearance_report=json.loads(clearance.read_text()) if clearance.exists() else {'passed':False};checks['all_direction_clearance_passed']=clearance_report['passed']
 passed=all(v if isinstance(v,bool) else v<1e-6 for v in checks.values()) and distribution['adjacent_depth_overlap']['p10']>.3 and all(c['near_duplicate_pairs_under_5cm_5deg']==0 for c in cross)
 result={'passed':passed,'scene':meta['scene_id'],'frame_count':len(fs),'trajectory_count':len(groups),'split_frames':{s:len(fr) for s,fr in splits.items()},'split_trajectories':{s:len({f['trajectory_id'] for f in fr}) for s,fr in splits.items()},'checks':checks,'distribution':distribution,'cross_split_checks':cross,'overlap_pairs':overlaps,'coordinate_convention':meta['coordinate_convention'],'capture_collision_annotation_correction':'Original capture attempted Bullet raycasts but the installed build lacks Bullet; those calls supplied no collision evidence. Actual camera clearance is separately validated with six-direction depth renders.','leakage_scope':'No shared trajectories, frame hashes, or near-identical 5cm/5deg cameras across splits; independent routes may observe the same scene surfaces.','depth_reprojection_evidence':'Correct OpenGL->OpenCV axes, camera-forward z depth and +0.5 pixel centres are checked by consecutive actual Habitat views.'}
 out=ROOT/cfg['output_dir']/'validation';write_json(out/'dataset_audit.json',result)
 gallery=Image.new('RGB',(5*meta['width'],4*(meta['height']+20)))
 draw=ImageDraw.Draw(gallery)
 for idx,(tid,frames) in enumerate(groups.items()):
  im=Image.open(root/frames[len(frames)//2]['rgb']);x=idx%5*meta['width'];y=idx//5*(meta['height']+20);gallery.paste(im,(x,y));draw.text((x,y+meta['height']),f'{tid} {frames[0]["split"]}',fill='white')
 gallery.save(out/'trajectory_gallery.png');print(json.dumps({k:v for k,v in result.items() if k!='overlap_pairs'},indent=2));assert passed
if __name__=='__main__':run()
