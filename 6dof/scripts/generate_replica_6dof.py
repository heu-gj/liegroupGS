#!/usr/bin/env python3
"""Habitat-Sim capture, independent full-SE(3) trajectories; no asset writes."""
import argparse,math,json,sys,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import habitat_sim,quaternion
from PIL import Image
from common import ROOT,read_config,write_json,sha

# Replica Ptex loader rotates vertices +90deg around X; supplied navmesh remains in native Y-up frame.
SIM_FROM_WORLD=np.array([[1.,0,0,0],[0,0,-1,0],[0,1,0,0],[0,0,0,1.]])
SIM_ROTATION=quaternion.from_rotation_vector(np.array([math.pi/2,0.,0.]))
def to_sim_position(pos):return SIM_FROM_WORLD[:3,:3]@np.asarray(pos)

def make_sim(cfg):
 s=habitat_sim.SimulatorConfiguration();s.scene_id=str(ROOT/cfg['stage_config']);s.scene_dataset_config_file=str(ROOT/cfg['scene_dataset_config'])
 s.gpu_device_id=cfg['physical_gpu'];s.enable_physics=False
 agent=habitat_sim.agent.AgentConfiguration();agent.sensor_specifications=[]
 for name,typ in [('rgb',habitat_sim.SensorType.COLOR),('depth',habitat_sim.SensorType.DEPTH)]:
  spec=habitat_sim.CameraSensorSpec();spec.uuid=name;spec.sensor_type=typ;spec.sensor_subtype=habitat_sim.SensorSubType.PINHOLE
  spec.resolution=[cfg['height'],cfg['width']];spec.hfov=cfg['hfov_deg'];spec.position=[0.,0.,0.];agent.sensor_specifications.append(spec)
 sim=habitat_sim.Simulator(habitat_sim.Configuration(s,[agent]));sim.seed(cfg['seed'])
 if not sim.pathfinder.is_loaded:
  assert sim.pathfinder.load_nav_mesh(str(Path(cfg['replica_root'])/cfg['scene']/'habitat/mesh_semantic.navmesh'))
 sim.pathfinder.seed(cfg['seed']);return sim

def rot(axis,angle):return quaternion.from_rotation_vector(np.array(axis)*angle)

def path_samples(points,n):
 dist=np.r_[0,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
 return np.stack([np.interp(np.linspace(0,dist[-1],n),dist,points[:,i]) for i in range(3)],-1)

def capture(cfg,probe=False):
 sim=make_sim(cfg);agent=sim.initialize_agent(0);pf=sim.pathfinder
 print('SCENE_LOADED',cfg['scene'],'bounds',pf.get_bounds(),'area',pf.navigable_area,flush=True)
 dataset=ROOT/cfg['dataset_dir'];validation=ROOT/cfg['output_dir']/'preflight'
 if probe:
  p=pf.get_random_navigable_point();state=habitat_sim.AgentState();state.position=to_sim_position(np.array(p)+[0,1.4,0]);state.rotation=SIM_ROTATION;agent.set_state(state)
  obs=sim.get_sensor_observations();write_json(validation/'habitat_scene_probe.json',{'scene':cfg['scene'],'habitat_version':habitat_sim.__version__,'nav_bounds':[np.asarray(v).tolist() for v in pf.get_bounds()],'navigable_area_m2':pf.navigable_area,'floor_point':np.array(p).tolist(),'rgb_shape':list(obs['rgb'].shape),'rgb_std':float(obs['rgb'][...,:3].std()),'depth_minmax':[float(obs['depth'].min()),float(obs['depth'].max())]})
  Image.fromarray(obs['rgb'][...,:3]).save(validation/'habitat_scene_probe.png');sim.close();return
 if dataset.exists():raise FileExistsError(dataset)
 dataset.mkdir(parents=True);(dataset/'rgb').mkdir();(dataset/'depth').mkdir()
 rng=np.random.default_rng(cfg['seed']);frames=[];rejected=0;checks=[]
 splitlabels=['train']*cfg['split_trajectory_counts'][0]+['val']*cfg['split_trajectory_counts'][1]+['test']*cfg['split_trajectory_counts'][2]
 # Seeded permutation makes split membership independent of capture order.
 splitlabels=np.array(splitlabels)[rng.permutation(cfg['trajectory_count'])].tolist()
 for tid in range(cfg['trajectory_count']):
  accepted=False
  for attempt in range(250):
   p1=pf.get_random_navigable_point();p2=pf.get_random_navigable_point()
   path=habitat_sim.ShortestPath();path.requested_start=p1;path.requested_end=p2
   if not pf.find_path(path) or not .7<path.geodesic_distance<2.8:continue
   floor=cfg.get('capture_floor_y',-.968869)
   if floor is not None and (abs(p1[1]-floor)>.08 or abs(p2[1]-floor)>.08):continue
   positions=path_samples(np.array(path.points),cfg['frames_per_trajectory'])
   if floor is None and np.ptp(positions[:,1])>.16:continue
   if not all(pf.is_navigable(np.array(p,dtype=np.float32)) for p in positions):continue
   yaw0=rng.uniform(-np.pi,np.pi);yawspan=rng.uniform(-.5,.5)
   phase=rng.uniform(0,2*np.pi,3);height0=rng.uniform(1.30,1.50)
   traj=[]
   for fi,p in enumerate(positions):
    u=fi/(len(positions)-1);roll=math.radians(14)*math.sin(phase[0]+u*2.4);pitch=math.radians(19)*math.sin(phase[1]+u*2.0)
    yaw=yaw0+yawspan*(u-.5);height=height0+.16*math.sin(phase[2]+u*2.5)
    pos=p+np.array([0.,height,0.]);q=rot([0,1,0],yaw)*rot([1,0,0],pitch)*rot([0,0,1],roll)
    state=habitat_sim.AgentState();state.position=to_sim_position(pos).astype(np.float32);state.rotation=SIM_ROTATION*q;agent.set_state(state)
    # Validate actual sensor-depth clearance because this build has no Bullet raycasts.
    clear_state=habitat_sim.AgentState();clear_state.position=to_sim_position(pos).astype(np.float32);clearance=[]
    for direction_q in [quaternion.quaternion(1,0,0,0),rot([0,1,0],math.pi),rot([0,1,0],math.pi/2),rot([0,1,0],-math.pi/2),rot([1,0,0],math.pi/2),rot([1,0,0],-math.pi/2)]:
     clear_state.rotation=SIM_ROTATION*direction_q;agent.set_state(clear_state);dd=sim.get_sensor_observations()['depth'];dv=dd[np.isfinite(dd)&(dd>0)]
     clearance.append(float(dv.min()) if len(dv) else 0.)
    if min(clearance)<.12:break
    agent.set_state(state)
    obs=sim.get_sensor_observations();rgb=obs['rgb'][...,:3];depth=obs['depth'].astype(np.float32)
    valid=np.isfinite(depth)&(depth>.15)&(depth<20.)
    if valid.mean()<.98 or rgb.std()<15 or np.quantile(depth,.05)<.2:break
    sensor=agent.get_state().sensor_states['rgb'];t=np.eye(4);t[:3,:3]=quaternion.as_rotation_matrix(sensor.rotation);t[:3,3]=sensor.position
    t=np.linalg.inv(SIM_FROM_WORLD)@t
    tcv=t@np.diag([1.,-1.,-1.,1.])
    traj.append((rgb.copy(),depth.copy(),tcv,t,[math.degrees(roll),math.degrees(pitch),math.degrees(yaw)],height))
   if len(traj)!=len(positions):rejected+=1;continue
   if cfg.get('avoid_cross_split_near_poses'):
    prior=np.array([f['T_c2w'] for f in frames if f['split']!=splitlabels[tid]])
    if len(prior):
     current=np.array([entry[2] for entry in traj])
     separation=np.linalg.norm(current[:,None,:3,3]-prior[None,:,:3,3],axis=-1)
     trace=np.einsum('iab,jab->ij',current[:,:3,:3],prior[:,:3,:3])
     if np.any((separation<.05)&(trace>1+2*np.cos(np.radians(5)))):
      rejected+=1;continue
   accepted=True;break
  if not accepted:raise RuntimeError(f'Unable to produce valid trajectory {tid}')
  for fi,(rgb,depth,t,tgl,angles,height) in enumerate(traj):
   idx=len(frames);rgbp=f'rgb/{idx:06d}.png';dp=f'depth/{idx:06d}.npy'
   Image.fromarray(rgb).save(dataset/rgbp);np.save(dataset/dp,depth)
   frames.append({'frame_id':idx,'trajectory_id':f'traj_{tid:03d}','trajectory_frame':fi,'scene_id':cfg['scene'],'split':splitlabels[tid],
                  'rgb':rgbp,'depth':dp,'T_c2w':t.tolist(),'T_w2c':np.linalg.inv(t).tolist(),'T_c2w_habitat_opengl':tgl.tolist(),
                  'capture_roll_pitch_yaw_deg':angles,'camera_height_m':height,'floor_nav_point':positions[fi].tolist(),
                  'rgb_sha256':sha(dataset/rgbp),'depth_sha256':sha(dataset/dp)})
  print('CAPTURED',tid,splitlabels[tid],len(frames),flush=True)
 fx=cfg['width']/(2*np.tan(np.radians(cfg['hfov_deg'])/2));k=[[fx,0,cfg['width']/2],[0,fx,cfg['height']/2],[0,0,1]]
 meta={'local_stage_override':cfg['stage_config'],'local_stage_override_sha256':sha(ROOT/cfg['stage_config']),'version':cfg['version'],'scene_id':cfg['scene'],'source_root':cfg['replica_root'],'habitat_version':habitat_sim.__version__,
       'T_sim_from_canonical_world':SIM_FROM_WORLD.tolist(),'width':cfg['width'],'height':cfg['height'],'K':k,'seed':cfg['seed'],'coordinate_convention':'Canonical native navmesh world +Y up; Habitat rendered world = Rx(+90deg) @ canonical; OpenCV camera +X right +Y down +Z forward; T_c2w_cv=T_c2w_gl@diag(1,-1,-1,1); pixel centres (u+0.5,v+0.5)',
       'split_rule':f"whole independent shortest-path trajectories, seeded TRAIN/VAL/TEST assignment {cfg['split_trajectory_counts']}; no adjacent-frame random split",
       'trajectory_rejections':rejected,'collision_checks':'navmesh floor path; six-direction actual depth clearance >=0.12m for every accepted frame; forward >=98% valid depth and RGB std>=15; physics raycast unavailable','frames':frames}
 write_json(dataset/'transforms.json',meta)
 receipt=ROOT/cfg.get('capture_manifest','data/manifests/replica_office0_6dof_v2.json')
 write_json(receipt,{'transforms':str((dataset/'transforms.json').relative_to(ROOT)),'sha256':sha(dataset/'transforms.json'),'frame_count':len(frames),'source_assets':{str(p):sha(p) for p in [Path(cfg['replica_root'])/'replica.scene_dataset_config.json',Path(cfg['replica_root'])/cfg['scene']/'habitat/replica_stage.stage_config.json',Path(cfg['replica_root'])/cfg['scene']/'habitat/mesh_semantic.navmesh']}})
 sim.close()

def audit_clearance(cfg):
 sim=make_sim(cfg);agent=sim.initialize_agent(0);dataset=ROOT/cfg['dataset_dir'];meta=json.loads((dataset/'transforms.json').read_text());rows=[]
 # Render all six world-aligned cube directions. No Bullet raycast is claimed.
 # Each 80-degree image includes its axis centre; corner blind regions are recorded.
 directions=[quaternion.quaternion(1,0,0,0),rot([0,1,0],math.pi),rot([0,1,0],math.pi/2),rot([0,1,0],-math.pi/2),rot([1,0,0],math.pi/2),rot([1,0,0],-math.pi/2)]
 for f in meta['frames']:
  minima=[];state=habitat_sim.AgentState();state.position=to_sim_position(np.array(f['T_c2w'])[:3,3]).astype(np.float32)
  for q in directions:
   state.rotation=SIM_ROTATION*q;agent.set_state(state);depth=sim.get_sensor_observations()['depth'];valid=depth[np.isfinite(depth)&(depth>0)]
   minima.append(float(valid.min()) if len(valid) else 0.)
  rows.append({'frame_id':f['frame_id'],'six_direction_depth_min_m':minima,'passed':min(minima)>.10})
 sim.close();write_json(ROOT/cfg['output_dir']/'validation/camera_clearance.json',{'passed':all(x['passed'] for x in rows),'method':'six world-axis depth sensor renders; physics/Bullet raycasts unavailable; not a full swept collision volume test','frames':rows});print('CLEARANCE',sum(r['passed'] for r in rows),len(rows),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--probe',action='store_true');p.add_argument('--audit-clearance',action='store_true');args=p.parse_args()
 if args.audit_clearance: audit_clearance(read_config())
 else: capture(read_config(),args.probe)
