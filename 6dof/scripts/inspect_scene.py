import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from generate_replica_6dof import *
cfg=read_config();sim=make_sim(cfg)
a=sim.get_stage_template_manager()
print('STAGE_HANDLES',a.get_template_handles())
for handle in a.get_template_handles():
 obj=a.get_template_by_handle(handle)
 print('STAGE',handle)
 for k in ['orient_up','orient_front','render_asset_handle','collision_asset_handle','scale','units_to_meters']:
  print(k,getattr(obj,k,None))
print('SCENE_BOUNDS',sim.get_active_scene_graph().get_root_node().cumulative_bb)
print('NAV_POINTS',[np.array(sim.pathfinder.get_random_navigable_point()).tolist() for _ in range(5)])
print('SEMANTIC',sim.semantic_scene.aabb if sim.semantic_scene else None)
print('RECOMPUTE_Y_UP')
settings=habitat_sim.NavMeshSettings();settings.set_defaults()
print('RECOMPUTE',sim.recompute_navmesh(sim.pathfinder,settings));print('NAV_NEW',sim.pathfinder.get_bounds(),[np.array(sim.pathfinder.get_random_navigable_point()).tolist() for _ in range(3)])
sim.close()
