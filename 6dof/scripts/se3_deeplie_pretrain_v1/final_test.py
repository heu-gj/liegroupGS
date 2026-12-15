"""One final test pass after immutable model, calibrator, and evaluation freeze."""
import json,math
import torch
from src.se3_deeplie_pretrain_v1.common import *
from src.se3_deeplie_pretrain_v1.data import build_split,geom,SCENES
from src.se3_deeplie_pretrain_v1.metrics import evaluate_scene
from src.se3_deeplie_pretrain_v1.inference import load_representation
from src.se3_deeplie_pretrain_v1.composition import multiscale_composition

def main():
 torch.set_num_threads(4);cfg=config();lock=json.loads((OUT/'selection_lock.json').read_text());assert lock['all9_model_selections_frozen'];assert sha(OUT/'checkpoint_manifest.json')==lock['checkpoint_manifest_sha256'];assert sha(ROOT/'configs/se3_deeplie_pretrain_v1/protocol.json')==lock['config_sha256']
 for path,h in lock['evaluation_source_hashes'].items():assert sha(ROOT/path)==h,path
 marker=OUT/'final_test_started.json';assert not marker.exists(),'Final test is one-shot; already started';write_json(marker,{'selection_lock_sha256':sha(OUT/'selection_lock.json'),'protocol_frozen':True,'scope':'single final pass of selected checkpoints, no changes allowed from test results'});data=torch.load(OUT/'frozen_data.pt',weights_only=False);heldout={}
 for si,(scene,path) in enumerate(cfg['scene_datasets'].items()):
  meta=json.loads((ROOT/path/'transforms.json').read_text());tr=data['train'][scene];p=tr['pairs'][tr['same_trajectory_mask']];gg=geom(tr['poses'][p[:,0]],tr['poses'][p[:,1]]);heldout[scene]=build_split(scene,'test',meta,data['bounds'],gg,cfg['sampling']['seed']+si*100+20,32)
 torch.save(heldout,OUT/'final_test_geometric_probes.pt');manifest=json.loads((OUT/'checkpoint_manifest.json').read_text());results={}
 for entry in manifest['entries']:
  p=ROOT/entry['best_path'];m,payload=load_representation(p,'cpu',entry['best_sha256']);cal=torch.load(ROOT/entry['calibrators_path'],weights_only=False);assert sha(ROOT/entry['calibrators_path'])==entry['calibrators_sha256'];metric={scene:evaluate_scene(m,x,cal,'cpu') for scene,x in heldout.items()};composition={scene:multiscale_composition(m,x,cal,data['bounds'],'cpu') for scene,x in heldout.items()};results.setdefault(str(entry['seed']),{})[entry['kind']]=metric;d=OUT/f"seed{entry['seed']}"/entry['kind'];write_json(d/'test_metrics.json',metric);write_json(d/'test_multiscale_composition.json',composition);print('FINAL_TEST_EVALUATED',entry['seed'],entry['kind'],flush=True)
 write_json(OUT/'final_test_summary.json',{'single_final_pass':True,'selection_lock_sha256':sha(OUT/'selection_lock.json'),'checkpoint_manifest_sha256':sha(OUT/'checkpoint_manifest.json'),'results':results,'same_scenes_unseen_trajectories':True,'unseen_scene_generalization_demonstrated':False,'test_used_for_checkpoint_or_hyperparameter_selection':False,'test_RGB_loaded':False});print('FINAL_TEST_COMPLETE',flush=True)
if __name__=='__main__':main()
