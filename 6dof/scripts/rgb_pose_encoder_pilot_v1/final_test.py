"""Predict test poses from RGB ONLY; persist predictions before reading GT tensors."""
import json,csv,time
import numpy as np,torch
from src.rgb_pose_encoder_pilot_v1.common import *
from src.rgb_pose_encoder_pilot_v1.data import load_rgb,load_poses,frames
from src.rgb_pose_encoder_pilot_v1.evaluation import *

def main():
 assert torch.cuda.is_available();torch.set_num_threads(4);lock=json.loads((OUT/'selection_lock.json').read_text());assert lock['all3_checkpoint_selections_frozen'];assert sha(OUT/'checkpoint_manifest.json')==lock['checkpoint_manifest_sha256'];assert all(sha(ROOT/p)==h for p,h in lock['source_sha256'].items());assert not (OUT/'final_test_started.json').exists();write_json(OUT/'final_test_started.json',{'selection_lock_sha256':sha(OUT/'selection_lock.json'),'test_GT_tensor_loaded':False,'prediction_inputs':'RGB only; teacher decoder receives predicted latent, never test teacher latent','time_unix':time.time()});images,ids=load_rgb('test','cuda');manifest=json.loads((OUT/'checkpoint_manifest.json').read_text());predictions={};summaries={}
 for e in manifest['entries']:
  kind=e['kind'];assert sha(ROOT/e['best_path'])==e['best_sha256'];m,p=load_checkpoint(ROOT/e['best_path'],'cuda');teacherbefore=None if m.teacher is None else digest(m.teacher)
  with torch.no_grad():
   for _ in range(5):infer(m,images)
   torch.cuda.synchronize();start=time.monotonic()
   for _ in range(10):T,y=infer(m,images)
   torch.cuda.synchronize();elapsed=time.monotonic()-start
  assert teacherbefore==(None if m.teacher is None else digest(m.teacher));predictions[kind]=T.detach().clone();lat=y.detach().clone();torch.save({'predicted_T_c2w':T.cpu(),'predicted_normalized_latent_or_head':lat.cpu(),'frame_ids':ids,'RGB_only_inference':True,'GT_test_not_yet_loaded':True,'selected_checkpoint_sha256':e['best_sha256']},OUT/kind/'test_RGB_only_predictions.pt');summaries[kind]={'inference_ms_per_image_batched':elapsed/10/len(images)*1000,'inference_ms_per45_frames':elapsed/10*1000,'prediction_pose_sha256':td(T),'prediction_file_sha256':sha(OUT/kind/'test_RGB_only_predictions.pt'),'RGB_only':True,'teacher_unchanged':True,'test_GT_used_in_prediction':False};del m
 # This explicit marker is written after ALL methods finish and predictions persist.
 write_json(OUT/'test_predictions_frozen_before_GT.json',{'all3_RGB_predictions_saved':True,'prediction_tensor_sha256':{k:td(v) for k,v in predictions.items()},'GT_test_pose_tensors_constructed':False,'time_unix':time.time()})
 gt=load_poses('test','cuda');_,_,fs=frames('test');per=[];metricrows=[]
 for kind,pred in predictions.items():
  before=td(pred);met=metrics(pred,gt);assert met['valid_SE3'];assert td(pred)==before;summaries[kind]['metrics']=met;write_json(OUT/kind/'test_metrics.json',met)
  for i,f in enumerate(fs):
   row={'kind':kind,'frame_id':f['frame_id'],'trajectory_id':f['trajectory_id'],'rgb_path':f['rgb'],'translation_error_m':met['per_view_translation_m'][i],'rotation_geodesic_error_deg':met['per_view_rotation_deg'][i],'prediction_source':'RGB_only_no_refinement'}
   for a,axis in enumerate('xyz'):row[f'pred_{axis}_m']=float(pred[i,a,3]);row[f'GT_{axis}_m']=float(gt[i,a,3]);row[f'error_{axis}_m']=float(pred[i,a,3]-gt[i,a,3])
   for a in range(4):
    for b in range(4):row[f'pred_T_{a}{b}']=float(pred[i,a,b])
   per.append(row)
 for kind in ['A','B','C']:
  for split,file in [('train','train_metrics.json'),('val','validation_metrics.json'),('test','test_metrics.json')]:
   mm=json.loads((OUT/kind/file).read_text());row={'kind':kind,'scene':'office_0','RGB_seed':401,'teacher_seed':None if kind=='A' else 101,'split':split,'count':210 if split=='train' else 45,'translation_rmse_m':mm['translation_rmse_m'],'translation_mae_m':mm['translation_mae_m'],'rotation_geodesic_rmse_deg':mm['rotation_geodesic_rmse_deg'],'rotation_geodesic_mae_deg':mm['rotation_geodesic_mae_deg'],'translation_max_m':mm['translation_max_m'],'rotation_max_deg':mm['rotation_max_deg'],'valid_SE3':mm['valid_SE3']}
   for a in 'xyz':
    for metric,val in mm['world_axis'][a].items():row[f'{a}_{metric}']=val
   metricrows.append(row)
 for name,rows in [('pose_metrics.csv',metricrows),('per_view_predictions.csv',per)]:
  with (OUT/name).open('w') as f:
   w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 write_json(OUT/'test_pose_summary.json',{'single_final_test_pass':True,'selection_lock_sha256':sha(OUT/'selection_lock.json'),'methods':summaries,'GT_access_order':'all A/B/C RGB predictions persisted first, only then test GT tensors loaded for final metrics','test_GT_teacher_latent_constructed':False,'test_alignment_calibration_or_refinement':False,'estimated_unknown_camera_evaluation':True,'no_3DGS_update':True});print('FINAL_RGB_ONLY_TEST_COMPLETE',flush=True)
if __name__=='__main__':main()
