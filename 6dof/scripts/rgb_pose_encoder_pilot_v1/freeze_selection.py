import json,time
import torch
from src.rgb_pose_encoder_pilot_v1.common import *
from src.rgb_pose_encoder_pilot_v1.data import load_poses
from src.rgb_pose_encoder_pilot_v1.model import load_teacher
from src.rgb_pose_encoder_pilot_v1.evaluation import metrics

def main():
 torch.set_num_threads(4);s=json.loads((OUT/'training_summary.json').read_text());entries=[];teacher_floor={}
 for kind in ['A','B','C']:
  d=OUT/kind;curve=json.loads((d/'validation_curve.json').read_text());best=min(curve,key=lambda r:(r['common_physical_selection_loss'],r['step']));sm=s['methods'][kind];assert best['step']==sm['best_step'];assert best['common_physical_selection_loss']==sm['validation_selection_loss'];assert sm['all_train_val_predictions_valid_SE3'];assert sm['teacher_digest_before']==sm['teacher_digest_after'];entries.append({'kind':kind,'best_path':sm['best_path'],'best_sha256':sha(ROOT/sm['best_path']),'best_step':sm['best_step'],'selection_loss':sm['validation_selection_loss'],'final_path':sm['final_path'],'final_sha256':sha(ROOT/sm['final_path']),'RGB_seed':401,'teacher_seed':sm['teacher_seed'],'teacher_source':None if kind=='A' else json.loads((d/'config.json').read_text())['teacher_source']})
  if kind!='A':
   teacher,_=load_teacher(kind);T=load_poses('val','cpu')
   with torch.no_grad():p=teacher.reconstruct_pose(teacher(T));teacher_floor[kind]=metrics(p,T)
 write_json(OUT/'decoder_floor_validation.json',{'scope':'GT-val-pose->frozen teacher->decoder numeric recoverability diagnosis only; not an RGB prediction, not checkpoint selection, never test latent target','methods':teacher_floor,'note':'Not a rigorous lower bound: a predicted latent may deviate from teacher target and improve physical decoding. Compare numerical decoder residual scale, not causal attribution.'})
 write_json(OUT/'validation_selection.json',{'selection_rule':config()['selection'],'all_models_selected_before_test':True,'entries':entries,'same_validation_IDs':True,'validation_hyperparameter_search_trials':{'A':0,'B':0,'C':0}});manifest={'scene':'office_0','RGB_seed':401,'paired_teacher_seed':101,'entries':entries,'inference_interface':'src.rgb_pose_encoder_pilot_v1.evaluation.load_checkpoint; RGBPose.forward accepts normalized RGB tensor only; returns T_c2w and predicted latent/head','no_test_GT_inputs':True};write_json(OUT/'checkpoint_manifest.json',manifest);source={str(p.relative_to(ROOT)):sha(p) for folder in [ROOT/'src/rgb_pose_encoder_pilot_v1',ROOT/'scripts/rgb_pose_encoder_pilot_v1',ROOT/'configs/rgb_pose_encoder_pilot_v1'] for p in folder.rglob('*') if p.is_file() and p.suffix in ['.py','.sh','.json']};write_json(OUT/'selection_lock.json',{'checkpoint_manifest_sha256':sha(OUT/'checkpoint_manifest.json'),'validation_selection_sha256':sha(OUT/'validation_selection.json'),'protocol_sha256':sha(ROOT/'configs/rgb_pose_encoder_pilot_v1/protocol.json'),'normalization_sha256':sha(OUT/'train_only_statistics.pt'),'source_sha256':source,'all3_checkpoint_selections_frozen':True,'test_RGB_and_GT_tensors_loaded':False,'time_unix':time.time()});print('ALL_MODEL_SELECTIONS_LOCKED')
if __name__=='__main__':main()
