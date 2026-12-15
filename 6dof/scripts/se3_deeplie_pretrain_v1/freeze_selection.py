import json
from datetime import datetime
from zoneinfo import ZoneInfo
from src.se3_deeplie_pretrain_v1.common import *

def main():
 cfg=config();entries=[];checks=[]
 for seed in cfg['seeds']:
  for kind in ['A','B','C']:
   d=OUT/f'seed{seed}'/kind;s=json.loads((d/'summary.json').read_text());curve=json.loads((d/'validation_curve.json').read_text());arg=min(curve,key=lambda v:(v['selection_loss'],v['step']));assert arg['step']==s['selected_step'] and arg['selection_loss']==s['best_validation_selection_loss'];assert s['steps']==5000 and s['checkpoint_reload_max_abs']==0.;entries.append({'seed':seed,'kind':kind,'best_path':str((d/'best.pt').relative_to(ROOT)),'best_sha256':sha(d/'best.pt'),'best_step':s['selected_step'],'validation_selection_loss':s['best_validation_selection_loss'],'final_path':str((d/'final.pt').relative_to(ROOT)),'final_sha256':sha(d/'final.pt'),'calibrators_path':str((d/'train_only_calibrators.pt').relative_to(ROOT)),'calibrators_sha256':sha(d/'train_only_calibrators.pt')})
  ss=json.loads((OUT/f'seed{seed}/training_summary.json').read_text());assert ss['B']['initial_digest']==ss['C']['initial_digest'];assert len({s['schedule_sha256'] for s in ss.values()})==1
 sources={str(p.relative_to(ROOT)):sha(p) for folder in [ROOT/'src/se3_deeplie_pretrain_v1',ROOT/'scripts/se3_deeplie_pretrain_v1',ROOT/'configs/se3_deeplie_pretrain_v1'] for p in folder.rglob('*') if p.is_file() and p.suffix in ['.py','.json','.sh']};recommended=min((v for v in entries if v['kind']=='C'),key=lambda v:v['validation_selection_loss']);manifest={'selected_before_final_test':True,'selection_time_Asia_Singapore':datetime.now(ZoneInfo('Asia/Singapore')).isoformat(),'selection_rule':cfg['selection'],'entries':entries,'recommended_C_by_validation_only':recommended,'model_loader':'src.se3_deeplie_pretrain_v1.inference.load_representation','camera_convention':'T_c2w OpenCV column vector; right-local T@Exp; meters/radians; train-only center/isotropic scale saved in each checkpoint','evaluation_source_hashes':sources};write_json(OUT/'checkpoint_manifest.json',manifest);write_json(OUT/'selection_lock.json',{'checkpoint_manifest_sha256':sha(OUT/'checkpoint_manifest.json'),'protocol_freeze_sha256':sha(OUT/'protocol_freeze.json'),'data_sha256':sha(OUT/'frozen_data.pt'),'config_sha256':sha(ROOT/'configs/se3_deeplie_pretrain_v1/protocol.json'),'evaluation_source_hashes':sources,'test_model_metrics_accessed':False,'all9_model_selections_frozen':True});print('ALL_SELECTIONS_FROZEN',flush=True)
if __name__=='__main__':main()
