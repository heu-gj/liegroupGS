"""Extend source inventory with exact read payload evidence; never reclassify audit as optimization."""
from common import *
import shutil

def main():
    setup();p=OUT/'artifact_inventory.json';shutil.copy2(p,OUT/'development/artifact_inventory_initial_sources.json');data=read(p)
    data['historical_training_or_optimization_scripts_executed']=False
    data['historical_math_ops_executed']=True
    data.pop('no_historical_code_executed',None)
    data['payload_policy']='Saved synthetic val/test tensors deserialized after decision lock, only target matrices/labels used; frozen RGB-D match arrays; old initialization bundle deserialized read-only for noisy cameras (Gaussian fields discarded, no use). No teacher checkpoints/encoder/predictor executed.'
    data['math_sources_imported']=[str(ROOT/'6dof/src/ms_se3_deeplie_v1/se3_ops.py'),str(OLD_CODE/'candidates.py'),str(ROOT/'6dof/src/ms_se3_deeplie_step1c/losses.py')]
    payload=[HIST/f'step1C/datasets/{s}.pt' for s in ['val','test']]+[ROOT/'6dof/outputs/se3_deeplie_gs_local_v1/audit/shared_initialization.pt']
    data['read_payloads']=[dict(path=str(p),sha256=sha(p),size=p.stat().st_size,used_only_for='post-lock motion description' if 'datasets' in str(p) else 'fixed noisy camera state; co-stored Gaussians discarded') for p in payload]
    matches=read(OUT/'RGBD_match_inputs.json');data['RGBD_match_read_manifest']=dict(path=str(OUT/'RGBD_match_inputs.json'),sha256=sha(OUT/'RGBD_match_inputs.json'),count=len(matches['files']))
    data['request']=dict(path='/home/zhangqun/.codex/attachments/cc1e5812-859b-4d1d-bb62-1d193ef15826/已粘贴的文本.txt',sha256=sha('/home/zhangqun/.codex/attachments/cc1e5812-859b-4d1d-bb62-1d193ef15826/已粘贴的文本.txt'))
    data['source_and_read_payload_protection']='All source paths included in protected_before.json; only the current two new stage paths excluded.'
    with p.open('w') as f:json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    print('ARTIFACT INVENTORY FINALIZED',len(data['read_files']),'historical text/source artifacts and',len(matches['files']),'RGB-D match files',flush=True)
if __name__=='__main__':main()
