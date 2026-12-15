from pathlib import Path
import json,os
import torch
ROOT=Path(__file__).resolve().parents[3]
CODE=Path(__file__).resolve().parent
STUDY_ROOT=ROOT/'6dof/outputs/MS_SE3_DeepLie/step1B_scale_gate_study'
RUN_NAME=os.environ.get('MS_STUDY_RUN','')
OUT=(STUDY_ROOT/RUN_NAME).resolve()
if OUT!=STUDY_ROOT and STUDY_ROOT not in OUT.parents:raise ValueError('run directory must remain in study output')
OUT.mkdir(parents=True,exist_ok=True)
def write(name,data):
    path=OUT/name;path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f:
        json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def cpu_setup(seed=44931):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise RuntimeError("require CUDA_VISIBLE_DEVICES=''")
    torch.set_default_dtype(torch.float64);torch.set_num_threads(2);torch.manual_seed(seed)
def values(x):return x.detach().cpu().tolist()
