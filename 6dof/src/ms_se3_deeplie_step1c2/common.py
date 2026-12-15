import os,json,csv,hashlib,math,subprocess,resource
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[3];CODE=Path(__file__).resolve().parent
OUT=ROOT/'6dof/outputs/MS_SE3_DeepLie/step1C.2';HIST=ROOT/'6dof/outputs/MS_SE3_DeepLie/step1C';C1=ROOT/'6dof/outputs/MS_SE3_DeepLie/step1C.1'
CFG=json.loads((ROOT/'6dof/src/ms_se3_deeplie_step1c/config_v1.json').read_text())
from ms_se3_deeplie_step1c.model import Predictor
from ms_se3_deeplie_step1c.losses import Aggregation,gates
from ms_se3_deeplie_step1c.metrics import residual,errors,aggregate
from ms_se3_deeplie_v1.se3_ops import se3_exp,se3_log,inverse
D=torch.tensor([math.radians(15)]*3+[.2]*3,dtype=torch.float64)
def setup(gpu=False):
    torch.set_default_dtype(torch.float64);torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    if gpu:
        assert os.environ.get('CUDA_VISIBLE_DEVICES')=='1'
        assert os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        assert torch.cuda.device_count()==1
    return torch.device('cuda:0' if gpu else 'cpu')
def read(p):return json.loads(Path(p).read_text())
def load(p):return torch.load(p,map_location='cpu',weights_only=False)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def thash(t):return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def val(x):return x.detach().cpu().tolist()
def write(name,x):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f:json.dump(x,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
def save(name,x):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('xb') as f:torch.save(x,f)
def csvwrite(name,rows):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);fields=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in r.items()})
def group_indices(data):
    m=data['metadata'];parts={'all':torch.arange(len(m))}
    for g in sorted({r['group'] for r in m}):parts[g]=torch.tensor([i for i,r in enumerate(m) if r['group']==g])
    for group,yes in [('ID',True),('OOD',False)]:
        ix=[i for i,r in enumerate(m) if (r['group'] in ['small','medium','large'])==yes]
        if ix:parts[group]=torch.tensor(ix)
    for sub in ['tiny','extrapolation']:
        ix=[i for i,r in enumerate(m) if r['subgroup']==sub]
        if ix:parts['ood_amplitude_'+sub]=torch.tensor(ix)
    return parts
def init_model(seed,group,device='cpu'):
    oldname='control' if group=='C' else 'D';p=HIST/f'formal/seed_{seed}/{oldname}/initial_state.pt'
    m=Predictor(CFG,seed);m.load_state_dict(load(p));return m.to(device)
def tensor_data(split,device='cpu'):
    p=HIST/f'datasets/{split}.pt';data=load(p)
    return {k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in data.items()}
@torch.no_grad()
def predict(m,data,batch=256):return torch.cat([m(data['features'][i:i+batch],data['observations'][i:i+batch,0]) for i in range(0,len(data['target']),batch)])
@torch.no_grad()
def evaluate(m,data,loss):
    p=predict(m,data);e=errors(data['target'],p);metric=aggregate(e,data['metadata']);xi=residual(data['target'],p)
    ls=loss(xi).detach().cpu();parts=group_indices(data)
    return dict(geometry=metric,unweighted_loss_mean=float(ls.mean()),unweighted_loss_by_group={g:float(ls[ix].mean()) for g,ix in parts.items()}),p,e

def gpu_check():
    gpu=subprocess.check_output(['nvidia-smi','--id=1','--query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu','--format=csv,noheader'],text=True).strip()
    processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory','--format=csv,noheader'],text=True).strip()
    uuid=gpu.split(',')[1].strip();foreign=[s for s in processes.splitlines() if uuid in s and str(os.getpid()) not in s]
    if foreign:raise RuntimeError('Physical CUDA1 has compute users; stop instead of changing GPU: '+str(foreign))
    return dict(physical_device=1,query=gpu,all_compute_processes=processes,foreign_compute_on_device1=foreign)
def peak_mb():return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
