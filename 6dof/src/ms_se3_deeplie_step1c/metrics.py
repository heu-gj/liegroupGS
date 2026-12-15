"""Common geometric evaluator, independent of training aggregation."""
import math,torch
from ms_se3_deeplie_v1.se3_ops import rotation_geodesic,se3_log,inverse
from .data import ID_GROUPS

def residual(target,pred):return se3_log(inverse(target)@pred)

def errors(target,pred):
    r=rotation_geodesic(target[:,:3,:3],pred[:,:3,:3]);t=(target[:,:3,3]-pred[:,:3,3]).norm(dim=-1)
    return dict(rotation_deg=torch.rad2deg(r),translation_m=t,joint=torch.sqrt((r/math.radians(15)).square()+(t/.2).square()))

def distribution(v):
    return dict(mean=float(v.mean()),median=float(v.quantile(.5)),p90=float(v.quantile(.9)),p95=float(v.quantile(.95)))

def aggregate(err,meta):
    result={}
    for group in sorted({m['group'] for m in meta}):
        ix=torch.tensor([i for i,m in enumerate(meta) if m['group']==group])
        result[group]={k:distribution(v[ix]) for k,v in err.items()};result[group]['n']=len(ix)
    for sub in ['tiny','extrapolation']:
        ix=[i for i,m in enumerate(meta) if m['subgroup']==sub]
        if ix:result['ood_amplitude_'+sub]={**{k:distribution(v[ix]) for k,v in err.items()},'n':len(ix)}
    idnames=[g for g in ID_GROUPS if g in result]
    oodnames=[g for g in result if g not in ID_GROUPS and g not in ['ood_amplitude_tiny','ood_amplitude_extrapolation']]
    macro=lambda names:{k:sum(result[g][k]['mean'] for g in names)/len(names) for k in err}
    return dict(groups=result,ID_macro=macro(idnames) if idnames else None,OOD_macro=macro(oodnames) if oodnames else None)

@torch.no_grad()
def predict(model,data,batch=256):
    return torch.cat([model(data['features'][s:s+batch],data['observations'][s:s+batch,0]) for s in range(0,len(data['target']),batch)])

@torch.no_grad()
def evaluate(model,data):
    p=predict(model,data);e=errors(data['target'],p)
    return aggregate(e,data['metadata']),p,e
