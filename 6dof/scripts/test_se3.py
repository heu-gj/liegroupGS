#!/usr/bin/env python3
import json,sys,math,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from src.cameras.se3 import *
from common import ROOT,read_config,write_json

def run():
 torch.manual_seed(0);torch.set_num_threads(4);checks={}
 x=torch.randn(64,6,dtype=torch.float64)*.3;t=se3_exp(x);ident=torch.eye(4,dtype=x.dtype)
 checks['exp_log_roundtrip_max']=float((se3_log(t)-x).abs().max())
 checks['inverse_max']=float((t@inverse(t)-ident).abs().max())
 checks['composition_max']=float((compose(t,t)-t@t).abs().max())
 checks['relative_pose_max']=float((t@relative_pose(t,t.flip(0))-t.flip(0)).abs().max())
 r=t[:,:3,:3];checks['orthogonality_max']=float((r.transpose(-1,-2)@r-torch.eye(3)).abs().max())
 checks['determinant_max']=float((torch.linalg.det(r)-1).abs().max())
 edge=[]
 for angle in [0.,1e-10,1e-7,1e-4,math.pi-1e-7,math.pi]:
  for axis in [torch.tensor([1.,0,0],dtype=x.dtype),torch.tensor([1.,-2,3],dtype=x.dtype)/math.sqrt(14)]:
   phi=axis*angle; rr=so3_exp(phi);ll=so3_log(rr);edge.append(float((so3_exp(ll)-rr).abs().max()))
 checks['zero_small_pi_roundtrip_max']=max(edge)
 w=hat(x[:,3:]);z=torch.zeros((64,1,4),dtype=x.dtype);a=torch.cat((torch.cat((w,x[:,:3,None]),-1),z),-2)
 checks['matrix_exp_reference_max']=float((se3_exp(x)-torch.linalg.matrix_exp(a)).abs().max())
 checks['exp_gradcheck_zero']=torch.autograd.gradcheck(se3_exp,(torch.zeros(6,dtype=x.dtype,requires_grad=True),))
 checks['exp_gradcheck_nonzero']=torch.autograd.gradcheck(se3_exp,(x[0].clone().requires_grad_(),))
 checks['log_exp_gradcheck']=torch.autograd.gradcheck(lambda v:se3_log(se3_exp(v)),(x[0].clone().requires_grad_(),))
 checks['log_exp_gradcheck_zero']=torch.autograd.gradcheck(lambda v:se3_log(se3_exp(v)),(torch.zeros(6,dtype=x.dtype,requires_grad=True),))
 # Near pi is tested away from the principal-branch discontinuity itself.
 xp=x[0].clone();xp[3:]=torch.tensor([math.pi-1e-3,0.,0.]);checks['near_pi_gradcheck']=torch.autograd.gradcheck(lambda v:se3_log(se3_exp(v)),(xp.requires_grad_(),),atol=1e-4)
 inc=x[1];checks['right_local_update_max']=float((update_pose(t[0],inc)-t[0]@se3_exp(inc)).abs().max())
 checks['cpu_gpu_exp_max']=None;checks['cpu_gpu_log_max']=None
 if torch.cuda.is_available():
  tc=se3_exp(x.cuda());checks['cpu_gpu_exp_max']=float((tc.cpu()-t).abs().max());checks['cpu_gpu_log_max']=float((se3_log(tc).cpu()-se3_log(t)).abs().max())
 thresholds={k:(v is True if isinstance(v,bool) else v is not None and v<1e-7) for k,v in checks.items()}
 status=all(thresholds.values());result={'passed':status,'checks':checks,'passed_checks':thresholds,'torch_version':torch.__version__,'cuda':torch.cuda.is_available(),'convention':'xi=[rho,phi], metres/radians; Tnew=Tcurrent@Exp(xi); local camera coordinates; Log principal branch'}
 write_json(ROOT/read_config()['output_dir']/'validation/se3.json',result);print(json.dumps(result,indent=2));assert status
if __name__=='__main__':run()
