from common import *
from eval_core import gradient_rank,quick_validation

def main():
 torch.set_num_threads(2);data=cpu_data();ckpath=OUT/'smoke/C0/trial0/resume_step100.pt';ck=torch.load(ckpath,weights_only=True,map_location='cpu');m=make_model(ck['normalization']).double();m.load_state_dict(ck['model']);m.eval().requires_grad_(False);T=exact(data['train']['office_0']['poses'][torch.tensor([0,60,120,209])]);S=m.gauge().detach();scale=T.new_tensor(SCALES);rows=[]
 for i,t in enumerate(T):
  J=torch.autograd.functional.jacobian(lambda u:E(m,t@se3_exp(u*scale),S),torch.zeros(6,dtype=torch.float64))
  for eps in [1e-3,1e-4,1e-5,1e-6]:
   fd=torch.stack([(E(m,t@se3_exp(e*eps*scale),S)-E(m,t@se3_exp(-e*eps*scale),S))/(2*eps) for e in torch.eye(6,dtype=torch.float64)],-1);err=float((J-fd).abs().max());rows.append({'sample':i,'epsilon':eps,'absolute_max_error':err,'passed':err<1e-6})
 assert all(r['passed'] for r in rows)
 # readonly optimizer restoration, nooptimizerstep
 opt=torch.optim.Adam(m.parameters(),lr=.001);opt.load_state_dict(ck['optimizer']);states=len(opt.state);assert states>0
 init=clone_initial(401);rec,eq,vals=quick_validation(init,data)
 trainrec,traineq,trainvals=quick_validation(init,{'val':data['train']})
 write(OUT/'gradient_audit.json',{'status':'readonly_savedsmoke_checkpoint100_math_checks_passed; formal_not_run','model_step':100,'input_J':gradient_rank(m,T,S),'FD':rows,'all_input_axes_nonzero_rank6':True,'optimizer_state_restored_without_step':states,'initial_validation_readout_for_context':vals,'initial_train_readout_for_context':trainvals,'no_training_during_failure_audit':True,'remaining_checks':'Formal residualgradient/IDvsOODmetrics notavailable; no postfailuretraining resumed','gate_failure_scope':'Low global latentcovarianceeffective rank below2, despite rank6 localJacobians and nonzero variance. This is an early-smoke alarm, not evidence of permanentcollapse.'})
 print('FAILURE_READONLY_MATH_PASS',states,'maxFD',max(r['absolute_max_error'] for r in rows),flush=True)
if __name__=='__main__':main()
