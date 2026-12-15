from common import *

def main():
 torch.set_num_threads(2);ck=torch.load(OUT/'smoke/C0/trial0/resume_step100.pt',weights_only=True,map_location='cpu');m=make_model(ck['normalization']);m.load_state_dict(ck['model']);m=m.double().eval().requires_grad_(False);S=m.gauge().detach();scale=torch.tensor(SCALES,dtype=torch.float64);probe=torch.load(OUT/'data/evaluation_probes.pt',weights_only=True,map_location='cpu')['sets'];rows=[];axis=[]
 for name,p in probe.items():
  a,b,O=p['Ti'],p['Tj'],p['O'];za,zb=E(m,a,S),E(m,b,S);r=zb-action(m,a@O@inverse(a),za,S);disp=(zb-za).norm(dim=-1);u=torch.zeros(len(a),2,6,dtype=torch.float64,requires_grad=True)
  def residual(v):
   aa=a@se3_exp(v[:,0]*scale);bb=b@se3_exp(v[:,1]*scale);return E(m,bb,S)-action(m,aa@O@inverse(aa),E(m,aa,S),S)
  rr=residual(u);L=2*(torch.sqrt(1+rr.square().sum(-1)/.03799091231780773)-1);g=torch.autograd.grad(L.sum(),u)[0];assert torch.isfinite(g).all()
  cur=a;z=za;M=torch.eye(16,dtype=torch.float64).expand(len(a),16,16).clone()
  for step in range(p['factors'].shape[1]):
   nxt=cur@p['factors'][:,step];G=nxt@inverse(cur);M=m.motion_matrix(G)@M;z=action(m,G,z,S);cur=nxt
  gm=m.motion_matrix(cur@inverse(a));ce=(M-gm).abs().amax((-1,-2))
  for i in range(len(a)):
   rows.append({'checkpoint_role':'SMOKE_ONLY_NOT_FORMAL','seed':401,'group':'C0','step':100,'split':p['source_split'],'scene':p['scene'],'motion':p['group'],'sample':i,'domain':'OOD' if p['OOD'][i] else 'ID','rotation_OOD':bool(p['rotation_OOD'][i]),'position_OOD':bool(p['position_OOD'][i]),'feature_RMS':float(r[i].square().mean().sqrt()),'relative_over_latent_motion':float(r[i].norm()/disp[i].clamp_min(1e-12)),'matrix_composition_max':float(ce[i]),'endpoint_j_translation_gradient_norm':float(g[i,1,:3].norm()),'endpoint_j_rotation_gradient_norm':float(g[i,1,3:].norm()),'note':'readonly frozen saved100; no weights chosen/no new training'})
   for ep in range(2):
    for j in range(6):axis.append({'seed':401,'group':'C0','step':100,'probe':name,'sample':i,'domain':'OOD' if p['OOD'][i] else 'ID','endpoint':ep,'axis':j,'gradient':float(g[i,ep,j]),'checkpoint_role':'smoke_only'})
 csvwrite(OUT/'smoke/C0/trial0/readonly_probe_ID_OOD_metrics.csv',rows);csvwrite(OUT/'smoke/C0/trial0/readonly_probe_per_axis_gradients.csv',axis);write(OUT/'audit/smoke_readonly_eval.json',{'checkpoint_step':100,'checkpoint_role':'smokeonly','evaluations':len(rows),'per_axis_gradient_rows':len(axis),'all_finite':True,'no_model_selection_ortraining_after_failure':True,'ID_OOD_separate_in_everyrow':True});print('SMOKE_READONLY_EVAL_COMPLETE',len(rows),flush=True)
if __name__=='__main__':main()
