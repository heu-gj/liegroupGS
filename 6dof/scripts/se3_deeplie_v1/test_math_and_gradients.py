"""Structural acceptance tests and input/loss finite differences before smoke training."""
import json,math,time
import torch,numpy as np
from src.cameras.se3 import *
from src.se3_deeplie_v1.representation import *
from src.se3_deeplie_v1.losses import representation_loss
from src.se3_deeplie_v1.utils import *


def rms(x):return x.square().mean().sqrt()
def main():
 torch.set_num_threads(4);torch.manual_seed(731);start=time.monotonic();store=torch.load(OUT/'motion_data.pt',weights_only=False);norm=store['normalization'];cfg=protocol()['representation'];checks={};report={};dtype=torch.float64
 import test_se3
 test_se3.read_config=lambda:{'output_dir':str(OUT.relative_to(ROOT))};test_se3.run()
 checks['existing_se3_math_tests']=json.loads((OUT/'validation/se3.json').read_text())['passed']
 models={kind:PoseRepresentation(kind,norm['center'],norm['scale']).double() for kind in ['A','B','C']}
 for m in models.values():
  if m.gauge_upper is not None:
   with torch.no_grad():m.gauge_upper.normal_(0,.03)
 T=se3_exp(torch.randn(10,6,dtype=dtype)*.7);Ti=T[:5];Tj=T[5:];g=relative_left(Ti,Tj);h=relative_right(Ti,Tj)
 checks['left_relative_recovers_Tj']=float((g@Ti-Tj).abs().max())<1e-10;checks['right_relative_recovers_Tj']=float((Ti@h-Tj).abs().max())<1e-10
 model=models['C'];a=se3_exp(torch.randn(5,6,dtype=dtype)*.4);b=se3_exp(torch.randn(5,6,dtype=dtype)*.4);S=model.gauge();I16=torch.eye(16,dtype=dtype)
 checks['orthogonal_gauge']=float((S.T@S-I16).abs().max())<1e-10
 err=float((model.motion_matrix(b@a)-model.motion_matrix(b)@model.motion_matrix(a)).abs().max());checks['left_motion_composition_order']=err<1e-9;report['left_motion_composition_max_abs']=err
 checks['motion_identity']=float((model.motion_matrix(torch.eye(4,dtype=dtype))-I16).abs().max())<1e-10
 checks['motion_inverse']=float((model.motion_matrix(inverse(a))@model.motion_matrix(a)-I16).abs().max())<1e-9
 zr=model.exact_physical_reference(Ti);target=model.exact_physical_reference(Tj);checks['exact_homogeneous_embedding_equivariance']=float((model.action(g,zr)-target).abs().max())<1e-9
 checks['matrix_action_matches_fast_action']=float(((model.motion_matrix(g)@zr[...,None]).squeeze(-1)-model.action(g,zr)).abs().max())<1e-10
 checks['right_update_matches_left_via_conjugacy']=float(((model.right_motion_matrix(h)@zr[...,None]).squeeze(-1)-model.action(g,zr)).abs().max())<1e-9
 # Right action is an ANTI-homomorphism on column-vec(T): right h1 then h2.
 checks['right_action_reverse_matrix_order']=float((model.right_motion_matrix(a@b)-model.right_motion_matrix(b)@model.right_motion_matrix(a)).abs().max())<1e-9
 naive=model.normalizer.pose(a@Ti);correct=model.normalizer.left(a)@model.normalizer.pose(Ti);checks['nonzero_origin_normalization_correct']=float((naive-correct).abs().max())<1e-9
 # Demonstrate noncommutativity and the SE3 semidirect product, rather than only naming them.
 x=torch.zeros(6,dtype=dtype);y=x.clone();x[3]=.8;y[4]=.7;rx=se3_exp(x);ry=se3_exp(y);checks['SO3_noncommutativity_exercised']=float((rx@ry-ry@rx).norm())>.1
 trans=torch.zeros(6,dtype=dtype);trans[1]=.4;rt=se3_exp(trans);checks['SE3_translation_rotation_coupling_exercised']=float((rx@rt-rt@rx).norm())>.1
 report['wrong_order_motion_error_norm']=float((model.motion_matrix(b@a)-model.motion_matrix(a)@model.motion_matrix(b)).norm())
 checks['wrong_left_composition_order_rejected']=report['wrong_order_motion_error_norm']>.1
 G=torch.autograd.functional.jacobian(lambda x:model.motion_matrix(se3_exp(x)),torch.zeros(6,dtype=dtype)).permute(2,0,1);basis=torch.eye(6,dtype=dtype);bracket_errors=[]
 for i in range(6):
  for j in range(i+1,6):
   vi,vj=basis[i],basis[j];rho=torch.linalg.cross(vi[3:],vj[:3])-torch.linalg.cross(vj[3:],vi[:3]);phi=torch.linalg.cross(vi[3:],vj[3:]);coeff=torch.cat((rho,phi));expected=torch.einsum('i,ijk->jk',coeff,G);bracket_errors.append(float((G[i]@G[j]-G[j]@G[i]-expected).abs().max()))
 checks['all_15_se3_generator_commutators']=max(bracket_errors)<1e-8;report['generator_commutator_max_abs']=max(bracket_errors)
 report['untrained_input_gradients']={}
 for kind,m in models.items():
  rows=[]
  for i in range(8):
   base=T[i];zero=torch.zeros(6,dtype=dtype,requires_grad=True)
   J=torch.autograd.functional.jacobian(lambda v:m(update_pose(base,v)),zero)
   eps=1e-6;fd=torch.stack([(m(update_pose(base,torch.eye(6,dtype=dtype)[j]*eps))-m(update_pose(base,-torch.eye(6,dtype=dtype)[j]*eps)))/(2*eps) for j in range(6)],-1);sv=torch.linalg.svdvals(J);scale=zero.new_tensor([.05]*3+[math.radians(5)]*3);scaled=J*scale;ssv=torch.linalg.svdvals(scaled)
   rows.append({'sample':i,'max_abs_FD_error':float((J-fd).abs().max()),'column_l2_norms':J.norm(dim=0).tolist(),'singular_values':sv.tolist(),'scaled_singular_values':ssv.tolist(),'rank_at1e7':int((sv>1e-7).sum())})
  report['untrained_input_gradients'][kind]=rows;checks[f'{kind}_random_camera_six_axis_gradients']=all(r['rank_at1e7']==6 and r['max_abs_FD_error']<1e-6 for r in rows)
  for angle in [0.,1e-8,math.pi-1e-5,math.pi+1e-5]:
   xi=torch.tensor([.1,-.15,.2,angle,0.,0.],dtype=dtype,requires_grad=True);checks[f'{kind}_encode_gradcheck_angle_{angle:.8g}']=torch.autograd.gradcheck(lambda v:m(se3_exp(v)),(xi,),atol=1e-5,rtol=1e-3)
  eps=1e-6;q=torch.tensor([0,0,0,math.pi-eps,0,0.],dtype=dtype);q2=q.clone();q2[3]=-math.pi+eps;checks[f'{kind}_continuous_across_pi']=float((m(se3_exp(q))-m(se3_exp(q2))).norm())<1e-4
 # Backpropagate through both E(T) and M(Tj inv(Ti)); do not detach the relative motion.
 model=models['C'];params=torch.randn(12,dtype=dtype)*.15;params.requires_grad_()
 def consistency(v):
  a=update_pose(Ti[0],v[:6]);b=update_pose(Tj[0],v[6:]);return (model.action(relative_left(a,b),model(a))-model(b)).square().mean()
 checks['C_equivariance_loss_gradcheck']=torch.autograd.gradcheck(consistency,(params,),atol=1e-5,rtol=1e-3);loss=consistency(params);loss.backward();checks['C_loss_has_finite_input_and_network_gradients']=bool(torch.isfinite(params.grad).all() and params.grad.norm()>1e-10 and all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()));report['C_loss_input_gradient_12d']=params.grad.tolist()
 # Motion matrix derivatives by analytic image-space-free finite differences.
 z=torch.randn(16,dtype=dtype);xi=torch.randn(6,dtype=dtype)*.2;xi.requires_grad_();checks['C_motion_matrix_gradcheck']=torch.autograd.gradcheck(lambda v:model.motion_matrix(se3_exp(v))@z,(xi,),atol=1e-5,rtol=1e-3)
 report.update({'passed':all(checks.values()),'checks':checks,'seconds':time.monotonic()-start,'scope':'CPU float64 structural and finite-difference tests plus original CPU/CUDA SE3 tests; trained GPU Jacobians are audited after smoke','test_poses_used':False,'composition_error_interpretation':'Matrix group law is exact by construction in the analytic action; zero error is a mathematical sanity check, not learned superiority.'});write_json(OUT/'gradient_audit.json',report);print(json.dumps({'passed':report['passed'],'checks':checks},indent=2));assert report['passed']
if __name__=='__main__':main()
