"""TRAIN-only orthogonal gauge calibration, equal for B/C, to avoid basis artifacts.
No encoder weights, checkpoint choice, or training hyperparameters are changed.
"""
import json,copy,types
import torch
from src.se3_deeplie_v1.representation import PoseRepresentation,physical_embedding
from src.se3_deeplie_v1.evaluation import evaluate
from src.se3_deeplie_v1.utils import *

def main():
 torch.set_num_threads(4);data=torch.load(OUT/'motion_data.pt',weights_only=False);cfg=protocol()['representation'];results={}
 for seed in cfg['smoke_seeds']:
  results[str(seed)]={}
  for kind in ['B','C']:
   p=OUT/'smoke'/f'seed{seed}'/kind/'final.pt';payload=torch.load(p,map_location='cpu',weights_only=False);m=PoseRepresentation(kind,**payload['normalization']).double();m.load_state_dict(payload['model']);T=data['train']['poses'];
   with torch.no_grad():
    X=physical_embedding(m.normalizer,T);Z=m(T);u,s,vh=torch.linalg.svd(X.T@Z);Q=u@vh;S=Q.T
   def calibrated_action(self,g,z):
    v=(z@S).reshape(z.shape[:-1]+(4,4));h=self.normalizer.left(g);out=(h.unsqueeze(-3)@v.unsqueeze(-1)).squeeze(-1).flatten(-2);return out@S.T
   # evaluation() casts poses to float32, so use calibrated model float32 and S float32.
   m=m.float();S=S.float();m.action=types.MethodType(calibrated_action,m);v=evaluate(m,data['val'],'cpu')
   results[str(seed)][kind]={'train_only_orthogonal_gauge':S.tolist(),'fit_singular_values':s.tolist(),'fit_residual_RMSE':float((X@Q-Z).square().mean().sqrt()),'validation_motion_by_distance':v['motion_by_distance'],'validation_composition':v['composition'],'training_encoder_unchanged':True}
 report={'purpose':'Raw B latent coordinate axes are not trained to match a canonical group action; calibrate a global orthogonal basis on TRAIN only for BOTH B/C and report validation again. This isolates a pure basis artifact without fitting an unrestricted action or touching encoder weights.','test_used':False,'checkpoint_selection_or_hyperparameter_change':False,'results':results};write_json(OUT/'latent_gauge_calibration_audit.json',report);print('GAUGE_AUDIT_COMPLETE')
if __name__=='__main__':main()
