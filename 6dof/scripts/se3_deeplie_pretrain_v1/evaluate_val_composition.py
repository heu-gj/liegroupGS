import torch
from src.se3_deeplie_pretrain_v1.common import *
from src.se3_deeplie_pretrain_v1.inference import load_representation
from src.se3_deeplie_pretrain_v1.composition import multiscale_composition

def main():
 torch.set_num_threads(4);data=torch.load(OUT/'frozen_data.pt',weights_only=False);result={}
 for seed in config()['seeds']:
  result[str(seed)]={}
  for kind in ['A','B','C']:
   d=OUT/f'seed{seed}'/kind;m,p=load_representation(d/'best.pt','cpu');cal=torch.load(d/'train_only_calibrators.pt',weights_only=False);metrics={scene:multiscale_composition(m,x,cal,data['bounds'],'cpu') for scene,x in data['val'].items()};write_json(d/'validation_multiscale_composition.json',metrics);result[str(seed)][kind]=metrics
 write_json(OUT/'validation_multiscale_composition.json',result);print('VAL_COMPOSITION_COMPLETE')
if __name__=='__main__':main()
