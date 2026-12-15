"""Separate RGB loading from GT loading; test prediction never needs pose tensors."""
import json
import numpy as np,torch
from PIL import Image
from .common import *

def frames(split):
 root=ROOT/config()['dataset_dir'];meta=json.loads((root/'transforms.json').read_text());return root,meta,[f for f in meta['frames'] if f['split']==split]
def load_rgb(split,device):
 root,meta,fs=frames(split);images=np.stack([np.asarray(Image.open(root/f['rgb']).convert('RGB'),dtype=np.float32)/255 for f in fs]);rgb=torch.from_numpy(images).permute(0,3,1,2).contiguous();assert rgb.shape[1:]==(3,120,160);return (rgb.to(device)-.5)/.5,[f['frame_id'] for f in fs]
def load_poses(split,device):
 _,_,fs=frames(split);return torch.tensor([f['T_c2w'] for f in fs],dtype=torch.float32,device=device)
