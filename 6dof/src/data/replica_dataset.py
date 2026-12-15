"""Read-only complete 6DOF data. Paths are relative to the dataset manifest."""
import json
from pathlib import Path
import numpy as np
from PIL import Image

class ReplicaDataset:
    def __init__(self,root,split=None):
        self.root=Path(root);self.metadata=json.loads((self.root/'transforms.json').read_text());self.K=np.array(self.metadata['K'],dtype=np.float32)
        self.frames=[f for f in self.metadata['frames'] if split is None or f['split']==split]
        self.width=self.metadata['width'];self.height=self.metadata['height']
    def __len__(self):return len(self.frames)
    def image(self,index):return np.array(Image.open(self.root/self.frames[index]['rgb']).convert('RGB'),dtype=np.float32)/255.
    def depth(self,index):return np.load(self.root/self.frames[index]['depth'])
    def camera(self,index):return np.array(self.frames[index]['T_c2w'],dtype=np.float32)
    def tensors(self,device):
        import torch
        return torch.from_numpy(np.stack([self.image(i) for i in range(len(self))])).to(device),torch.from_numpy(np.stack([self.camera(i) for i in range(len(self))])).to(device)
