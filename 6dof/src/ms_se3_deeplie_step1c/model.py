"""One predictor architecture; aggregation is external and never an input."""
import torch
from torch import nn
from ms_se3_deeplie_v1.se3_ops import se3_exp
from .common import scales,thash

class Predictor(nn.Module):
    def __init__(self,cfg,seed):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed);nc=cfg['network'];w=nc['width']
            self.net=nn.Sequential(nn.Linear(nc['inputs'],w),nn.SiLU(),nn.Linear(w,w),nn.SiLU(),nn.Linear(w,6))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
        self.register_buffer('D',scales(cfg))
    def correction(self,x):return self.net(x)*self.D
    def forward(self,x,anchor):return anchor@se3_exp(self.correction(x))
    def signature(self):return {k:thash(v) for k,v in self.state_dict().items()}
    def count(self):return sum(x.numel() for x in self.parameters())
    def linear_MACs(self):return sum(m.in_features*m.out_features for m in self.net if isinstance(m,nn.Linear))
