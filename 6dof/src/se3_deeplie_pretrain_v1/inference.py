"""Numeric T_c2w encoder loader for later stages; no RGB/3DGS dependency."""
from pathlib import Path
import torch
from .model import PoseRepresentation
from .common import sha

def load_representation(checkpoint,device='cpu',expected_sha256=None):
 checkpoint=Path(checkpoint)
 if expected_sha256 is not None and sha(checkpoint)!=expected_sha256:raise ValueError('Checkpoint SHA-256 mismatch')
 p=torch.load(checkpoint,map_location='cpu',weights_only=False);cfg=p['config'];m=PoseRepresentation(p['kind'],**p['normalization'],width=cfg['model']['width'],latent_dim=cfg['model']['latent_dim']);m.load_state_dict(p['model'],strict=True);m.to(device).eval();return m,p

@torch.no_grad()
def encode_T_c2w(model,poses):
 p=next(model.parameters());T=torch.as_tensor(poses,dtype=p.dtype,device=p.device)
 if T.shape[-2:]!=(4,4):raise ValueError('Expected (...,4,4) T_c2w matrices, OpenCV axes, meters')
 if not torch.isfinite(T).all():raise ValueError('Nonfinite pose')
 return model(T)
