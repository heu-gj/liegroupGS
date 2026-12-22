"""LPIPS-v0.1 VGG from locally available pretrained weights; never downloads."""
from pathlib import Path
import torch

def make_lpips(device, pretrained=None):
    import lpips
    from common import sha
    pretrained=Path(pretrained) if pretrained is not None else Path('/home/zhangqun/.cache/torch/hub/checkpoints/vgg16-397923af.pth')
    assert pretrained.is_file(),f'Missing local ImageNet VGG16 weights: {pretrained}'
    metric=lpips.LPIPS(net='vgg',pnet_rand=True,verbose=False).eval()
    weights=torch.load(pretrained,map_location='cpu',weights_only=False)
    for name,value in metric.net.state_dict().items():
        # LPIPS slices preserve original feature-module numeric indices.
        feature_key='features.'+name.split('.',1)[1]
        assert feature_key in weights,feature_key
        value.copy_(weights[feature_key])
    metric.pnet_rand=False
    metric.requires_grad_(False);metric.to(device)
    linear=Path(lpips.__file__).parent/'weights/v0.1/vgg.pth'
    return metric,{'metric':'LPIPS v0.1 VGG; pretrained ImageNet trunk + calibrated LPIPS linear weights',
                   'local_vgg_weights':str(pretrained),'vgg_sha256':sha(pretrained),'lpips_weights':str(linear),'lpips_sha256':sha(linear),'downloads':False}
