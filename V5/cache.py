"""V5.0. Optional raw VGGT-Omega inference for Replica, no GT read here."""
import argparse
from pathlib import Path
import numpy as np
from run import TRAIN, VAL
from geometry import check


def infer(net, frames, ids):
    import torch
    from vggt_omega.utils.load_fn import load_and_preprocess_images
    from vggt_omega.utils.pose_enc import encoding_to_camera
    paths = [str(frames / f'frame{i:06d}.jpg') for i in ids]
    images = load_and_preprocess_images(paths, mode='max_size')
    if tuple(images.shape) != (32, 3, 288, 512):
        raise ValueError(f'expected native 512 x 288 preprocessing, got {images.shape}')
    with torch.inference_mode():
        with torch.autocast('cuda', dtype=torch.bfloat16):
            pred = net(images.unsqueeze(0).cuda())
        w2c, K = encoding_to_camera(pred['pose_enc'].float(), (288, 512))
        def numpy0(tensor):
            return tensor[0].float().cpu().numpy()
        world = np.tile(np.eye(4), (32, 1, 1))
        world[:, :3] = numpy0(w2c)[:, :3, :4]
        z = dict(frame_ids=ids, c2w=np.linalg.inv(world), K=numpy0(K),
                 rgb=images.permute(0, 2, 3, 1).mul(255).round().byte().numpy(),
                 depth=numpy0(pred['depth']).reshape(32, 288, 512),
                 confidence=numpy0(pred['depth_conf']).reshape(32, 288, 512),
                 tokens=numpy0(pred['camera_and_register_tokens']))
    check(z)
    return z


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--pilot', action='store_true')
    a = p.parse_args()
    import torch
    from vggt_omega.models import VGGTOmega
    net = VGGTOmega()
    net.load_state_dict(torch.load(a.checkpoint, weights_only=True, map_location='cpu'))
    net.eval().cuda()
    for scene in TRAIN + VAL:
        frames = a.root / 'data' / 'Replica' / scene / 'results'
        for start in ([0] if a.pilot else range(0, 1920, 320)):
            dest = a.root / 'outputs' / 'camera_cache' / scene / f'{start}_native.npz'
            if dest.exists():
                print('skip existing', dest)
                continue
            z = infer(net, frames, start + 10 * np.arange(32))
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open('xb') as f:
                np.savez(f, **z)
            print('saved', dest, flush=True)


if __name__ == '__main__':
    main()
