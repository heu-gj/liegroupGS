"""Train-window orientation augmentation under the historical left action."""
from itertools import permutations, product

import torch


def chart_transforms(center):
    """Return the 24 cube rotations about the fixed training center."""
    axes = torch.eye(3, dtype=center.dtype, device=center.device)
    rotations = []
    for order in permutations(range(3)):
        for signs in product((-1, 1), repeat=3):
            rotation = axes[list(order)] * center.new_tensor(signs)
            if torch.linalg.det(rotation) > 0:
                rotations.append(rotation)
    rotations = torch.stack(rotations)
    transforms = torch.eye(4, dtype=center.dtype, device=center.device).repeat(len(rotations), 1, 1)
    transforms[:, :3, :3] = rotations
    transforms[:, :3, 3] = center - (rotations @ center)
    return transforms


def orient_windows(windows, transforms, orientation_ids):
    """Apply the same chosen transform to every pose in each batch window."""
    return transforms[orientation_ids].unsqueeze(-3) @ windows
