"""Additional check for optional materialized three-scale coordinate branches."""
from __future__ import annotations
import json
import math
import os
from pathlib import Path
import torch
from .lie_generators import relation_errors
from .local_geometry import right_jacobian, pullback, jacobian_statistics
from .motion_representation import vec, HomogeneousBlock
from .multiscale_blocks import shared_metric, metric_coordinate_block, DirectSum
from .se3_ops import se3_exp, inverse


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CPU-only: hide CUDA devices')
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(2)
    root = Path(__file__).resolve().parents[1]
    output = root / '6dof/outputs/MS_SE3_DeepLie/step1A/metric_branch_validation.json'
    if output.exists():
        raise FileExistsError(output)
    rows = []
    baseline = HomogeneousBlock()
    t = se3_exp(torch.tensor([.4, -.2, .3, .7, -.1, .4]))
    g = se3_exp(torch.tensor([-.2, .1, .5, -.3, .2, .1]))
    j = right_jacobian(baseline.encode, t)
    blocks = []
    for ell, degrees in zip([.05, .2, .8], [5., 15., 45.]):
        theta = math.radians(degrees)
        w = shared_metric(ell, theta)
        block = metric_coordinate_block(ell, theta)
        blocks.append(block)
        jb = right_jacobian(block.encode, t)
        relations = relation_errors(block.generators())
        errors = {
            'encode_vs_metric_factor': float((block.encode(t) - torch.linalg.cholesky(w).T @ vec(t)).abs().max()),
            'group_composition': float((block.rho(g @ t) - block.rho(g) @ block.rho(t)).abs().max()),
            'equivariance': float((block.encode(g @ t) - block.rho(g) @ block.encode(t)).abs().max()),
            'inverse': float((block.rho(inverse(t)) @ block.rho(t) - torch.eye(16)).abs().max()),
            'pullback_vs_shared_W': float((jb.T @ jb - pullback(j, w)).abs().max()),
            'bracket': max(r['max_abs_error'] for r in relations)}
        stats = jacobian_statistics(jb)
        if max(errors.values()) > 1e-10 or stats['numeric_rank'] != 6:
            raise AssertionError('Materialized metric branch violates its construction')
        rows.append({'ell_m': ell, 'theta_deg': degrees, 'errors': errors,
                     'each_36_bracket_relation': relations, 'J_statistics': stats})
    total = DirectSum(blocks)
    joined = torch.cat([b.encode(t) for b in blocks])
    errors = {'joined_encoding': float((total.encode(t) - joined).abs().max()),
              'direct_sum_group': float((total.rho(g @ t) - total.rho(g) @ total.rho(t)).abs().max()),
              'direct_sum_equivariance': float((total.encode(g @ t) - total.rho(g) @ total.encode(t)).abs().max())}
    stats = jacobian_statistics(right_jacobian(total.encode, t))
    if max(errors.values()) > 1e-10 or stats['numeric_rank'] != 6:
        raise AssertionError('Metric direct sum failed')
    report = {'passed': True, 'device': 'cpu', 'dtype': 'float64',
              'construction': 'B_k=chol(W_k)^T; z_k=B_k z; rho_k=B_k rho B_k^-1; G_ki=B_k G_i B_k^-1',
              'three_materialized_branches': rows, 'joined_48D_errors': errors,
              'joined_J_statistics': stats,
              'interpretation': 'Exactly equivalent metric coordinate copies; three branches are legal but do not add pose information.',
              'network_updates': 0, 'camera_updates': 0, 'GPU_used': False}
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'passed': True, 'joined_48D_errors': errors, 'J_rank': stats['numeric_rank']}, indent=2))

if __name__ == '__main__':
    main()
