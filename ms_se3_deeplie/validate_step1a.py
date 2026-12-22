"""Deterministic CPU mathematical validation; no datasets/checkpoints/optimizer.

Run from repository root:
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 /data1/users/zhangqun/conda-envs/py310/bin/python -B -m ms_se3_deeplie.validate_step1a --output 6dof/outputs/MS_SE3_DeepLie/step1A
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import traceback
import torch
from . import TWIST_ORDER, VEC_ORDER
from .se3_ops import (hat3, hat6, vee6, so3_exp, so3_log, se3_exp, se3_log,
                      inverse, compose, relative_left, relative_right, adjoint,
                      lie_bracket, rotation_geodesic, translation_distance,
                      from_rt, swap_twist_order)
from .lie_generators import (structure_constants, homogeneous_generators, relation_errors,
                             bracket_defects, adjoint_algebra)
from .motion_representation import (vec, unvec, kron, left_action, right_action,
                                    HomogeneousBlock)
from .multiscale_blocks import DirectSum, SE3Automorphism, shared_metric
from .local_geometry import (right_jacobian, pullback, jacobian_statistics,
                             covariance_statistics, state_generator_jacobian,
                             generator_gram)

ROOT = Path(__file__).resolve().parents[1]
ATOL = 1e-10
SEED = 44911
AXIS_DISPLAY = [('tx', 3), ('ty', 4), ('tz', 5), ('rx', 0), ('ry', 1), ('rz', 2)]
OUTPUT_NAMES = ['algebra_validation.json', 'group_action_validation.json',
                'multiscale_feasibility.json', 'analytical_baseline.json',
                'local_geometry_validation.json']


def maxabs(x):
    if not bool(torch.isfinite(x).all()):
        raise AssertionError('NaN/Inf in mathematical validation')
    return float(x.detach().abs().max())


def close_error(a, b, tolerance=ATOL):
    error = maxabs(a - b)
    if error > tolerance:
        raise AssertionError(f'Mathematical identity error {error} > {tolerance}')
    return error


def dump(path, data):
    text = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    with path.open('w') as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())


def cases():
    axes = [torch.eye(3)[i] for i in range(3)] + [torch.tensor([1., 2., -3.]) / math.sqrt(14)]
    rows = [('identity', torch.zeros(6))]
    for i, axis in enumerate(axes):
        for name, angle in [('near_zero', 1e-10), ('small', 1e-5), ('medium', .4),
                            ('near_pi_below', math.pi - 1e-7), ('exact_pi', math.pi),
                            ('near_pi_above', math.pi + 1e-7), ('2pi', 2 * math.pi)]:
            rows.append((f'{name}_axis{i}', torch.cat((axis * angle, torch.tensor([.3, -.2, .1])))))
    for magnitude in [.001, .1, 1., 5.]:
        for i in range(8):
            axis = torch.randn(3)
            axis /= axis.norm()
            omega = axis * torch.rand(()) * math.pi
            rows.append((f'random_translation_scale{magnitude}_{i}', torch.cat((omega, torch.randn(3) * magnitude))))
    return [(name, xi, se3_exp(xi)) for name, xi in rows]


def validate_algebra():
    h = homogeneous_generators()
    c = structure_constants()
    relations = relation_errors(h)
    if max(r['max_abs_error'] for r in relations) > ATOL:
        raise AssertionError('Homogeneous Lie brackets failed')
    e = torch.eye(6)
    coordinate_rows = []
    for i in range(6):
        for j in range(6):
            b = lie_bracket(e[i], e[j])
            coordinate_rows.append({'i': i, 'j': j,
                                    'epsilon_vs_cross_error': close_error(b, c[i, j]),
                                    'hat_bracket_error': close_error(hat6(b), h[i] @ h[j] - h[j] @ h[i])})
    x, y, z = torch.randn(3, 6)
    jacobi = lie_bracket(x, lie_bracket(y, z)) + lie_bracket(y, lie_bracket(z, x)) + lie_bracket(z, lie_bracket(x, y))
    report = {'passed': True, 'twist_order': list(TWIST_ORDER),
              'structure_constants': c.tolist(), 'homogeneous_generators_6x4x4': h.tolist(),
              'each_of_36_bracket_relations': relations, 'coordinate_cross_validation': coordinate_rows,
              'adjoint_algebra_error': close_error(adjoint_algebra(x) @ y, lie_bracket(x, y)),
              'jacobi_max_abs': close_error(jacobi, torch.zeros(6)),
              'note': 'Right-action generators are anti-representations; do not impose these left brackets on them.'}
    return report


def validate_core(all_cases):
    rows = []
    eye = torch.eye(4)
    for name, xi, t in all_cases:
        recovered = se3_log(t)
        row = {'case': name, 'input_twist_omega_v': xi.tolist(),
               'exp_vs_independent_matrix_exponential': close_error(t, torch.matrix_exp(hat6(xi))),
               'Exp_Log_matrix_roundtrip': close_error(se3_exp(recovered), t),
               'inverse_right': close_error(t @ inverse(t), eye),
               'inverse_left': close_error(inverse(t) @ t, eye),
               'rotation_orthogonality': close_error(t[:3, :3].T @ t[:3, :3], torch.eye(3)),
               'rotation_det_error': abs(float(torch.det(t[:3, :3])) - 1),
               'principal_Log_rotation_angle': float(recovered[:3].norm())}
        if xi[:3].norm() < math.pi - 1e-6:
            row['Log_Exp_twist_roundtrip'] = close_error(recovered, xi)
        rows.append(row)
    x = torch.tensor([.4, -.2, .3, .1, .2, -.1])
    y = torch.tensor([-.2, .1, .3, .2, -.1, .3])
    t, u = se3_exp(x), se3_exp(y)
    rels = {'left': close_error(relative_left(t, u) @ t, u),
            'right': close_error(t @ relative_right(t, u), u),
            'conjugate_left_right': close_error(relative_left(t, u), t @ relative_right(t, u) @ inverse(t)),
            'adjoint_Exp': close_error(t @ se3_exp(y) @ inverse(t), se3_exp(adjoint(t) @ y)),
            'adjoint_hat': close_error(hat6(adjoint(t) @ y), t @ hat6(y) @ inverse(t)),
            'adjoint_composition': close_error(adjoint(t @ u), adjoint(t) @ adjoint(u)),
            'compose_contract': close_error(compose(t, u), t @ u),
            'hat_vee_roundtrip': close_error(vee6(hat6(x)), x),
            'explicit_old_order_roundtrip': close_error(swap_twist_order(swap_twist_order(x)), x)}
    # A motion with independent translation and rotation makes order observable.
    ht = se3_exp(torch.tensor([0., 0., 0., .7, -.2, .1]))
    hr = se3_exp(torch.tensor([0., 0., .8, 0., 0., 0.]))
    order_difference = maxabs(ht @ hr - hr @ ht)
    if order_difference < .1:
        raise AssertionError('Noncommuting control did not exercise noncommutativity')
    u0 = torch.zeros(6, requires_grad=True)
    xg = x.clone().requires_grad_(True)
    gradchecks = {
        'Exp_at_zero': torch.autograd.gradcheck(se3_exp, (u0,), atol=1e-6, rtol=1e-4),
        'Exp_at_generic': torch.autograd.gradcheck(se3_exp, (xg,), atol=1e-6, rtol=1e-4),
        'Log_Exp_away_from_cut': torch.autograd.gradcheck(lambda q: se3_log(se3_exp(q)), (xg,), atol=1e-6, rtol=1e-4)}
    for sign in [-1, 1]:
        q = torch.tensor([math.pi + sign * 1e-5, .01, -.02, .2, .1, -.1], requires_grad=True)
        gradchecks[f'Exp_near_pi_side{sign}'] = torch.autograd.gradcheck(se3_exp, (q,), atol=1e-6, rtol=1e-4)
    if not all(gradchecks.values()):
        raise AssertionError('autograd checks failed')
    batched_x = torch.randn(2, 3, 6) * .2
    batched_t = se3_exp(batched_x)
    rels['batch_2x3_matrix_exponential'] = close_error(batched_t, torch.matrix_exp(hat6(batched_x)))
    rels['batch_2x3_Log_Exp'] = close_error(se3_log(batched_t), batched_x)
    rels['rotation_geodesic'] = close_error(rotation_geodesic(torch.eye(3), so3_exp(x[:3])), x[:3].norm())
    rels['translation_distance'] = close_error(translation_distance(t, u), (t[:3, 3] - u[:3, 3]).norm())
    # Independent SO(3) left-Jacobian series at a coupled motion.
    w = hat3(x[:3])
    Vseries = torch.eye(3)
    power = torch.eye(3)
    for n in range(1, 25):
        power = power @ w
        Vseries = Vseries + power / float(math.factorial(n + 1))
    coupling = {'Vv_vs_actual_translation_error': close_error(t[:3, 3], Vseries @ x[3:]),
                'actual_translation_vs_v_difference': maxabs(t[:3, 3] - x[3:])}
    if coupling['actual_translation_vs_v_difference'] < 1e-3:
        raise AssertionError('Coupled motion failed to exercise V(omega)v')
    return {'passed': True, 'core_case_count': len(rows), 'core_operations': rows,
            'conventions_and_distances': rels, 'noncommuting_order_max_abs_difference': order_difference,
            'semidirect_product_coupling': coupling, 'autograd_gradchecks': gradchecks,
            'batch_shape': list(batched_t.shape), 'pi_scope': 'Matrix roundtrip only at exact pi; no unique Log derivative claimed.'}


def validate_baseline(all_cases):
    rows = []
    for i, (name, _, t) in enumerate(all_cases):
        g = all_cases[(i * 7 + 3) % len(all_cases)][2]
        h = all_cases[(i * 11 + 5) % len(all_cases)][2]
        rows.append({'case': name,
                     'left_vec_identity': close_error(vec(g @ t), left_action(g) @ vec(t)),
                     'right_vec_identity': close_error(vec(t @ h), right_action(h) @ vec(t)),
                     'unvec_roundtrip': close_error(unvec(vec(t)), t),
                     'two_sided_vec_identity': close_error(vec(g @ t @ h), kron(h.T, g) @ vec(t)),
                     'left_homomorphism': close_error(left_action(h @ g), left_action(h) @ left_action(g)),
                     'right_antihomomorphism': close_error(right_action(g @ h), right_action(h) @ right_action(g)),
                     'commuting_left_and_right_operators': close_error(left_action(g) @ right_action(h), right_action(h) @ left_action(g)),
                     'left_inverse': close_error(left_action(inverse(g)) @ left_action(g), torch.eye(16)),
                     'right_inverse': close_error(right_action(inverse(h)) @ right_action(h), torch.eye(16))})
    generators = HomogeneousBlock().generators()
    relations = relation_errors(generators)
    if max(r['max_abs_error'] for r in relations) > ATOL:
        raise AssertionError('Analytic baseline algebra failed')
    right_g = kron(homogeneous_generators().transpose(-1, -2), torch.eye(4))
    c = structure_constants()
    right_comm = right_g[:, None] @ right_g[None, :] - right_g[None, :] @ right_g[:, None]
    anti_error = close_error(right_comm, -torch.einsum('ijk,kab->ijab', c, right_g))
    periodic = []
    for axis in [torch.eye(3)[i] for i in range(3)] + [torch.tensor([1., 2., -3.]) / math.sqrt(14)]:
        xi = torch.cat((axis * (2 * math.pi), torch.zeros(3)))
        periodic.append({'axis': axis.tolist(), 'matrix_exp_2pi_error': close_error(torch.matrix_exp(torch.einsum('i,ijk->jk', xi, generators)), torch.eye(16)),
                         'direct_rho_2pi_error': close_error(left_action(se3_exp(xi)), torch.eye(16))})
    chain_rows = []
    chain = torch.eye(4)
    operator = torch.eye(16)
    anchor = all_cases[4][2]
    for i in range(64):
        g = se3_exp(torch.randn(6) * .05)
        chain = g @ chain
        operator = left_action(g) @ operator
        if i + 1 in [1, 2, 4, 8, 16, 32, 64]:
            chain_rows.append({'steps': i + 1, 'matrix_composition_error': close_error(operator, left_action(chain)),
                               'encoded_endpoint_error': close_error(operator @ vec(anchor), vec(chain @ anchor))})
    cycle_error = close_error(left_action(inverse(chain)) @ operator, torch.eye(16))
    # Negative controls detect vec order confusion and right-order reversal.
    a, b = all_cases[7][2], all_cases[17][2]
    wrong_vec = maxabs((a @ b).reshape(16) - left_action(a) @ b.reshape(16))
    wrong_right_order = maxabs(right_action(a @ b) - right_action(a) @ right_action(b))
    if min(wrong_vec, wrong_right_order) < 1e-3:
        raise AssertionError('Convention negative controls did not detect the mistake')
    bt = torch.stack([a, b]).reshape(2, 1, 4, 4)
    bg = torch.stack([b, a, all_cases[5][2]]).reshape(1, 3, 4, 4)
    batch_error = close_error((left_action(bg) @ vec(bt)[..., None]).squeeze(-1), vec(bg @ bt))
    return {'passed': True, 'vectorization': VEC_ORDER,
            'z_definition': 'z(T)=vec_c(T); exact inverse unvec_c(z), no fitted decoder',
            'each_group_action_case': rows, 'each_36_generator_relation': relations,
            'right_generators_negative_bracket_error': anti_error,
            'two_pi_periodicity': periodic, 'chain': chain_rows, 'cycle_error': cycle_error,
            'broadcast_2x3_error': batch_error,
            'expected_rejected_convention_controls': {'wrong_row_vec_with_column_action_error': wrong_vec,
                                                       'wrong_right_homomorphism_order_error': wrong_right_order}}


def fixtures():
    bases = []
    seeds = []
    for i in range(3):
        raw = torch.randn(16, 16) * .025
        u = torch.matrix_exp(raw - raw.T)
        q = u @ torch.diag(torch.exp(torch.linspace(-.15, .15, 16)))
        bases.append(q)
        seeds.append(torch.eye(4) + torch.randn(4, 4) * .025)
    a_blocks = [HomogeneousBlock(basis=bases[i], seed=seeds[i], dual=(i == 2)) for i in range(3)]
    b_blocks = [HomogeneousBlock(ell, bases[i], seeds[i]) for i, ell in enumerate([.05, .2, .8])]
    return a_blocks, b_blocks


def representation_validation(model, all_cases):
    relations = relation_errors(model.generators())
    if max(r['max_abs_error'] for r in relations) > ATOL:
        raise AssertionError('A selected legal block/direct sum broke its Lie algebra')
    group_rows = []
    for i in range(0, len(all_cases), 3):
        name, xi, t = all_cases[i]
        g = all_cases[(i + 9) % len(all_cases)][2]
        group_rows.append({'case': name,
                           'group_composition': close_error(model.rho(g @ t), model.rho(g) @ model.rho(t)),
                           'equivariant_encoding': close_error(model.encode(g @ t), model.rho(g) @ model.encode(t)),
                           'inverse': close_error(model.rho(inverse(t)) @ model.rho(t), torch.eye(model.dimension)),
                           'Exp_generator_vs_direct': close_error(torch.matrix_exp(torch.einsum('i,ijk->jk', xi, model.generators())), model.rho(t))})
    periodic = []
    for i in range(3):
        xi = torch.zeros(6)
        xi[i] = 2 * math.pi
        periodic.append(close_error(torch.matrix_exp(torch.einsum('i,ijk->jk', xi, model.generators())), torch.eye(model.dimension)))
    return {'dimension': model.dimension, 'each_36_bracket_relation': relations,
            'group_rows': group_rows, 'identity': close_error(model.rho(torch.eye(4)), torch.eye(model.dimension)),
            'two_pi_rotation_errors': periodic, 'passed': True}


def validate_automorphisms(all_cases):
    h = homogeneous_generators()
    axes = torch.eye(6)
    candidates = [SE3Automorphism(a) for a in [1., .05, .2, .8, 20., -2.]]
    candidates.append(SE3Automorphism(2.3, so3_exp(torch.tensor([.4, -.3, .2])), torch.tensor([.7, -.2, .4])))
    valid = []
    for phi in candidates:
        L = phi.algebra_matrix()
        transformed = torch.einsum('ki,kab->iab', L, h)
        relations = relation_errors(transformed)
        if max(r['max_abs_error'] for r in relations) > ATOL:
            raise AssertionError('Claimed automorphism breaks Lie brackets')
        examples = []
        for i in [0, 3, 8, 15, 24, 37, 55]:
            _, xi, t = all_cases[i]
            u = all_cases[(i + 5) % len(all_cases)][2]
            examples.append({'case': i, 'group_homomorphism': close_error(phi.group(t @ u), phi.group(t) @ phi.group(u)),
                             'algebra_vs_group_Exp': close_error(phi.group(t), se3_exp(L @ xi)),
                             'coordinate_bracket': close_error(L @ lie_bracket(axes[0] + axes[4], axes[1] + axes[5]),
                                                               lie_bracket(L @ (axes[0] + axes[4]), L @ (axes[1] + axes[5])))})
        valid.append({'translation_scale_a': phi.scale, 'rotation_S': phi.S.tolist(), 'origin_b': phi.b.tolist(),
                      'algebra_map': L.tolist(), 'algebra_map_rank': int(torch.linalg.matrix_rank(L)),
                      'each_36_bracket_relation': relations, 'group_examples': examples})
    return valid


def rejected_scaling_controls(all_cases):
    """Expected failures reject these proposals; they are never candidates."""
    h = homogeneous_generators()
    controls = []
    for name, weights in [
        ('uniform_rotation_x2', [2., 2., 2., 1., 1., 1.]),
        ('rotation_and_translation_x2', [2., 2., 2., 2., 2., 2.]),
        ('anisotropic_translation_1_2_3', [1., 1., 1., 1., 2., 3.]),
        ('uniform_rotation_minus1', [-1., -1., -1., 1., 1., 1.]),
        ('zero_translation_homomorphism_but_not_automorphism', [1., 1., 1., 0., 0., 0.])]:
        L = torch.diag(torch.tensor(weights))
        gs = h * torch.tensor(weights)[:, None, None]
        relations = relation_errors(gs)
        bracket_error = max(r['max_abs_error'] for r in relations)
        # Principal-Log exponentiation cannot repair an invalid algebra map.
        def bad_group(t):
            return torch.matrix_exp(hat6(L @ se3_log(t)))
        t = se3_exp(torch.tensor([.4, -.2, .3, .1, .2, -.3]))
        u = se3_exp(torch.tensor([-.2, .5, .1, -.3, .1, .2]))
        group_error = maxabs(bad_group(t @ u) - bad_group(t) @ bad_group(u))
        jl = torch.autograd.functional.jacobian(lambda x: vec(bad_group(se3_exp(x))), torch.zeros(6))
        rank = int(torch.linalg.matrix_rank(jl, atol=1e-12, rtol=1e-7))
        if name.startswith('zero_translation'):
            if bracket_error > ATOL or group_error > ATOL or rank != 3:
                raise AssertionError('Degenerate homomorphism control classification wrong')
            verdict = 'valid nonfaithful homomorphism; not invertible automorphism; loses translation, rejected'
        else:
            if bracket_error < 1e-3 or group_error < 1e-3:
                raise AssertionError('Invalid scaling was not detected')
            verdict = 'fails brackets and group composition, rejected before any learning'
        controls.append({'name': name, 'weights_rx_ry_rz_tx_ty_tz': weights,
                         'each_36_bracket_relation': relations, 'max_bracket_defect': bracket_error,
                         'group_composition_error': group_error, 'six_axis_J_numeric_rank_at_identity': rank,
                         'verdict': verdict, 'accepted_as_candidate': False})
    return controls


def validate_geometry(all_cases, a_blocks, b_blocks):
    models = [('analytic16', HomogeneousBlock())]
    models += [(f'A_block{i}', b) for i, b in enumerate(a_blocks)]
    models += [('A_direct_sum48', DirectSum(a_blocks))]
    models += [(f'B_block{i}_ell{b.ell}', b) for i, b in enumerate(b_blocks)]
    models += [('B_direct_sum48', DirectSum(b_blocks))]
    anchors = [all_cases[i] for i in [0, 3, 11, 18, 24, 60]]
    scales = torch.tensor([math.radians(5)] * 3 + [.05] * 3)
    reports = []
    fd_rows = []
    for label, model in models:
        for anchor_name, _, t in anchors:
            j = right_jacobian(model.encode, t)
            w = torch.eye(model.dimension)
            G = pullback(j, w)
            z = model.encode(t)
            k = state_generator_jacobian(model.generators(), z)
            formula_error = close_error(j, k @ adjoint(t))
            stats = jacobian_statistics(j)
            scaled = jacobian_statistics(j, w, scales)
            if stats['numeric_rank'] != 6 or scaled['numeric_rank'] != 6 or min(stats['axis_response_norms']) <= 0:
                raise AssertionError('A selected candidate lost a local degree of freedom')
            finite = []
            for eps in [1e-3, 1e-4, 1e-5, 1e-6]:
                axis_rows = []
                for axis_name, index in AXIS_DISPLAY:
                    direction = torch.eye(6)[index]
                    fd = (model.encode(t @ se3_exp(direction * eps)) - model.encode(t @ se3_exp(-direction * eps))) / (2 * eps)
                    error = maxabs(fd - j[:, index])
                    tolerance = 1e-7 + 1e-5 * float(j[:, index].abs().max())
                    passed = error <= tolerance
                    axis_rows.append({'axis': axis_name, 'twist_index': index, 'max_abs_error': error,
                                      'tolerance': tolerance, 'passed': passed})
                    if not passed:
                        raise AssertionError(f'Central finite difference failed: {label}/{anchor_name}/{axis_name}')
                row = {'model': label, 'anchor': anchor_name, 'epsilon_rad_or_m': eps, 'axis_checks': axis_rows}
                finite.append(row)
                fd_rows.append(row)
            reports.append({'model': label, 'anchor': anchor_name, 'pose': t.tolist(),
                            'W_definition': f'I{model.dimension}', 'J': j.tolist(), 'pullback_JtWJ': G.tolist(),
                            'raw_J_statistics_rad_m': stats, 'weighted_dimensionless_J_statistics': scaled,
                            'dimensionless_coordinate_scales_omega_v': scales.tolist(),
                            'J_vs_K_Ad_error': formula_error,
                            'cross_rotation_translation_block': G[:3, 3:].tolist(),
                            'pullback_min_eigenvalue': float(torch.linalg.eigvalsh(G).min())})
    # Shared representation, only W differs. No generator scaling.
    shared = []
    baseline = HomogeneousBlock()
    for ell, degrees in zip([.05, .2, .8], [5., 15., 45.]):
        theta = math.radians(degrees)
        w = shared_metric(ell, theta)
        expected = torch.diag(torch.tensor([1 / theta ** 2] * 3 + [1 / ell ** 2] * 3))
        for name, _, t in anchors:
            j = right_jacobian(baseline.encode, t)
            G = pullback(j, w)
            expected_error = close_error(G, expected)
            stats = jacobian_statistics(j, w, scales)
            if stats['numeric_rank'] != 6:
                raise AssertionError('Shared positive metric lost a degree of freedom')
            local_scales = torch.tensor([theta] * 3 + [ell] * 3)
            shared.append({'ell_m': ell, 'theta_deg': degrees, 'anchor': name,
                           'W_diagonal_in_column_vec_order': w.diagonal().tolist(),
                           'pullback_JtWJ': G.tolist(), 'expected_diagonal_error': expected_error,
                           'common_50mm_5deg_statistics': stats,
                           'own_scale_dimensionless_statistics': jacobian_statistics(j, w, local_scales)})
    # Coupling is real in the group and in left coordinates; right pullback
    # of the simple isotropic homogeneous code can nevertheless be diagonal.
    t = se3_exp(torch.tensor([.4, -.1, .2, .7, -.3, .4]))
    j = right_jacobian(baseline.encode, t)
    k = state_generator_jacobian(baseline.generators(), baseline.encode(t))
    Gleft, Gright = k.T @ k, j.T @ j
    coupling = {'anchor': t.tolist(), 'left_generator_metric': Gleft.tolist(),
                'right_pullback_metric': Gright.tolist(),
                'left_cross_frobenius': float(Gleft[:3, 3:].norm()),
                'right_cross_frobenius': float(Gright[:3, 3:].norm()),
                'coordinate_conversion_error': close_error(Gright, adjoint(t).T @ Gleft @ adjoint(t)),
                'interpretation': 'Zero right cross block here is an exact property of z=vec(T),W=I; it does not remove semidirect-product coupling.'}
    # Rich population vs a narrow one-axis trajectory, same full-rank encoder.
    directions = torch.randn(384, 3)
    directions /= directions.norm(dim=-1, keepdim=True)
    angle = torch.rand(384, 1) * math.pi
    population = se3_exp(torch.cat((directions * angle, torch.rand(384, 3) * 4 - 2), -1))
    line_xi = torch.zeros(128, 6)
    line_xi[:, 3] = torch.linspace(-1, 1, 128)
    line = se3_exp(line_xi)
    covariance = []
    for label, model in models:
        for population_label, poses in [('rich_synthetic_384', population), ('single_tx_trajectory_128', line)]:
            raw = covariance_statistics(model.encode(poses))
            canonical = covariance_statistics(model.canonical_encode(poses)) if isinstance(model, HomogeneousBlock) else None
            covariance.append({'model': label, 'population': population_label,
                               'raw': raw, 'removed_known_Q_canonical': canonical,
                               'not_a_training_or_data_split': True})
    constant = covariance_statistics(torch.zeros(32, 16))
    if constant['entropy_effective_rank_from_covariance_eigenvalues'] is not None:
        raise AssertionError('Zero variance was incorrectly assigned an entropy rank')
    # An explicit rank-deficient code is rejected, although the operator Gram
    # remains full rank. This is a diagnostic negative control only.
    h = homogeneous_generators()
    rotation_only = lambda pose: vec(pose[:3, :3])
    degenerate_j = right_jacobian(rotation_only, t)
    zero_j = right_jacobian(lambda pose: vec(pose) * 0, t)
    operatorG = generator_gram(baseline.generators(), torch.eye(16))
    controls = {'rotation_only_J_numeric_rank': jacobian_statistics(degenerate_j)['numeric_rank'],
                'zero_code_J_numeric_rank': jacobian_statistics(zero_j)['numeric_rank'],
                'zero_code_covariance': constant,
                'full_operator_Gram_rank_despite_zero_code': int(torch.linalg.matrix_rank(operatorG)),
                'verdict': 'both degenerate encoders rejected, not selected candidates'}
    if controls['rotation_only_J_numeric_rank'] != 3 or controls['zero_code_J_numeric_rank'] != 0:
        raise AssertionError('Degeneracy controls failed')
    # Autograd through fixed generic Q,C coordinates; no optimizer and no fit.
    q = a_blocks[0].Q.clone().requires_grad_(True)
    seed = a_blocks[0].C.clone().requires_grad_(True)
    model = HomogeneousBlock(.2, q, seed)
    grad_ok = torch.autograd.gradcheck(lambda q_, c_: (q_ @ vec(model.phi(t) @ c_)[..., None]).squeeze(-1), (q, seed), atol=1e-6, rtol=1e-4)
    grad_action = torch.autograd.gradcheck(lambda q_: torch.linalg.solve(q_.T, (q_ @ left_action(model.phi(t))).T).T,
                                          (q,), atol=1e-6, rtol=1e-4)
    if not grad_ok or not grad_action:
        raise AssertionError('Basis/seed parameter gradcheck failed')
    return {'passed': True, 'J_definition': 'd z(T Exp(xi))/d xi at 0, shape D x 6',
            'effective_rank_definitions': {'numeric_J_rank': 'count(s > max(atol,rtol*smax))',
                'J_singular_entropy_rank': 'exp(H(s/sum(s)))',
                'J_energy_entropy_rank': 'exp(H(s^2/sum(s^2))); in [1,6] for nonzero J',
                'latent_covariance_entropy_rank': 'exp(H(lambda/sum(lambda))) across sampled poses; not a local J statistic',
                'zero_spectrum': 'entropy rank undefined, serialized as null; numeric rank zero'},
            'engineering_targets_not_theorems': 'Entropy effective rank >=6 implies perfectly balanced six singular values; rank 6 does not imply this. Condition <=1000 is a probe/scale-dependent target.',
            'candidate_J_records': reports, 'central_finite_differences': fd_rows,
            'shared_representation_three_metrics': shared, 'coupling_explanation': coupling,
            'population_covariance_diagnostics': covariance,
            'expected_rejected_degeneracy_controls': controls,
            'parameter_gradcheck_no_updates': {'encode_Q_C': grad_ok, 'action_Q_solve': grad_action}}


def validate_multiscale(all_cases, a_blocks, b_blocks):
    A = {'name': 'A direct sum of legal group representations',
         'definition': 'rho=diag(Q0 D(g) Q0^-1,Q1 D(g) Q1^-1,Q2 D(g^-T) Q2^-1); D=I4 kron g',
         'distinct_representations': 'two primal homogeneous copies and one dual contragredient copy, all 16-dimensional',
         'mathematically_valid': True, 'brackets': True, 'group_composition': True,
         'retains_six_dof': 'each chosen full invertible orbit seed has rank-six J; a generic direct sum need not be faithful',
         'automatically_multiscale': False,
         'risk': 'Direct sum alone provides no physical scales. Repeated equivalent copies add redundant coordinates, not new pose information.',
         'complexity': 'K=3 independent 16D blocks; sum O(d_k^3) setup/solve, 48D latent; do not compute dense 48x48 exp in production',
         'blocks': [representation_validation(b, all_cases) for b in a_blocks],
         'direct_sum': representation_validation(DirectSum(a_blocks), all_cases)}
    B = {'name': 'B common-translation-scaling automorphisms',
         'definition': 'Phi(R,t)=(S R S^T,a S t+(I-S R S^T)b), a!=0; dPhi(omega,v)=(S omega,a S v+b cross S omega)',
         'block_scale_special_case': 'S=I,b=0,a=1/ell_k, ell_k=(0.05,0.20,0.80)m',
         'mathematically_valid': True, 'brackets': True, 'group_composition': True,
         'retains_six_dof': 'yes for finite nonzero a, invertible Q/C and full orbit code',
         'scalar_scaling_constraints': 'Jprime=r J,Vprime=s V gives r^2=r and r*s=s. Invertible full SE3 requires r=1 and s!=0.',
         'anisotropic_translation_constraint': 'With rotations fixed, M must commute with all SO(3) rotations; a diagonal M must be scalar.',
         'risk': 'ell->0 magnifies condition/roundoff; ell->infinity suppresses translations; rotational bandwidth cannot be adjusted this way.',
         'complexity': 'O(K) translation scale changes plus K legal blocks; simpler algebra than unrestricted generators',
         'blocks': [representation_validation(b, all_cases) for b in b_blocks],
         'direct_sum': representation_validation(DirectSum(b_blocks), all_cases),
         'automorphism_family_tests': validate_automorphisms(all_cases)}
    C = {'name': 'C shared representation plus multiple positive metrics',
         'definition': 'z(T)=vec_c(T),rho=I4 kron g; W_k SPD with R-coordinate weight=1/(2 theta_k^2) and t-coordinate weight=1/ell_k^2',
         'metric_pairs_m_deg': [[.05, 5.], [.2, 15.], [.8, 45.]],
         'right_pullback': 'J^T W_k J=diag(theta_k^-2 I3,ell_k^-2 I3)',
         'mathematically_valid': True, 'brackets': True, 'group_composition': True,
         'retains_six_dof': 'yes: same injective 16D orbit code, W_k SPD does not change its rank',
         'risk': 'Different quadratic weights alone are not finite-band receptive fields or periodic grid cells; weights need fixed bounds and units.',
         'complexity': 'one 16D code/action plus K diagonal SPD weights; no extra generators, minimum implementation/identifiability cost',
         'three_blocks_interpretation': 'Keep three metric branches; materializing three duplicate latents is optional and redundant.',
         'group_validation': representation_validation(HomogeneousBlock(), all_cases)}
    controls = rejected_scaling_controls(all_cases)
    return {'passed': True, 'A': A, 'B': B, 'C': C,
            'expected_rejected_scalings': controls,
            'recommendation_for_step1B': 'C shared faithful representation plus three explicit metric branches. Keep B translation automorphisms + A direct sum as a separately tested ablation; no arbitrary rotational generator scaling.',
            'three_scales_can_be_retained': True,
            'three_independent_representations_required': False,
            'rejected_controls_do_not_pass': True,
            'no_training_authorized_or_run': True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if (ROOT / '3dof').resolve() in output.parents:
        raise RuntimeError('This Step 1A runner refuses to write into protected 3dof; resolve the output-path conflict first')
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in OUTPUT_NAMES):
        raise FileExistsError('Existing Step 1A results will not be overwritten')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('Run with CUDA_VISIBLE_DEVICES empty: CPU-only validation')
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    common = {'stage': 'Step1A', 'date_local': '2026-11-20', 'timezone': 'Asia/Singapore',
              'seed': SEED, 'dtype': 'float64', 'device': 'cpu', 'twist_order': list(TWIST_ORDER),
              'matrix_vec_order': VEC_ORDER, 'atol_for_identities': ATOL,
              'network_updates': 0, 'camera_updates': 0, 'Gaussian_updates': 0,
              'GPU_used': False, 'torch_version': torch.__version__, 'python': platform.python_version()}
    stage = 'algebra'
    try:
        algebra = validate_algebra()
        dump(output / 'algebra_validation.json', {**common, **algebra})
        print('ALGEBRA_PASS: all 36 epsilon/matrix bracket relations', flush=True)
        stage = 'core_operations'
        data = cases()
        core = validate_core(data)
        dump(output / 'group_action_validation.json', {**common, **core})
        print('CORE_PASS:', len(data), 'pose cases, right/left/Ad/autograd', flush=True)
        stage = 'analytical_baseline'
        baseline = validate_baseline(data)
        dump(output / 'analytical_baseline.json', {**common, **baseline})
        print('BASELINE_PASS: column vec, left/right actions, cycles, negative order controls', flush=True)
        stage = 'multiscale_feasibility'
        a_blocks, b_blocks = fixtures()
        feasibility = validate_multiscale(data, a_blocks, b_blocks)
        dump(output / 'multiscale_feasibility.json', {**common, **feasibility})
        print('MULTISCALE_PASS: A/B/C legal constructions; invalid scales explicitly rejected', flush=True)
        stage = 'local_geometry'
        geometry = validate_geometry(data, a_blocks, b_blocks)
        dump(output / 'local_geometry_validation.json', {**common, **geometry})
        print('GEOMETRY_PASS:', len(geometry['candidate_J_records']), 'full-rank candidate Jacobians', flush=True)
        maxima = {'homogeneous_bracket': max(r['max_abs_error'] for r in algebra['each_of_36_bracket_relations']),
                  'core_matrix_roundtrip': max(r['Exp_Log_matrix_roundtrip'] for r in core['core_operations']),
                  'exact_left_action': max(r['left_vec_identity'] for r in baseline['each_group_action_case']),
                  'exact_right_action': max(r['right_vec_identity'] for r in baseline['each_group_action_case']),
                  'candidate_bracket': max(r['max_abs_error'] for plan in ['A', 'B'] for r in feasibility[plan]['direct_sum']['each_36_bracket_relation']),
                  'candidate_group': max(r['group_composition'] for plan in ['A', 'B'] for r in feasibility[plan]['direct_sum']['group_rows']),
                  'candidate_FD_absolute': max(axis['max_abs_error'] for row in geometry['central_finite_differences'] for axis in row['axis_checks']),
                  'candidate_J_vs_K_Ad': max(r['J_vs_K_Ad_error'] for r in geometry['candidate_J_records'])}
        dump(output / 'validation_summary.json', {**common, 'passed': True, 'stage_status': 'completed_stop_before_Step1B',
                                                   'max_errors': maxima,
                                                   'J_numeric_ranks': sorted(set(r['raw_J_statistics_rad_m']['numeric_rank'] for r in geometry['candidate_J_records'])),
                                                   'recommended': feasibility['recommendation_for_step1B']})
        print(json.dumps({'passed': True, 'max_errors': maxima}, indent=2), flush=True)
    except Exception as error:
        failure = {**common, 'passed': False, 'failed_stage': stage,
                   'error': repr(error), 'traceback': traceback.format_exc(),
                   'stop': 'Stopped immediately; no later stages/training/3DGS/GPU executed'}
        dump(output / 'failure.json', failure)
        for name in OUTPUT_NAMES:
            if not (output / name).exists():
                dump(output / name, {**common, 'passed': False, 'status': 'not_run_after_failure', 'failed_stage': stage})
        raise

if __name__ == '__main__':
    main()
