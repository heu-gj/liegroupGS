"""Independent, jointly optimized RGB-D trajectory graphs."""
from collections import Counter
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
import torch

from downstream import mlp_residual
from step7a_constraints import deeplie_residual
from src.cameras.se3 import inverse, se3_exp, se3_log

METHODS = ("PGO-SE3-Full", "PGO-SE3-Local", "PGO-MLP-Long", "PGO-DeepLie-Long")
KINDS = dict(zip(METHODS, ("SE3", None, "MLP", "C1")))
CONDITIONS = ("full", "sparse")
SOLVER = dict(method="trf", jac="2-point", max_nfev=100, ftol=1e-9, xtol=1e-9, gtol=1e-9)
COORD_SCALE = [0.05] * 3 + [np.pi / 36] * 3


class Factors:
    def __init__(self, ids, edges):
        self.edges = edges
        lookup = {key: i for i, key in enumerate(ids)}
        self.i = torch.tensor([lookup[e["frame_i"]] for e in edges], dtype=torch.long)
        self.j = torch.tensor([lookup[e["frame_j"]] for e in edges], dtype=torch.long)
        self.z = torch.tensor([e["T_ij_obs"] for e in edges], dtype=torch.float64).reshape(-1, 4, 4)
        self.inv_z = inverse(self.z)

    def residual(self, poses, kind, priors):
        ti, tj = poses[self.i], poses[self.j]
        if kind == "SE3":
            return se3_log(self.inv_z @ inverse(ti) @ tj) / ti.new_tensor(COORD_SCALE)
        model, rms = priors[kind]
        fn = deeplie_residual if kind == "C1" else mlp_residual
        return fn(ti, tj, self.z, model) / np.sqrt(rms ** 2 + 1e-8)


def calibrate(ids, edges, noisy, priors):
    """Median norm of independent TRAIN observation residuals at the noisy prior."""
    masks = {"SE3": edges, **{k: [e for e in edges if e["temporal_offset"] in (2, 3)] for k in priors}}
    values = {}
    for kind, subset in masks.items():
        with torch.no_grad():
            norm = Factors(ids, subset).residual(noisy, kind, priors).norm(dim=-1).numpy()
        median = float(np.median(norm))
        if not np.isfinite(norm).all() or median <= 1e-8:
            raise ValueError(f"Degenerate TRAIN calibration for {kind}")
        values[kind] = dict(scale=median, weight=1 / median**2, edges=len(subset),
                            offsets=dict(Counter(e["temporal_offset"] for e in subset)),
                            median_absolute_deviation=float(np.median(np.abs(norm - median))),
                            p10=float(np.percentile(norm, 10)), p90=float(np.percentile(norm, 90)))
    return values


def components(ids, edges):
    adjacent = {n: set() for n in ids}
    for e in edges:
        i, j = e["frame_i"], e["frame_j"]
        adjacent[i].add(j)
        adjacent[j].add(i)
    seen, result = set(), []
    for n in ids:
        if n in seen:
            continue
        stack, group = [n], []
        seen.add(n)
        while stack:
            i = stack.pop()
            group.append(i)
            new = adjacent[i] - seen
            seen.update(new)
            stack.extend(new)
        result.append(sorted(group))
    return result


def graph_row(ids, edges):
    parts = components(ids, edges)
    uncovered = [p[0] for p in parts if len(p) == 1]
    return dict(nodes=len(ids), edges=len(edges), components=len(parts), component_sizes=" ".join(map(str, map(len, parts))),
                largest_component=max(map(len, parts)), observed_nodes=len(ids)-len(uncovered),
                observed_fraction=1-len(uncovered)/len(ids), isolated_nodes=len(uncovered),
                isolated_frame_ids=" ".join(map(str, uncovered)), anchors=" ".join(str(p[0]) for p in parts),
                free_variables_nodes=len(ids)-len(parts), offset1=sum(e["temporal_offset"]==1 for e in edges),
                offset2=sum(e["temporal_offset"]==2 for e in edges), offset3=sum(e["temporal_offset"]==3 for e in edges))


def huber_blocks(vector, scale):
    """Equivalent least-squares vector for a unit Huber loss on each scaled edge norm."""
    r = vector / scale
    norm = r.norm(dim=-1, keepdim=True)
    safe = norm.clamp_min(1.)
    return r * torch.sqrt(2 * safe - 1) / safe


def solve(ids, initial, edges, method, priors, calibration):
    start = time.perf_counter()
    long = KINDS[method]
    local = [e for e in edges if e["temporal_offset"] == 1]
    longer = [e for e in edges if e["temporal_offset"] in (2, 3)]
    physical = edges if long == "SE3" else local
    latent = longer if long in priors else []
    used = physical + latent
    if len(set(e["edge_id"] for e in used)) != len(used):
        raise ValueError("An edge was counted more than once")
    graph = graph_row(ids, used)
    parts = components(ids, used)
    lookup = {n: i for i, n in enumerate(ids)}
    free = [lookup[n] for p in parts for n in p[1:]]
    stay = [lookup[p[0]] for p in parts]
    factors = [(name, Factors(ids, es)) for name, es in (("SE3", physical), (long, latent)) if es]
    if not free:
        return initial.clone(), dict(**graph, status="NO_EDGES", converged=True, nfev=0, njev=0, start_cost=0.,
                                      final_cost=0., seconds=time.perf_counter()-start, physical_edges=0, latent_edges=0,
                                      pose_changed_nodes=0)
    dims = {"SE3": 6, "C1": 16, "MLP": 16}
    sparsity = lil_matrix((sum(dims[k]*len(f.edges) for k,f in factors), 6*len(free)), dtype=bool)
    free_col = {n: 6*i for i,n in enumerate(free)}
    row = 0
    for kind, f in factors:
        dim = dims[kind]
        for i, j in zip(f.i.tolist(), f.j.tolist()):
            for n in (i,j):
                if n in free_col:
                    col = free_col[n]
                    sparsity[row:row+dim, col:col+6] = True
            row += dim

    def poses(x):
        delta = torch.zeros((len(ids), 6), dtype=initial.dtype)
        delta[free] = torch.from_numpy(x.reshape(-1, 6).copy())
        return initial @ se3_exp(delta)

    @torch.no_grad()
    def residual(x):
        t = poses(x)
        return torch.cat([huber_blocks(f.residual(t, k, priors), calibration[k]["scale"]).flatten()
                          for k,f in factors]).numpy()

    zero = np.zeros(6 * len(free))
    initial_r = residual(zero)
    fit = least_squares(residual, zero, jac_sparsity=sparsity.tocsr(), **SOLVER)
    result = poses(fit.x)
    ortho = (result[:, :3, :3].mT @ result[:, :3, :3] - torch.eye(3)).abs().max()
    if not torch.equal(result[stay], initial[stay]) or not torch.isfinite(result).all() or ortho > 3e-6:
        raise ValueError(f"Anchor or pose invariant failed: {method}")
    cost = float(initial_r @ initial_r / 2)
    if not np.isfinite(fit.cost) or fit.cost > cost + 1e-8:
        raise ValueError(f"Graph solver failed to retain its initial cost: {method}")
    rank = int(np.linalg.matrix_rank(fit.jac.toarray()))
    return result, dict(**graph, status=str(fit.status), converged=bool(fit.success), nfev=fit.nfev, njev=fit.njev,
                        start_cost=cost, final_cost=float(fit.cost), optimality=float(fit.optimality),
                        seconds=time.perf_counter()-start, physical_edges=len(physical), latent_edges=len(latent),
                        jacobian_rank=rank, variables=6*len(free),
                        pose_changed_nodes=int(((result-initial).abs().amax(dim=(1,2))>1e-10).sum()))
