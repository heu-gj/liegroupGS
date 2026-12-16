"""Physical SE(3) graph with a positive scalar multiplying each edge's Huber cost."""
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'step5b_deep_lie_pose_graph_v1'))
import pilot

SCALE = pilot.step5a.SCALE
SOLVER = pilot.SOLVER


def edge_weights(edges):
    """Validate even edges outside the recoverable chain before dropping them."""
    values = []
    for edge in edges:
        w = edge.get('edge_weight')
        if isinstance(w, (bool, np.bool_)) or not isinstance(w, (float, int, np.floating, np.integer)):
            raise ValueError('Each edge requires an explicit numeric edge_weight')
        if not np.isfinite(w) or w <= 0:
            raise ValueError('edge_weight must be finite and strictly positive')
        values.append(w)
    return np.asarray(values, dtype=np.float64)


def weighted_huber(z, weights):
    """SciPy robust loss for squared residual z, using unit Huber threshold."""
    weights_by_component = np.repeat(weights, 6)
    if z.shape != weights_by_component.shape:
        raise ValueError('Expected six residual coordinates per edge')
    rho = np.stack([z.copy(), np.ones_like(z), np.zeros_like(z)])
    linear = z > 1.
    root = np.sqrt(z[linear])
    rho[0, linear] = 2. * root - 1.
    rho[1, linear] = 1. / root
    rho[2, linear] = -.5 / (z[linear] * root)
    return rho * weights_by_component


class WeightedPoseGraph:
    def __init__(self, chain, edges):
        weights = edge_weights(edges)
        self.ids = sorted(chain)
        if not self.ids:
            raise ValueError('An anchor pose is required')
        self.initial = np.stack([chain[i] for i in self.ids])
        lookup = {n: i for i, n in enumerate(self.ids)}
        keep = [k for k, e in enumerate(edges) if e['frame_i'] in lookup and e['frame_j'] in lookup]
        self.used = [edges[k] for k in keep]
        self.weights = weights[keep]
        self.i = [lookup[e['frame_i']] for e in self.used]
        self.j = [lookup[e['frame_j']] for e in self.used]
        self.inv_z = (pilot.step5a.np_inv(np.stack([e['T_ij_obs'] for e in self.used]))
                      if self.used else np.empty((0, 4, 4)))
        self.zero = np.zeros((len(self.ids)-1)*6)

    def poses(self, x):
        delta = np.zeros((len(self.ids), 6))
        delta[1:] = x.reshape(-1, 6)
        return self.initial @ pilot.step5a.np_exp(delta)

    def residual(self, x):
        X = self.poses(x)
        return (pilot.step5a.np_log(self.inv_z @ pilot.step5a.np_inv(X[self.i]) @ X[self.j]) / SCALE).ravel()

    def loss(self, squared_residual):
        return weighted_huber(squared_residual, self.weights)

    def objective(self, x):
        r = self.residual(x)
        abs_r = np.abs(r.reshape(-1, 6))
        huber = np.where(abs_r <= 1., .5 * np.square(abs_r), abs_r - .5)
        return float(np.dot(self.weights, huber.sum(axis=1)))

    def solve(self):
        if not self.used or len(self.ids) == 1:
            return self.initial.copy(), None
        fit = least_squares(self.residual, self.zero, loss=self.loss, **SOLVER)
        return self.poses(fit.x), fit
