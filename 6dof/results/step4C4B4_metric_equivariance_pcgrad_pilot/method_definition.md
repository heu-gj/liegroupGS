# Symmetric Metric–Equivariance PCGrad

The original scalar losses and weights remain unchanged. On the six shared Encoder tensors only, compute `g_m=grad(0.1 L_metric)` and `g_e=grad(L_eq)`. If their dot product is negative, project both using the original gradients: `g_m'=g_m-dot*g_e/(||g_e||²+eps)` and `g_e'=g_e-dot*g_m/(||g_m||²+eps)`. The Encoder receives `g_rec+g_var+g_m'+g_e'`. Decoder, Gauge, and every other parameter receive the original total-loss gradient. Global norm clipping at10 is applied after assignment, followed by exactly one Adam step.

No network, loss value, weight, Pair, order, normalization, exposure, probe, or selection rule changes. Effective rank is auxiliary only.
