"""C3-M's TRAIN-only calibration and multi-step loss."""
from .shared import np, require, torch


def motion_terms(core, model, seq):
    start, target = model(seq[:, 0]), model(seq[:, -1])
    prediction = core.transport(model, start, core.left_steps(seq))
    return (prediction - target).square().sum(), (target - start).square().sum()


class MotionConsistency:
    def __init__(self, core, protocol, weight):
        self.core = core
        self.method = protocol["method"]
        self.epsilon = protocol["epsilon"]
        self.horizons = protocol["horizons"]
        self.weight = weight
        self.columns = ("c2_loss", *(f"mc_k{k}" for k in self.horizons), "mc_unweighted", "mc_weighted")

    def __call__(self, model, extra):
        ratios = {}
        for k in self.horizons:
            residual, displacement = motion_terms(self.core, model, extra[k])
            ratios[f"mc_k{k}"] = residual / (displacement + self.epsilon)
        mean = torch.stack(tuple(ratios.values())).mean()
        return self.weight * mean, {**ratios, "mc_unweighted": mean, "mc_weighted": self.weight * mean}

    def protocol(self):
        return {"method": self.method, "horizons": self.horizons,
                "eps": self.epsilon, "lambda_MC": self.weight}


def gradient_norm(loss, parameters):
    grads = torch.autograd.grad(loss, parameters, allow_unused=True)
    return float(torch.stack([g.square().sum() for g in grads if g is not None]).sum().sqrt())


def calibrate(history, protocol, prepared_cells):
    motion = MotionConsistency(history.core, protocol, 1.0)
    rows = []
    for scene, seed, model, batches in prepared_cells:
        parameters = tuple(model.parameters())
        for step in protocol["calibration_steps"]:
            batch, extra = batches[step - 1]
            base, _, _, _ = history.run.losses(model, "C1", batch, extra, history.params)
            mc, _ = motion(model, extra)
            base_norm, mc_norm = gradient_norm(base, parameters), gradient_norm(mc, parameters)
            require(np.isfinite([base_norm, mc_norm]).all() and base_norm > 0 and mc_norm > 0,
                    "Nonfinite or zero calibration gradient")
            with torch.no_grad():
                displacements = {
                    f"k{k}_displacement_sq_sum": float(
                        (model(extra[k][:, -1]) - model(extra[k][:, 0])).square().sum()
                    ) for k in motion.horizons
                }
            require(all(np.isfinite(value) and value > motion.epsilon
                        for value in displacements.values()), "Invalid calibration displacement")
            row = {"scene": scene, "seed": seed, "step": step,
                   "c2_gradient_l2": base_norm, "mc_gradient_l2": mc_norm,
                   "unweighted_gradient_ratio": mc_norm / base_norm, **displacements}
            rows.append(row)
    median = float(np.median([row["unweighted_gradient_ratio"] for row in rows]))
    low, high = protocol["gradient_target"]
    candidates = {str(weight): weight * median for weight in protocol["candidates"]}
    midpoint = (low + high) / 2
    eligible = [weight for weight in protocol["candidates"] if low <= weight * median <= high]
    weight = min(eligible, key=lambda w: abs(w * median - midpoint)) if eligible else None
    if weight is None:
        weight = protocol["approved_lambda_MC"]
    require(low <= weight * median <= high, "Selected weight falls outside the calibration target")
    for row in rows:
        row["weighted_gradient_ratio"] = weight * row["unweighted_gradient_ratio"]
    return rows, {
        "lambda_MC": weight, "candidate_median_gradient_ratios": candidates,
        "unweighted_median_gradient_ratio": median,
        "selected_median_gradient_ratio": None if weight is None else weight * median,
        "candidate_meets_target": bool(eligible), "used_approved_weight": not eligible,
        "selection": "Median over fixed TRAIN batches at frozen initialization. The approved 0.00006 is used when the three candidates miss the target.",
        "validation_used": False,
    }
