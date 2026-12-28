"""E5-c/d/e. gsplat 1.4.0 gradient-based duplication, splitting, pruning and progressive SH.

The fitter calls pre() before loss.backward(); call post() after optimizer.step() so
replacing tensors during densification does not discard the current Adam update.
"""
import math

import gsplat
import torch
from torch import nn


C0 = 0.28209479177387814
MAX_COUNT = 500_000
FIRST = 500
LAST = 2500
INTERVAL = 100
RESET = 1500
SH_INTERVAL = 750


def degree(step):
    return min(3, int(step) // SH_INTERVAL)


def position_lr(start, step):
    """Match Step14D through step 3000, then decay exponentially to 1% at 10000."""
    progress = min(1.0, max(0.0, (step - 3000) / 7000.0))
    return start * 0.01**progress


def restore_values(state, step):
    """Rasterizable tensors for a live ParameterDict or loadable frozen endpoint."""
    if "sh0" in state:
        colors = torch.cat((state["sh0"], state["sh_rest"]), dim=1)
        sh_degree = degree(step)
    else:
        colors = state["rgb_logit"].sigmoid()
        sh_degree = None
    return dict(means=state["means"], scales=state["scales"].clamp(-8, -1).exp(),
                quats=nn.functional.normalize(state["quats"], dim=-1, eps=1e-8),
                opacities=state["opacities"].sigmoid(), colors=colors, sh_degree=sh_degree)


class _AdamSet(dict):
    """gsplat requires a one-parameter optimizer per named group to resize Adam state."""

    def zero_grad(self, set_to_none=True):
        for optimizer in self.values():
            optimizer.zero_grad(set_to_none=set_to_none)

    def step(self):
        for optimizer in self.values():
            optimizer.step()

    @property
    def param_groups(self):
        return [optimizer.param_groups[0] for optimizer in self.values()]


class _RecordedStrategy(gsplat.DefaultStrategy):
    """Keep the gsplat rule, limiting additions only on steps that would exceed the cap."""

    max_count = MAX_COUNT

    @torch.no_grad()
    def _grow_gs(self, params, optimizers, state, step):
        count = len(params["means"])
        room = self.max_count - count
        grads = state["grad2d"] / state["count"].clamp_min(1)
        if not torch.isfinite(grads).all():
            raise FloatingPointError("Nonfinite projected gradient")
        candidates = int((grads > self.grow_grad2d).sum().item())
        if candidates > room:
            # A split replaces one parent with two children. Both growth operations cost +1.
            order = torch.argsort(grads, descending=True, stable=True)
            state["grad2d"][order[room:]] = 0
        cloned, split = super()._grow_gs(params, optimizers, state, step)
        self.growth = dict(step=step, before=count, candidates=candidates, duplicated=cloned,
                           split=split, cap_skipped=max(0, candidates - room))
        return cloned, split


class Adaptive(nn.Module):
    """Train a GaussianModel snapshot with standard gsplat 3DGS density control."""

    def __init__(self, model, cfg, extent, sh):
        super().__init__()
        if gsplat.__version__ != "1.4.0":
            raise RuntimeError("Step14E-1 uses gsplat 1.4.0 strategy and parameter conventions")
        if not math.isfinite(float(extent)) or float(extent) <= 0:
            raise ValueError("Scene extent must be a finite positive TRAIN camera radius")
        if not 0 < len(model.xyz) <= MAX_COUNT:
            raise ValueError("Invalid seed count")
        self.sh = bool(sh)
        self.extent = float(extent)
        self.xyz_lr = cfg["xyz_lr"]
        params = dict(means=model.xyz, scales=model.log_scale, quats=model.quaternion, opacities=model.opacity_logit)
        rates = dict(means=self.xyz_lr, scales=cfg["scale_lr"], quats=cfg["rotation_lr"],
                     opacities=cfg["opacity_lr"])
        if sh:
            rgb = model.color.detach().sigmoid()
            params["sh0"] = nn.Parameter(((rgb - 0.5) / C0).unsqueeze(1))
            params["sh_rest"] = nn.Parameter(rgb.new_zeros(len(rgb), 15, 3))
            rates.update(sh0=cfg["color_lr"], sh_rest=cfg["color_lr"] / 20)
        else:
            params["rgb_logit"] = model.color
            rates.update(rgb_logit=cfg["color_lr"])
        self.params = nn.ParameterDict(params)
        self.optimizer = _AdamSet((name, torch.optim.Adam([self.params[name]], lr=lr)) for name, lr in rates.items())
        # In gsplat 1.4.0 the iteration comparisons on both ends are strict.
        self.strategy = _RecordedStrategy(refine_start_iter=FIRST - 1, refine_stop_iter=LAST + 1,
                                          refine_every=INTERVAL, reset_every=RESET, prune_opa=0.005,
                                          grow_grad2d=2e-4, grow_scale3d=0.01, prune_scale3d=0.1)
        self.strategy.check_sanity(self.params, self.optimizer)
        self.stats = self.strategy.initialize_state(scene_scale=self.extent)
        self.events = []

    @property
    def xyz(self):
        return self.params["means"]

    def values(self, step):
        return restore_values(self.params, step)

    def pre(self, step, meta):
        self.optimizer["means"].param_groups[0]["lr"] = position_lr(self.xyz_lr, step)
        if step <= LAST:
            self.strategy.step_pre_backward(self.params, self.optimizer, self.stats, step, meta)

    @torch.no_grad()
    def post(self, step, meta):
        if step > LAST:
            return
        self.strategy.step_post_backward(self.params, self.optimizer, self.stats, step, meta, packed=False)
        if step >= FIRST and step % INTERVAL == 0:
            event = self.strategy.growth
            after = len(self.xyz)
            pruned = event["before"] + event["duplicated"] + event["split"] - after
            if not 0 < after <= self.strategy.max_count or pruned < 0:
                raise RuntimeError(f"Invalid density event {event}, remaining {after}")
            self.events.append(dict(**event, after=after, pruned=pruned, opacity_reset=(step == RESET),
                                    sh_degree=degree(step) if self.sh else None))
            self.strategy.check_sanity(self.params, self.optimizer)
            for name, p in self.params.items():
                if p is not self.optimizer[name].param_groups[0]["params"][0] or len(p) != after:
                    raise RuntimeError(f"Stale optimizer binding for {name}")

    def state(self):
        """Detached CPU checkpoint for evaluation. Keys identify the appearance representation."""
        return {k: p.detach().to("cpu", copy=True).contiguous() for k, p in self.params.items()}
