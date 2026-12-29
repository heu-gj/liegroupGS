"""Frozen deployment API. No reference or dataset imports."""

import hashlib
from pathlib import Path
import numpy as np
import torch
from .network import Adaptive, prior


def load(path, sha256, device="cuda", fold=None):
    buf = Path(path).read_bytes()
    if hashlib.sha256(buf).hexdigest() != sha256:
        raise ValueError("Unexpected checkpoint")
    import io

    ck = torch.load(io.BytesIO(buf), weights_only=True, map_location="cpu")
    fs = ck["folds"]
    if fold is None and fs != [-1]:
        raise ValueError("Specify a held fold when reading a non-FULL archive")
    idx = (
        slice(None)
        if fold == "all"
        else slice(
            fs.index(-1 if fold is None else fold),
            fs.index(-1 if fold is None else fold) + 1,
        )
    )
    cfg = ck["config"]
    raw = ck["state"]
    model = Adaptive(cfg, len(fs[idx]), prior(), raw["cap"][idx].clone())
    params = {"cap", *(name for name, w in model.named_parameters() if w.requires_grad)}
    model.load_state_dict(
        {k: (v[idx] if k in params else v) for k, v in raw.items()}, strict=True
    )
    return model.to(device).requires_grad_(False).eval()


@torch.no_grad()
def refine(model, c2w, visual=None):
    """One exported model. 15-frame C2W paths in the same visual gauge as the depth."""
    if model.b != 1:
        raise ValueError("Expected a single fold or FULL model")
    device = model.cap.device
    x = torch.as_tensor(c2w, device=device, dtype=torch.float64)
    if x.ndim != 4 or x.shape[1:] != (15, 4, 4) or not x.isfinite().all():
        raise ValueError("Expected finite [tracks,15,4,4]")
    if visual is None:
        if model.cfg["gate"] == 3:
            raise ValueError("Visual gate inputs required")
        visual = np.zeros((len(x), 15, 8))
    v = torch.as_tensor(visual, device=device, dtype=torch.float32)
    if v.shape != (len(x), 15, 8) or not v.isfinite().all():
        raise ValueError("Expected eight visual features per frame")
    out, delta, g = model.output(x[None], v[None])
    if not torch.equal(out[0, :, 0], x[:, 0]) or not out.isfinite().all():
        raise ValueError("Invalid predictions")
    return tuple(t[0].cpu().numpy() for t in (out, delta, g))
