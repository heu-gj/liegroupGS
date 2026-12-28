"""Post-seal check for TRAIN views that supplied no camera gradient. Never fit."""

import numpy as np
import pandas as pd
import torch
from .common import W, OUT, RUNS
from .collect import sealed
from .score import cuda, gaussian, render_gaussians, psnr, ssim


@torch.no_grad()
def main():
    frozen = sealed()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    x = np.load(W / "scene.npz")
    v = np.load(W / "vision.npz")
    rgb = cuda(x["rgb"]) / 255
    k = cuda(x["K"])
    d = pd.read_csv(OUT / "training_curves.csv")
    rows = []
    for m in RUNS:
        state = torch.load(
            frozen["runs"][m]["path"], map_location="cuda", weights_only=True
        )
        g = gaussian(state["gaussians"]).eval().requires_grad_(False).values()
        log = d[(d.method == m) & d.pose_enabled]
        sub = log[(log.pose_grad_t == 0) & (log.pose_grad_r == 0)]
        for i, idx in enumerate(x["ids"]):
            pred, a, _ = render_gaussians(g, state["c2w"][i], k[i], 160, 120)
            pred = pred.clamp(0, 1)
            row = dict(
                method=m,
                index=i,
                frame=idx,
                trajectory=v["names"][i // 15],
                steps=int((log.idx == i).sum()),
                zero_grad_steps=int((sub.idx == i).sum()),
                alpha_mean=float(a.mean()),
                nonempty=bool(a.max() > 0),
                psnr=float(psnr(pred, rgb[i : i + 1])),
                ssim=float(ssim(pred, rgb[i : i + 1])),
            )
            rows.append(row)
    df = pd.DataFrame(rows)
    assert len(df) == 3360 and df.notna().all().all()
    df.to_csv(OUT / "train_view_diagnostics.csv", index=False)
    print(
        df[(df.index % 210 != 0) & ((df.zero_grad_steps > 0) | ~df.nonempty)].to_string(
            index=False
        )
    )
    print(
        df.groupby("method")[["alpha_mean", "psnr", "ssim", "nonempty"]].mean().round(4)
    )


if __name__ == "__main__":
    main()
