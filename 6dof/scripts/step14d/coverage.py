"""Audit background-only queries and replay both sets of frozen cameras for illustrations."""

import numpy as np
import pandas as pd
import torch
from .common import W, OUT, read, write, table, RUNS, sha
from .collect import sealed
from .score import capture, cuda, gaussian, render_gaussians, psnr
from .plots import ContactSheet, STYLE, save, plt
from .initialize import artifact


@torch.no_grad()
def main():
    frozen = sealed()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    _, query, K, rgb, rows = capture()
    meta = read(OUT / "score_audit.json")
    assert meta["seal_sha256"] == sha(OUT / "frozen_manifest.json")
    real = np.load(W / "renders.npz")
    np.testing.assert_array_equal(real["GT"], rgb)
    diagnostics = []
    frames = []
    panel = {}
    fig, axes = plt.subplots(2, 1, figsize=(7.12, 6.3), layout="constrained")
    for j, path in enumerate(["per_view_nvs", "sensitivity_views"]):
        mode = ["Primary", "TRAIN reference"][j]
        x = pd.read_csv(OUT / (path + ".csv"))
        values = []
        for method in RUNS:
            chunk = x[x.method == method].sort_values("index")
            alpha = chunk.alpha_mean.to_numpy()
            assert len(alpha) == len(rgb)
            values.append(alpha)
            p = torch.load(
                frozen["runs"][method]["path"], map_location="cuda", weights_only=True
            )
            g = gaussian(p["gaussians"]).eval().requires_grad_(False).values()
            q = query.copy()
            q[:, :3, 3] *= meta["sensitivity_units_per_m"][method[2]] if j else 1.0
            out = []
            diff = []
            for i, row in enumerate(chunk.itertuples()):
                image, a, _ = render_gaussians(g, cuda(q[i]), cuda(K), 160, 120)
                pred = image.clamp(0, 1)
                err = abs(float(psnr(pred, cuda(rgb[i : i + 1]))) - row.psnr)
                diff.append(err)
                np.testing.assert_allclose(float(a.mean()), row.alpha_mean, atol=1e-6)
                if j == 0:
                    np.testing.assert_allclose(
                        pred[0].cpu().numpy(), real[method][i], atol=1e-6
                    )
                zero = bool(a.max() == 0)
                assert zero == (alpha[i] == 0)
                frames.append(
                    dict(
                        mode=mode,
                        method=method,
                        **rows[i],
                        alpha_mean=alpha[i],
                        empty=zero,
                        low_alpha=alpha[i] < 0.1,
                        psnr_replay_abs=err,
                    )
                )
                out.append(pred[0].cpu().numpy())
            assert max(diff) < 1e-4
            diagnostics.append(
                dict(
                    mode=mode,
                    method=method,
                    finite=len(out),
                    nonempty=int((alpha > 0).sum()),
                    background_only=int((alpha == 0).sum()),
                    mean_alpha=float(alpha.mean()),
                    alpha_below_0p1=int((alpha < 0.1).sum()),
                    replay_psnr_max_abs=max(diff),
                )
            )
            if method in ["J-A0", "J-A3", "J-B0", "J-B3"]:
                panel[j, method] = np.array(out)
        ax = axes[j]
        im = ax.imshow(
            values,
            cmap="viridis",
            vmin=0,
            vmax=1,
            aspect="auto",
            interpolation="nearest",
        )
        ax.set_yticks(range(16), RUNS, fontsize=6.6)
        ax.set_xticks([7, 22, 37], [rows[i]["trajectory"] for i in [7, 22, 37]])
        for pos in [14.5, 29.5]:
            ax.axvline(pos, color="white", lw=1.0)
        ax.axhline(7.5, color="white", lw=0.8)
        ax.set_title(mode, fontsize=8.5)
    fig.colorbar(im, ax=axes, label="Mean accumulated opacity", shrink=0.8)
    save(
        fig,
        "23_query_coverage",
        "Coverage of all 45 known-camera queries",
        "A unit scale is diagnostic. The TRAIN baseline changes only the query translations. All views are scored.",
    )
    table("render_coverage.csv", diagnostics)
    table("render_ledger.csv", frames)
    sheet = ContactSheet(6)
    ids = ["J-A0", "J-A3", "J-B0", "J-B3"]
    for n, i in enumerate([7, 22, 37]):
        for j in range(2):
            frames = [rgb[i]] + [panel[j, m][i] for m in ids]
            sheet.row(
                n * 2 + j,
                ["Primary", "TRAIN ref."][j],
                ["Reference"] + ids,
                frames,
                [f"#{rows[i]['frame']}"]
                + [
                    f"{-10*np.log10(np.mean((rgb[i]-v)**2)):.2f} dB" for v in frames[1:]
                ],
            )
    sheet.export(
        "24_query_scale_examples",
        "Joint endpoints at two query scales   /   same three middle views",
        "TRAIN reference uses only the predetermined first TRAIN trajectory. No query is optimized.",
    )
    write(
        OUT / "replay_audit.json",
        dict(
            gate=sha(OUT / "frozen_manifest.json"),
            views=1440,
            posthoc="alpha<0.1 only flags low coverage, no filtering",
            max_psnr_difference=max(q["replay_psnr_max_abs"] for q in diagnostics),
            registration_cache=artifact(W / "sift_train.npz"),
        ),
    )


if __name__ == "__main__":
    with plt.rc_context(STYLE):
        main()
