"""Post-seal diagnostic only. Exact step-zero full-batch means, before the first Adam update."""

import torch
import pandas as pd
from .common import *
from step14e1.evaluate import _reference, gauges, frozen_renderer, cuda
from src.gs.losses import render_loss, psnr


@torch.no_grad()
def main():
    archive = sealed()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    ids, tracks, gt, query, gt_k, rgb, meta = _reference()
    shared = np.load(H / "E5a.npz")["c2w"]
    q = gauges(gt, shared, shared, tracks)["P2_shared"].inverse().poses(query)
    assert digest(q) == read(W / "scores/S0-F_3000.json")["queries"]["P2_shared"]
    rows = []
    verification = []
    for i in range(6):
        key = f"S{i}"
        state = torch.load(
            W / (key + "_init.pt"), map_location="cuda", weights_only=True
        )
        render = frozen_renderer(dict(gaussians=state))
        with np.load(W / (key + ".npz")) as scene:
            base, k = scene["c2w"], scene["K"]
            np.testing.assert_array_equal(scene["ids"], ids)
        for part, poses, intrinsics in [("train", base, k), ("val", q, gt_k)]:
            c = cuda(poses)
            K = cuda(np.broadcast_to(intrinsics, (len(c), 3, 3)).copy())
            images = cuda(rgb[part]) / 255
            for n, tag in enumerate(meta[part]):
                pred, a = render(c[n : n + 1], K[n : n + 1], 160, 120)
                target = images[n : n + 1]
                loss, _ = render_loss(pred, target, 0.2)
                rows.append(
                    dict(
                        method=key,
                        split=part,
                        **tag,
                        loss=loss.item(),
                        psnr=psnr(pred.clamp(0, 1), target).item(),
                        alpha=a.mean().item(),
                        blank=int(a.max() == 0),
                    )
                )
        for suffix in ("-F", "-J"):
            run = key + suffix
            first = pd.read_csv(R / (run + "_curve.csv")).iloc[0]
            diff = abs(first.loss - rows[-255 + int(first.idx)]["loss"])
            assert diff < 1e-6
            ck = archive["runs"][run]["steps"]["3000"]
            end = torch.load(ck["path"], map_location="cuda", weights_only=True)
            render = frozen_renderer(end)
            ledger = read(W / f"scores/{run}_3000.json")["train"]
            c = end["c2w"]
            K = cuda(k)
            images = cuda(rgb["train"]) / 255
            err = []
            for n in range(len(ids)):
                pred, _ = render(c[n : n + 1], K[n : n + 1], 160, 120)
                v = psnr(pred.clamp(0, 1), images[n : n + 1]).item()
                assert ledger[n]["frame"] == ids[n]
                err.append(abs(v - ledger[n]["psnr"]))
            verification.append(
                dict(
                    run=run,
                    first_loss_diff=diff,
                    train_batch_psnr_mae=np.mean(err),
                    max_train_psnr_diff=max(err),
                )
            )
    d = pd.DataFrame(rows)
    assert np.isfinite(d[["loss", "psnr", "alpha"]]).all().all()
    for col in ["psnr", "loss"]:
        v = d.query("split=='val'").pivot(index="frame", columns="method", values=col)
        np.testing.assert_array_equal(v.S0, v.S4)
    table("step0_checks.csv", verification)
    table("step0_views.csv", rows)
    d.groupby(["method", "split"]).agg(
        views=("frame", "size"),
        loss=("loss", "mean"),
        psnr=("psnr", "mean"),
        alpha=("alpha", "mean"),
        blank=("blank", "sum"),
    ).to_csv(R / "step0.csv")


if __name__ == "__main__":
    main()
