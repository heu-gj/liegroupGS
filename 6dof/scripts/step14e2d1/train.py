"""Four locked pose-only arms. Smoke has its own fresh initialization and files."""

import time, sys, os
from .objective import *
from .model import load
from step14a.metrics import errors


def batches(split, n):
    rng = np.random.default_rng(401)
    if split == "A":
        return np.tile(np.arange(14), (n, 1))
    return np.concatenate(
        [
            np.column_stack(
                [
                    rng.permutation(14).reshape(2, 7),
                    14 + rng.permutation(14).reshape(2, 7),
                ]
            )
            for _ in range(n // 2)
        ]
    )


def row_state():
    return {
        k: sha(S / k)
        for k in ("model.py", "objective.py", "common.py", "check.py", "train.py")
    }


def ready(stage):
    assert stage in ["smoke", "pilot"]
    assert not (R / "frozen.json").exists()
    assert "A100" in torch.cuda.get_device_name()
    assert read(R / "plan.json")["protocol"] == sha(R / "protocol.md")
    assert read(R / "sources.json")["plan"] == sha(R / "plan.json")
    checked(read(R / "sources.json")["train"])
    assert sha(R / "sources.json") == read(R / "data.json")["sources"]
    numerical = read(R / "numerical.json")
    assert numerical["data_sha"] == sha(R / "data.json")
    for key, h in numerical["scripts"].items():
        assert sha(S / key) == h
    if stage == "pilot":
        smoke = read(R / "smoke.json")
        assert (
            smoke["passed"]
            and smoke["scripts"] == row_state()
            and set(smoke["models"]) == set(MODELS)
        )
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(401)


@torch.no_grad()
def sample(net, method, step, split, inputs):
    result = dict(method=method, step=step)
    for part, domains in [("train", split), ("dev", "Dev")]:
        feat, obj = inputs[part]
        delta = net.residual(feat)
        result[part + "_loss"] = float(obj(delta)[0])
        arrays = []
        radii = []
        offset = 0
        for name in (["Dev"] if domains == "Dev" else list(domains)):
            p, g = data(name)
            m = mapping(read(R / "data.json")["maps"][name])
            c = torch.tensor(p, device="cuda").reshape(-1, 15, 4, 4)
            y, d = net(c)
            torch.testing.assert_close(
                d, delta[offset : offset + len(c)], rtol=1e-4, atol=1e-6
            )
            offset += len(c)
            assert torch.equal(y[:, 0], c[:, 0])
            if step == 0:
                assert torch.equal(y, c)
            rotation = y[..., :3, :3]
            assert (
                torch.isfinite(y).all()
                and (torch.linalg.det(rotation) - 1).abs().max() < 1e-5
            )

            def rad(a):
                return (
                    (a[..., :3, 3] - a[:, :1, :3, 3]).square().sum(-1).mean(-1).sqrt()
                )

            radii.extend((rad(y) / rad(c)).cpu().tolist())
            t, r = errors(g, m.poses(y.reshape(-1, 4, 4).cpu().numpy()))
            arrays.append(np.c_[1000 * t, r])
        e = np.sqrt((np.concatenate(arrays) ** 2).mean(0))
        result.update(
            {
                part + "_mm": e[0],
                part + "_deg": e[1],
                part + "_radius": np.median(radii),
                part + "_radius_min": min(radii),
                part + "_radius_max": max(radii),
                part + "_max_rho": float(delta[..., :3].norm(dim=-1).max()),
                part
                + "_max_deg": float(delta[..., 3:].norm(dim=-1).max() * 180 / np.pi),
            }
        )
        assert np.isfinite(radii).all() and np.median(radii) <= 1.25, result
    return result


def one(stage, method):
    kind, split = MODELS[method]
    out = W / stage / method
    out.mkdir(exist_ok=True, parents=True)
    receipt = out / "receipt.json"
    if receipt.exists():
        doc = read(receipt)
        assert doc["scripts"] == row_state() and doc["numerical"] == sha(
            R / "numerical.json"
        )
        for ck in doc["checkpoints"]:
            checked(ck)
        return doc
    n = 100 if stage == "smoke" else 1000
    stream = batches(split, n)
    if split == "AB":
        assert (np.sort(stream.reshape(-1, 28), 1) == np.arange(28)).all()
    torch.cuda.reset_peak_memory_stats()
    net = build(kind == "DeepLie")
    initial = digest(
        torch.cat([p.detach().flatten() for p in net.head.parameters()]).cpu().numpy()
    )
    assert initial == read(R / "numerical.json")["same_init"][method]
    inputs = {"train": prepare(net, split), "dev": prepare(net, "Dev")}
    feat, obj = inputs["train"]
    params = list(net.head.parameters())
    assert sum(p.numel() for p in params) == 24070 and not any(
        p.requires_grad for p in net.encoder.parameters()
    )
    opt = torch.optim.Adam(params, lr=0.001)
    order = torch.as_tensor(stream, dtype=torch.long, device="cuda")
    ckpt = []
    curves = []
    trend = []

    def record(k):
        trend.append(sample(net, method, k, split, inputs))
        file = out / f"{k}.pt"
        with file.open("xb") as f:
            torch.save(
                dict(
                    state=net.state_dict(),
                    lie=net.lie,
                    step=k,
                    method=method,
                    stage=stage,
                ),
                f,
            )
        info = artifact(file)
        probe = load(file, info["sha256"])
        with torch.no_grad():
            torch.testing.assert_close(
                probe.residual(feat), net.residual(feat), rtol=0, atol=0
            )
        ckpt.append(dict(step=k, **info))
        print(
            stage,
            method,
            k,
            round(trend[-1]["train_mm"], 2),
            round(trend[-1]["dev_mm"], 2),
            flush=True,
        )

    record(0)
    t0 = time.perf_counter()
    for k in range(1, n + 1):
        opt.zero_grad(set_to_none=True)
        idx = order[k - 1]
        d = net.residual(feat[idx])
        values = obj(d, idx)
        values[0].backward()
        grad = torch.stack([a.grad.norm() for a in params])
        log = torch.cat([values.detach(), grad.norm().view(1)]).cpu().numpy()
        assert np.isfinite(log).all() and log[-1] > 0 and log[0] >= 0
        if k == 2:
            assert (grad > 0).all()
        opt.step()
        curves.append(
            dict(
                method=method,
                step=k,
                train_loss=log[0].item(),
                pose=log[1].item(),
                motion=log[2].item(),
                identity=log[3].item(),
                grad=log[4].item(),
            )
        )
        if k in STEPS:
            record(k)
    assert all(int(opt.state[p]["step"]) == n for p in params)
    item = dict(
        method=method,
        stage=stage,
        split=split,
        steps=n,
        batch=14,
        batch_sha=digest(stream),
        initial=initial,
        scripts=row_state(),
        numerical=sha(R / "numerical.json"),
        checkpoints=ckpt,
        trend=trend,
        curves=curves,
        trainable=24070,
        frozen=6032,
        seconds_including_monitor=time.perf_counter() - t0,
        peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
        gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
        device=torch.cuda.get_device_name(),
    )
    write(receipt, item)
    return item


def main(stage):
    ready(stage)
    items = {k: one(stage, k) for k in MODELS}
    for a, b in [("R1", "R2"), ("R3", "R4")]:
        assert (
            items[a]["batch_sha"] == items[b]["batch_sha"]
            and items[a]["initial"] == items[b]["initial"]
        )
    prefix = "smoke_" if stage == "smoke" else ""
    for field in ["curves", "trend"]:
        table(
            prefix + field + ".csv",
            [row for m in items.values() for row in m.pop(field)],
        )
    write(
        R / (stage + ".json"),
        dict(
            stage=stage,
            passed=True,
            scripts=row_state(),
            models=items,
            curves=sha(R / (prefix + "curves.csv")),
            trend=sha(R / (prefix + "trend.csv")),
        ),
    )


if __name__ == "__main__":
    main(sys.argv[1])
