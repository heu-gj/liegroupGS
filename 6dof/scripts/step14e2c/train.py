"""Full-batch independent Adam per track split. The batch axis vectorizes separate models."""

import sys, os, json, time
from .objective import *
from .data import get_data
from .network import length


def identity():
    return {
        f: sha(Path(__file__).parent / f)
        for f in ("network.py", "objective.py", "train.py", "plan.py", "data.py")
    }


def named(phase):
    return dict(
        smoke=list(CONFIG),
        pilot=MAIN,
        oof=OOF,
        mix=["M1", "M2", "M3"],
        full=list(CONFIG),
    )[phase]


def steps(phase, m):
    return (
        [100]
        if phase == "smoke"
        else (
            [100, 300, 600, 1000, 3000]
            if phase == "oof" and m in ("F2", "F3")
            else [1000]
        )
    )


def directory(phase, m):
    return W / phase / m


def grad_info(model, obj, prep, fs, step):
    d, g = model(prep)
    total, terms, lags = obj.components(d)
    params = [p for p in model.parameters() if p.requires_grad]

    def grad(val):
        parts = torch.autograd.grad(
            val.sum(), params, retain_graph=True, allow_unused=True
        )
        return torch.cat(
            [
                (v if v is not None else torch.zeros_like(p)).flatten(1)
                for p, v in zip(params, parts)
            ],
            -1,
        )

    gt = grad(total)
    rows = []
    for keys, values, weights in [
        (TERMS, terms, obj.lamb),
        (["k" + str(k) for k in LAGS], lags, obj.mass * obj.lamb[1]),
    ]:
        for i, term in enumerate(keys):
            v = grad(values[:, i])
            alpha = float(weights[i])
            norm = v.norm(dim=1)
            cos = torch.nn.functional.cosine_similarity(gt, v)
            for j, f in enumerate(fs):
                rows.append(
                    dict(
                        fold=int(f),
                        step=step,
                        term=term,
                        loss=float(values[j, i].detach()),
                        weight=alpha,
                        weighted_loss=float(values[j, i].detach()) * alpha,
                        raw_norm=float(norm[j]),
                        norm=alpha * float(norm[j]),
                        cosine=float(cos[j]),
                        total_grad=float(gt[j].norm()),
                    )
                )
    return rows


def fit(phase, m, data):
    out = directory(phase, m)
    out.mkdir(parents=True, exist_ok=True)
    done = out / "record.json"
    if done.exists():
        q = read(done)
        assert q["scripts"] == identity() and q["data"] == sha(R / "data.json")
        for file in [q["curve"], *q["checkpoints"]]:
            assert sha(file["path"]) == file["sha256"]
        return
    # Never merge partial attempts. Every training process starts with brand new state.
    assert m in named(phase)
    group = "pilot" if phase == "smoke" else phase
    fs = [0] if phase == "smoke" else np.unique(folds(group)).tolist()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(401)
    model, obj, hold = assemble(data, group, m, fs)
    prep = model.prepare(obj.x, obj.vis)
    ps = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(ps, lr=0.001, capturable=True, fused=True)
    with torch.no_grad():
        d, g = model(prep)
        assert not d.any() and g.min() > 0 and g.max() <= 1
        gate0 = float(g.mean())
    save = steps(phase, m)
    n = save[-1]
    curve = torch.empty(n, len(fs), 15, device="cuda")
    records = []
    grads = []

    def update():
        opt.zero_grad(set_to_none=True)
        delta, gate = model(prep)
        total, terms, lags = obj.components(delta)
        total.sum().backward()
        # Sum across independent models, each derivative belongs to its own slice.
        grad = (
            torch.stack([p.grad.flatten(1).square().sum(-1) for p in ps], 1)
            .sum(1)
            .sqrt()
        )
        opt.step()
        return torch.cat(
            [total[:, None], terms, lags, grad[:, None], gate.mean((1, 2, 3))[:, None]],
            1,
        ).detach()

    torch.cuda.synchronize()
    train_s = 0
    t = time.perf_counter()
    for k in range(1, n + 1):
        if k <= 4:
            values = update()
            if k == 4:
                assert all(p.grad.flatten(1).norm(dim=1).min() > 0 for p in ps)
        else:
            if k == 5:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    values = update()
            graph.replay()
        curve[k - 1].copy_(values)
        if k not in save:
            continue
        torch.cuda.synchronize()
        train_s += time.perf_counter() - t
        assert all(int(opt.state[p]["step"].item()) == k for p in ps)
        assert torch.isfinite(curve[:k]).all() and all(
            p.isfinite().all() for p in model.parameters()
        )
        if phase == "full" or (
            phase == "pilot" and m in ["A4", "E1", "E2", "E3", "E5", "F3"]
        ):
            grads.extend(grad_info(model, obj, prep, fs, k))
        with torch.no_grad():
            delta, gate = model(prep)
            corrected = compose_delta(obj.x, delta)
            assert (gate >= 0).all() and (gate <= 1).all()
            assert torch.equal(obj.x[:, :, 0], corrected[:, :, 0])
            assert (torch.linalg.det(corrected[..., :3, :3]) - 1).abs().max() < 1e-5
            if CONFIG[m]["task"] == "rot":
                assert torch.equal(corrected[..., :3, 3], obj.x[..., :3, 3])
            if CONFIG[m]["task"] == "trans":
                assert torch.equal(corrected[..., :3, :3], obj.x[..., :3, :3])
        path = out / f"{k}.pt"
        tmp = path.with_suffix(".tmp")
        torch.save(
            dict(
                phase=phase,
                method=m,
                step=k,
                folds=fs,
                state={
                    name: p.detach().cpu() for name, p in model.state_dict().items()
                },
                config=CONFIG[m],
            ),
            tmp,
        )
        tmp.replace(path)
        records.append(dict(**artifact(path), step=k, train_s=train_s))
        t = time.perf_counter()
    arr = curve.cpu().numpy()
    np.save(out / "curve.npy", arr)
    rec = dict(
        phase=phase,
        method=m,
        steps=n,
        folds=fs,
        held=[q.tolist() for q in hold],
        counts=model.counts(),
        gate_init=gate0,
        train_s=train_s,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        device=os.environ["CUDA_VISIBLE_DEVICES"],
        caps=model.cap.flatten(1).cpu().tolist(),
        normalization=obj.norms.cpu().tolist(),
        scripts=identity(),
        data=sha(R / "data.json"),
        curve=artifact(out / "curve.npy"),
        checkpoints=records,
        gradients=grads,
    )
    write(done, rec)
    print(
        phase,
        m,
        len(fs),
        n,
        round(train_s, 2),
        round(float(arr[-1, :, 0].mean()), 5),
        flush=True,
    )
    del graph


def main(phase, subset):
    assert not (R / "prediction_seal.json").exists()
    assert "A100" in torch.cuda.get_device_name()
    assert read(R / "plan.json")["config"] == json.loads(json.dumps(CONFIG))
    assert sha(R / "plan.json") == read(R / "data.json")["plan"]
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    data = get_data()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for m in subset:
            fit(phase, m, data)
            torch.cuda.synchronize()


if __name__ == "__main__":
    phase = sys.argv[1]
    if sys.argv[2].startswith("shard"):
        _, offset, count = sys.argv[2].split("-")
        names = globals()[sys.argv[3]] if len(sys.argv) > 3 else named(phase)
        subset = names[int(offset) :: int(count)]
    else:
        subset = sys.argv[2:]
    main(phase, subset)
