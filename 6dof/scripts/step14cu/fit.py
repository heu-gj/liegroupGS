"""Step14C training loop specialized for the raw U input, including G replay."""

import os, sys, time
from .run import (
    W,
    OUT,
    OLD,
    ARMS,
    V0,
    DEV,
    b,
    source,
    train,
    schedule,
    model,
    losses,
    probe,
    geometry,
    checked,
    read,
    write,
    sha,
    digest,
    torch,
    np,
    pd,
    tensor_sha,
)


def reload(info, d):
    assert sha(info["path"]) == info["sha"]
    ck = torch.load(info["path"], map_location="cpu", weights_only=True)
    assert ck["method"] == info["method"] and ck["steps"] == info["steps"]
    m = model(info["method"], d)
    m.load_state_dict(ck["model"], strict=True)
    assert digest(m.state_dict()) == info["state"]
    return m.eval().requires_grad_(False)


def fit(phase, n, d, x, y, ids):
    key = n + "_" + phase
    protocol = read(OUT / "experiment_protocol.json")
    assert tensor_sha(x) == protocol["train_tensor_sha256"]
    for file, h in protocol["locked"].items():
        assert sha(OUT / file) == h
    path = W / (key + ".pt")
    assert not path.exists()
    m = model(n, d)
    cfg = read(OUT / "model_config.json")[n]
    assert digest(m.state_dict()) == cfg["initial"]
    cal = read(OUT / "gradient_calibration.json")[n]
    opt = torch.optim.Adam(m.parameters(), lr=0.0003)
    torch.cuda.reset_peak_memory_stats()
    rows, pairs = probe(m, x, y, cal, n, 0)
    log = []
    t = time.perf_counter()
    for i, idx in enumerate(ids, 1):
        opt.zero_grad(set_to_none=True)
        terms = losses(m, x[idx], y[idx], cal)
        total = sum(cal["weights"][k] * v for k, v in terms.items())
        total.backward()
        gn = torch.nn.utils.clip_grad_norm_(
            m.parameters(), 1.0, error_if_nonfinite=True
        )
        values = dict(
            total=total.detach(),
            pre=gn,
            post=train._norm(p.grad for p in m.parameters()),
            head=train._norm(p.grad for p in m.head.parameters()),
        )
        for label, keys in [
            ("encoder", ["prior.encoder"]),
            ("transport", ["prior.motion", "prior.gauge"]),
        ]:
            grads = [
                p.grad
                for k, p in m.named_parameters()
                if p.grad is not None and k.startswith(tuple(keys))
            ]
            if grads:
                values[label] = train._norm(grads)
        values.update({k: v.detach() for k, v in terms.items()})
        log.append(torch.stack(list(values.values())))
        opt.step()
        if i in [100, 250, 500, 750, 1000]:
            a, z = probe(m, x, y, cal, n, i)
            rows += a
            pairs += z
            with torch.no_grad():
                pred, delta = m(x)
                assert torch.equal(pred[:, 0], x[:, 0]) and torch.isfinite(delta).all()
                for p in pred.cpu().numpy():
                    checked(p)
                assert (delta[..., 3:].abs() <= 4 * m.units[3:]).all()
            print(key, i, float(total.detach()), flush=True)
    arr = torch.stack(log).cpu().numpy()
    elapsed = time.perf_counter() - t
    assert np.isfinite(arr).all() and (arr[:, 3] > 0).all()
    log = pd.DataFrame(arr, columns=values.keys())
    log.index += 1
    log.to_csv(OUT / (key + ".csv"), index_label="step")
    for r in rows:
        r["clip_fraction"] = (
            float((log.pre.iloc[: r["step"]] > 1).mean()) if r["step"] else 0
        )
    for suffix, records in [("gradient", rows), ("cosine", pairs)]:
        pd.DataFrame(records).to_csv(W / (key + suffix + ".csv"), index=False)
    geo = geometry(m, x)
    eq = train.equivariance(m, x)
    assert eq["passed"] and all(
        geo.get(k, True)
        for k in (
            "finite_anchor_and_limits",
            "jacobian_passed",
            "group_passed",
            "noncollapsed",
        )
    ), (geo, eq)
    assert digest(m.head.state_dict()) != cfg["head"]
    torch.save(
        dict(
            method=n, steps=len(ids), model=m.state_dict(), optimizer=opt.state_dict()
        ),
        path,
    )
    info = dict(
        method=n,
        protocol_sha=sha(OUT / "experiment_protocol.json"),
        input_tensor_sha256=tensor_sha(x),
        order_sha256=tensor_sha(ids),
        full_schedule_file_sha256=protocol["train_order_file_sha256"],
        optimizer=protocol["adam"],
        calibration=cal,
        device=torch.cuda.get_device_name(0),
        steps=len(ids),
        path=str(path),
        sha=sha(path),
        state=digest(m.state_dict()),
        initial=cfg["initial"],
        geo=geo,
        eq=eq,
        seconds=elapsed,
        gpu=os.environ["CUDA_VISIBLE_DEVICES"],
        workers=int(os.environ["WORKERS"]),
        peak_MB=torch.cuda.max_memory_allocated() / 1e6,
        clip_fraction=float((log.pre > 1).mean()),
        passed=True,
    )
    reload(info, d)
    write(W / (key + ".json"), info)


def collect(phase):
    entries = {n: read(W / (n + "_" + phase + ".json")) for n in ARMS}
    assert all(z["passed"] for z in entries.values())
    for name in V0:
        n = name[:4]
        r = read(OLD / (phase + "_metrics.json"))[n]
        entries[n + "-V0"]["historical_hash_match"] = (
            entries[n + "-V0"]["state"] == r["digest"]
        )
        assert entries[name]["historical_hash_match"], name
    if phase == "pilot":
        for n in ARMS:
            a, c = [pd.read_csv(OUT / f"{n}_{k}.csv") for k in ["smoke", "pilot"]]
            assert a.equals(c.head(100)), n
    write(OUT / (phase + "_metrics.json"), entries)
    for tag, key in [
        ("gradient", "gradient_diagnostics"),
        ("cosine", "gradient_cosine"),
    ]:
        pd.concat(
            [pd.read_csv(W / (n + "_" + phase + tag + ".csv")) for n in ARMS]
        ).to_csv(
            OUT / (("smoke_" if phase == "smoke" else "") + key + ".csv"), index=False
        )
    write(
        OUT / "checkpoint_manifest.json",
        {
            p: read(OUT / (p + "_metrics.json"))
            for p in ["smoke", "pilot"]
            if (OUT / (p + "_metrics.json")).exists()
        },
    )


if __name__ == "__main__":
    phase, index = sys.argv[1:]
    assert phase in ["smoke", "pilot"]
    if index == "collect":
        collect(phase)
    else:
        if phase == "pilot":
            smoke = read(OUT / "smoke_metrics.json")
            assert set(smoke) == set(ARMS) and all(
                e["passed"] and e["steps"] == 100 for e in smoke.values()
            )
        _, gt, d = b.data()
        x = train.tensor(source("TRAIN"), DEV)
        y = train.tensor(gt, DEV)
        ids = schedule()[: 100 if phase == "smoke" else 1000]
        # Spread expensive explicit-action models evenly across workers.
        order = sorted(ARMS, key=lambda n: (n[2] != "D", n))
        for n in order[int(index) :: int(os.environ["WORKERS"])]:
            if not (W / (n + "_" + phase + ".json")).exists():
                fit(phase, n, d, x, y, ids)
