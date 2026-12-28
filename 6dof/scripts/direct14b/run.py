"""Step14B. Execute prepare, smoke workers, collect, pilot workers, collect, freeze, then score."""

from pathlib import Path
import hashlib, sys, time, subprocess, platform, copy
import numpy as np
import torch
from step14a import assets, train
from step14a.assets import CELL, sha, read, write, digest
from step14a.metrics import relative, checked
from step14as import cache
from step14as.run import save_csv
from step14b import ROOT, OLD, PREVIOUS, verify_archive
from step14b.run import find_run, inputs
from step14b.paired import _gradient_vector, _cosine, _set_single_span
from .model import Direct, ARMS, geometry, HORIZONS, so3_log

NAME = "step14B_direct_vggt_deeplie_v1"
OUT, WORK, FIG = [ROOT / k / NAME for k in ("results", "outputs", "figures")]
HOME = ROOT.parent.parent
CK = (
    HOME
    / "LiePoseGS-step12a/6dof/outputs"
    / assets.D1_NAME
    / "formal"
    / CELL
    / "D1_step8000.pt"
)
STRESS = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
DEV = "cuda"
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False


def data():
    entry, record = assets.history(ROOT)
    gt = assets.labels(Path(entry["root"]), entry, "train")
    return entry, gt, assets.load_d1(CK, record, gt)


def raw(folder, s, manifest):
    f = folder / f"{s}_B0.npz"
    assert sha(f) == manifest[f.name]
    with np.load(f) as z:
        return {k: checked(z[k]) for k in sorted(z.files)}


def prepare():
    verify_archive()
    entry, gt, d1 = data()
    old = read(OLD / "pilot_metrics.json")
    manifest = read(OLD / "frozen_pose_manifest.json")
    prev = find_run(
        HOME / "LiePoseGS-step14as/6dof/outputs" / PREVIOUS / "runs", None, manifest
    )
    cache_root = HOME / "LiePoseGS-step14a/6dof/outputs" / assets.NAME / "vggt"
    weight = Path.home() / ".cache/vggt/model.pt"
    env = dict(
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        numpy=np.__version__,
        python=platform.python_version(),
        gpu=subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.free,driver_version",
                "--format=csv",
            ],
            text=True,
        ),
        checkpoint=str(CK),
        sha256=sha(CK),
        prior=digest(d1.state_dict()),
        vggt=str(weight),
        vggt_sha=sha(weight),
        cache=str(cache_root),
        previous=str(prev),
        exports=manifest,
        split=entry,
    )
    assert env["prior"] == old["identity"]["d1_state_sha256"]
    WORK.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    for s in ["TRAIN", "VAL"]:
        native, _, receipt = cache.load_split(
            cache_root, ROOT / "results" / assets.NAME, s.lower()
        )
        assert receipt["vggt_weights_sha256"] == env["vggt_sha"]
        u = raw(prev, s, manifest)
        assert set(u) == set(entry["split"][s.lower()]) == set(native)
        for k, x in u.items():
            np.testing.assert_allclose(x, relative(native[k]), atol=1e-12, rtol=0)
        scaled = inputs(
            prev,
            s,
            entry["split"][s.lower()],
            manifest,
            read(OLD / "scale_predictions.json"),
            read(OLD.parent / "radius_ablation/frozen_scales.json"),
        )
        for key, v in [
            ("U", u),
            ("R", scaled["R"]["base"]),
            ("L", scaled["L"]["base"]),
        ]:
            f = WORK / f"{s}_{key}.npz"
            np.savez(f, **v)
            artifacts[f.name] = sha(f)
        write(OUT / f"{s}_cache.json", receipt)
    rng = np.random.default_rng(401)
    ids = np.stack([rng.choice(14, 4, replace=False) for _ in range(1000)]).astype(
        "<i8"
    )
    assert (
        hashlib.sha256(ids.tobytes()).hexdigest()
        == old["identity"]["train_schedule_sha256"]
    )
    np.save(WORK / "schedule.npy", ids)
    artifacts["schedule.npy"] = sha(WORK / "schedule.npy")
    write(OUT / "environment.json", env)
    write(
        OUT / "experiment_protocol.json",
        dict(
            base="61693a5d9c2b05841867395ec38ec636681cbeb8",
            cell=CELL,
            arms=ARMS,
            seed=401,
            smoke=100,
            pilot=1000,
            restart=True,
            optimizer="Adam lr=3e-4, batch=4, clip=1",
            weights="initial full TRAIN pose/term gradient ratio per arm; inactive hinge uses metric weight",
            context=HORIZONS,
            inputs="U frozen B0 unchanged, R historical radius, L historical ridge. TRAIN OOF. First-frame c2w. No VAL fitting.",
            head="H1 rho=.05 raw; H0 rho=.2 tanh(raw/4); both phi=20 deg tanh(raw/4)",
            stress=STRESS,
            work=str(WORK),
            files=artifacts,
            scope="exploratory previously observed Replica VAL; no TEST",
            timing="training loop including gradient logging under concurrent GPU workloads; inference per sequence, synchronized solo batch of three, excludes VGGT",
        ),
    )
    cfg = {}
    for name in ARMS:
        m = create(name, d1, "cpu")
        if not m.geo:
            assert (
                digest(m.head.state_dict()) == old["arms"]["B1"]["head_initial_sha256"]
            )
        cfg[name] = dict(
            features=m.head[0].in_features,
            width=m.head[0].out_features,
            parameters=sum(p.numel() for p in m.parameters()),
            inference_parameters=sum(p.numel() for p in m.parameters())
            - (0 if m.geo else 5833),
            initial=digest(m.state_dict()),
            head=digest(m.head.state_dict()),
            D1=(
                "fixed global chart only"
                if m.geo
                else (
                    "folded encoder and decoder"
                    if "-M" in name
                    else "encoder, decoder, gauge"
                )
            ),
            group="-D" in name,
            horizons=m.horizons,
            latent=0 if m.geo else 16,
            losses=["pose", "motion", "corr"]
            + (
                []
                if m.geo
                else ["latent", "reconstruction", "metric", "variance_floor"]
            ),
        )
    write(OUT / "model_config.json", cfg)


def create(name, d1, device):
    torch.manual_seed(401)
    return Direct(name, d1).to(device)


def source(s, key):
    f = WORK / f"{s}_{key}.npz"
    assert sha(f) == read(OUT / "experiment_protocol.json")["files"][f.name]
    with np.load(f) as d:
        return {k: d[k] for k in sorted(d.files)}


def probe(model, x, y, weights, step):
    m = copy.deepcopy(model)
    params = tuple(m.parameters())
    rows = []
    refs = {}
    for k in HORIZONS:
        _set_single_span(m, k)
        terms = m.losses(x, y)
        if k == 1:
            p, _ = m(x)
            terms["translation"] = (
                (((p[:, 1:, :3, 3] - relative_tensor(y)[:, 1:, :3, 3]) / 0.05) ** 2)
                .sum(-1)
                .mean()
            )
            terms["rotation"] = terms["pose"] - terms["translation"]
        for term in (
            list(terms) if k == 1 else ["motion"] + ([] if m.geo else ["latent"])
        ):
            g = _gradient_vector(terms[term], params, True)
            if k == 1:
                refs[term] = g
            w = weights.get(term, 1.0)
            if term in ("motion", "latent"):
                w = w / len(model.horizons) if k in model.horizons else 0
            rows.append(
                dict(
                    method=model.name,
                    step=step,
                    k=k if term in ("motion", "latent") else 0,
                    term=term,
                    raw=float(terms[term].detach()),
                    weight=w,
                    gradient=float(g.norm()),
                    weighted_gradient=float(g.norm()) * w,
                    cos_k1=_cosine(g, refs[term]),
                    cos_pose=_cosine(g, refs["pose"]),
                )
            )
    return rows


def relative_tensor(t):
    from src.cameras.se3 import inverse

    return inverse(t[:, :1]) @ t


def fit(phase, name, d1, gt, schedule):
    xmap = source("TRAIN", name[0])
    assert set(xmap) == set(gt) and len(gt) == 14
    x, y = train.tensor(xmap, DEV), train.tensor(gt, DEV)
    m = create(name, d1, DEV)
    cfg = read(OUT / "model_config.json")[name]
    assert digest(m.state_dict()) == cfg["initial"]
    cal = train.calibrate(m, x, y)
    weights = cal["weights"]
    if phase == "pilot":
        assert cal == read(OUT / "smoke_metrics.json")[name]["calibration"]
    opt = torch.optim.Adam(m.parameters(), lr=0.0003)
    prefix = f"{name}_{phase}"
    f = WORK / (prefix + ".pt")
    assert not f.exists()
    diagnostics = probe(m, x, y, weights, 0)
    params = tuple(m.parameters())
    log = []
    torch.cuda.synchronize()
    t = time.perf_counter()
    for step, ids in enumerate(schedule, 1):
        opt.zero_grad(set_to_none=True)
        terms = m.losses(x[ids], y[ids])
        total = sum(weights[k] * v for k, v in terms.items())
        # Record each component norm before the usual single weighted backward.
        values = {}
        for key, v in terms.items():
            values[key] = v.detach()
            values["weighted_" + key] = v.detach() * weights[key]
            values["grad_" + key] = train._norm(
                torch.autograd.grad(v, params, retain_graph=True, allow_unused=True)
            )
        total.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        values.update(
            total=total.detach(),
            grad_before_clip=gn,
            head=train._norm(p.grad for p in m.head.parameters()),
        )
        if not m.geo:
            values["encoder"] = train._norm(
                p.grad for p in m.prior.encoder.parameters()
            )
        log.append(torch.stack(list(values.values())))
        opt.step()
        if step % 100 == 0:
            print(phase, name, step, float(total.detach()), flush=True)
    arr = torch.stack(log).cpu().numpy()
    elapsed = time.perf_counter() - t
    assert np.isfinite(arr).all() and (arr[:, -(1 if m.geo else 2) :] > 0).all()
    save_csv(
        OUT / (prefix + ".csv"),
        [dict(step=i, **dict(zip(values, row))) for i, row in enumerate(arr, 1)],
    )
    diagnostics += probe(m, x, y, weights, len(log))
    save_csv(WORK / (prefix + "_probe.csv"), diagnostics)
    geo = geometry(m, x)
    eq = train.equivariance(m, x)
    assert (
        all(
            geo.get(k, True)
            for k in (
                "finite_anchor_and_limits",
                "jacobian_passed",
                "group_passed",
                "noncollapsed",
            )
        )
        and eq["passed"]
    ), (geo, eq)
    assert digest(m.head.state_dict()) != cfg["head"]
    torch.save(
        dict(
            method=name,
            phase=phase,
            model=m.state_dict(),
            optimizer=opt.state_dict(),
            steps=len(log),
        ),
        f,
    )
    info = dict(
        method=name,
        steps=len(log),
        initial=cfg["initial"],
        checkpoint=str(f),
        sha256=sha(f),
        digest=digest(m.state_dict()),
        geometry=geo,
        equivariance=eq,
        calibration=cal,
        train_seconds=elapsed,
        clipped_fraction=float(
            (arr[:, list(values).index("grad_before_clip")] > 1).mean()
        ),
        passed=True,
    )
    reload_model(info, d1, DEV)
    write(WORK / (prefix + ".json"), info)


def reload_model(info, d1, device):
    f = Path(info["checkpoint"])
    assert sha(f) == info["sha256"]
    ck = torch.load(f, map_location="cpu", weights_only=True)
    assert ck["method"] == info["method"] and ck["steps"] == info["steps"]
    m = create(info["method"], d1, device)
    m.load_state_dict(ck["model"], strict=True)
    assert digest(m.state_dict()) == info["digest"]
    return m.eval().requires_grad_(False)


def worker(phase, index, count):
    if phase == "pilot":
        assert set(read(OUT / "smoke_metrics.json")) == set(ARMS)
    _, gt, d1 = data()
    f = WORK / "schedule.npy"
    assert sha(f) == read(OUT / "experiment_protocol.json")["files"][f.name]
    schedule = torch.from_numpy(np.load(f)).to(DEV)
    for name in ARMS[index::count]:
        prefix = f"{name}_{phase}"
        if (WORK / (prefix + ".json")).exists():
            continue
        fit(phase, name, d1, gt, schedule[: 100 if phase == "smoke" else 1000])


def collect(phase):
    import csv

    phases = ["smoke"] if phase == "smoke" else ["smoke", "pilot"]
    manifest = {}
    rows = []
    for p in phases:
        entries = {}
        for name in ARMS:
            prefix = f"{name}_{p}"
            info = read(WORK / (prefix + ".json"))
            assert info["passed"] and info["steps"] == (100 if p == "smoke" else 1000)
            entries[name] = info
            manifest[prefix] = {k: info[k] for k in ["checkpoint", "sha256", "digest"]}
            with open(WORK / (prefix + "_probe.csv")) as f:
                rows.extend(dict(phase=p, **r) for r in csv.DictReader(f))
        write(OUT / (p + "_metrics.json"), entries)
    save_csv(OUT / "gradient_diagnostics.csv", rows)
    write(OUT / "checkpoint_manifest.json", manifest)


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    if cmd == "prepare":
        prepare()
    elif cmd == "collect":
        collect(*args)
    elif cmd == "worker":
        worker(args[0], *map(int, args[1:]))
