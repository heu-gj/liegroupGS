"""Freeze weights and the offline evaluator first. Export all outputs before unsealing references."""

from .common import *
from .model import load, chart
from .check import latent
import torch, sys
from src.cameras.se3 import se3_exp


def verify(doc):
    for k, h in doc["files"].items():
        assert sha(ROOT / k) == h, k
    for name, states in doc["models"].items():
        assert [x["step"] for x in states] == STEPS
        for item in states:
            checked(item)


def freeze():
    assert not (R / "frozen.json").exists()
    runs = read(R / "pilot.json")
    assert runs["passed"] and set(runs["models"]) == set(MODELS)
    for k, h in runs["scripts"].items():
        assert sha(S / k) == h
    scripts = [
        "common",
        "dataset",
        "model",
        "objective",
        "check",
        "train",
        "freeze",
        "eval",
        "eval_pose",
        "local",
    ]
    paths = (
        [S / (n + ".py") for n in scripts]
        + [
            ROOT / "scripts" / n
            for n in [
                "step14e1/sim3.py",
                "step14a/metrics.py",
                "step14e2c/pairs.py",
                "step14e2c/network.py",
                "step14e2c/objective.py",
            ]
        ]
        + [ROOT / "src/cameras/se3.py", ROOT / "src/se3_deeplie_v1/representation.py"]
    )
    paths.extend(
        [
            R / x
            for x in [
                "plan.json",
                "protocol.md",
                "frame_manifest.csv",
                "sources.json",
                "history.json",
                "data.json",
                "numerical.json",
                "smoke.json",
                "pilot.json",
                "curves.csv",
                "trend.csv",
            ]
        ]
    )
    models = {name: r["checkpoints"] for name, r in runs["models"].items()}
    doc = dict(
        main=1000,
        models=models,
        files={str(p.relative_to(ROOT)): sha(p) for p in paths},
    )
    verify(doc)
    table(
        "model_sha256.csv",
        [
            dict(method=m, stage=stage, **rec)
            for stage in ["smoke", "pilot"]
            for m, r in read(R / (stage + ".json"))["models"].items()
            for rec in r["checkpoints"]
        ],
    )
    write(R / "frozen.json", doc)


@torch.no_grad()
def predict():
    assert not (R / "prediction_seal.json").exists()
    torch.backends.cuda.matmul.allow_tf32 = False
    doc = read(R / "frozen.json")
    verify(doc)
    sources = read(R / "sources.json")
    bank = {}
    checks = []
    g = se3_exp(
        torch.tensor(
            [0.22, 0.18, -0.27, 0.11, -0.78, 0.28], device="cuda", dtype=torch.float64
        )
    )
    with np.load(checked(sources["train"])) as z:
        inputs = {k: z[k + "_pose"] for k in ("A", "B", "Dev")}
    with np.load(checked(sources["sources"]["C"]["sealed_input"])) as z:
        assert (
            set(z.files) == {"pose", "ids"}
            and digest(z["ids"]) == sources["sources"]["C"]["order"]
        )
        inputs["C"] = z["pose"]
    for k, initial in inputs.items():
        c = torch.as_tensor(initial, device="cuda").double().reshape(-1, 15, 4, 4)
        bank[f"{k}_R0_0"] = initial
        for m, states in doc["models"].items():
            for item in states:
                net = load(item["path"], item["sha256"])
                out, d = net(c)
                if item["step"] == 0:
                    assert torch.equal(c, out)
                assert torch.equal(c[:, 0], out[:, 0])
                assert torch.isfinite(out).all()
                rot = out[..., :3, :3]
                err = (torch.linalg.det(rot) - 1).abs().max().item()
                orth = (
                    (rot.transpose(-1, -2) @ rot - torch.eye(3, device=c.device))
                    .abs()
                    .max()
                    .item()
                )
                assert max(err, orth) < 1e-5
                state = f"{k}_{m}_{item['step']}"
                bank[state] = out.reshape(-1, 4, 4).cpu().numpy()
                if item["step"] == 1000:
                    equivariance = (net(g @ c)[0] - g @ out).abs().max().item()
                    assert equivariance < 1e-5
                    checks.append(
                        dict(
                            dataset=k,
                            method=m,
                            equivariance=equivariance,
                            det_max=err,
                            orthogonality=orth,
                            max_rho=d[..., :3].norm(dim=-1).max().item(),
                            max_deg=d[..., 3:].norm(dim=-1).max().item() * 180 / np.pi,
                        )
                    )
        if k == "C":
            test = latent(net.double(), chart(c)[0])
    table("structure.csv", checks)
    assert len(bank) == 116
    write(
        R / "prediction_seal.json",
        dict(
            frozen_sha=sha(R / "frozen.json"),
            predictions=save(W / "predictions.npz", **bank),
            arrays={key: digest(value) for key, value in bank.items()},
            test_latent=test,
            structure=sha(R / "structure.csv"),
        ),
    )
    print(len(bank), "sealed pose arrays, no C reference loaded")


def score():
    from .eval import evaluate

    seal = read(R / "prediction_seal.json")
    assert seal["frozen_sha"] == sha(R / "frozen.json")
    verify(read(R / "frozen.json"))
    registry = {k: {} for k in SETS}
    with np.load(checked(seal["predictions"])) as bank:
        for key, h in seal["arrays"].items():
            x = bank[key]
            assert digest(x) == h
            k, m, step = key.split("_")
            registry[k][(m, int(step))] = x
    sources = read(R / "sources.json")["sources"]
    refs = {}
    for k, v in sources.items():
        with np.load(checked(v["reference"])) as z:
            assert digest(z["ids"]) == v["order"]
            refs[k] = z["c2w"]
    evaluate(registry, refs)
    from .local import analyze
    from .objective import mapping

    analyze(
        registry,
        refs,
        {k: mapping(m) for k, m in read(R / "pose_alignment.json")["maps"].items()},
    )


if __name__ == "__main__":
    {"freeze": freeze, "predict": predict, "score": score}[sys.argv[1]]()
