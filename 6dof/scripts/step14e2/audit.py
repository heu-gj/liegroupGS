"""Read-only attestation of TRAIN inputs, historical code and exact deployed networks."""

import ast, platform, sys, subprocess
from importlib.metadata import version
import torch
from PIL import Image
from .common import *
from step14cu.inference import load_pose_corrector
from direct14b.model import Direct
from src.se3_deeplie_v1.representation import PoseRepresentation
from step14a.assets import digest as state_hash


def cmd(*args):
    return subprocess.check_output(args, text=True).strip()


def models():
    p = read(CU / "experiment_protocol.json")
    assert sha(p["prior"]) == p["D1_sha256"]
    d1 = PoseRepresentation("C", torch.zeros(3), 1.0)
    ck = torch.load(p["prior"], map_location="cpu", weights_only=True)
    assert ck["step"] == 8000
    d1.load_state_dict(ck["model"])
    assert state_hash(d1.state_dict()) == p["D1_state"]
    items = {}
    for key in MODELS:
        rec = read(CU / "inference_manifest.json")["models"][key]
        pilot = read(CU / "checkpoint_manifest.json")["pilot"][key]
        assert pilot["steps"] == 1000 and pilot["passed"] and pilot["method"] == key
        assert sha(pilot["path"]) == rec["source_sha256"] == pilot["sha"]
        assert sha(rec["checkpoint"]) == rec["sha256"]
        torch.manual_seed(401)
        m = Direct(key[:4], d1)
        assert state_hash(m.state_dict()) == pilot["initial"]
        init_head = state_hash(m.head.state_dict())
        weights = torch.load(pilot["path"], map_location="cpu", weights_only=True)
        assert (
            weights["steps"] == 1000
            and weights["method"] == key
            and state_hash(weights["model"]) == pilot["state"]
        )
        m.load_state_dict(weights["model"])
        deployed = load_pose_corrector(rec["checkpoint"], rec)._model
        for k, v in deployed.state_dict().items():
            assert torch.equal(v, m.state_dict()[k])
        assert not any(z.requires_grad for z in deployed.parameters())
        n = sum(z.numel() for z in deployed.parameters())
        assert n == rec["parameters"]
        items[key] = dict(
            **rec,
            pilot=artifact(pilot["path"]),
            steps=1000,
            initial_state=pilot["initial"],
            head_initial=init_head,
            training_parameters=sum(z.numel() for z in m.parameters()),
            latent_dim=0 if m.geo else 16,
            history=(
                "fixed D1 normalizer"
                if m.geo
                else (
                    "gauge folded into encoder, same D1 decoder"
                    if key[2] == "M"
                    else "same D1 encoder, decoder, gauge"
                )
            ),
            head_width=m.head[0].out_features,
            features=m.head[0].in_features,
            units=m.units.tolist(),
            strict_equal=True
        )
    assert items[MODELS[1]]["head_initial"] == items[MODELS[2]]["head_initial"]
    write(
        R / "weights.json",
        dict(
            models=items,
            d1=artifact(p["prior"]),
            center=d1.normalizer.center.tolist(),
            scale=float(d1.normalizer.scale),
            supervision="TRAIN first-relative target translations in metres, componentwise 0.05 and 5 deg units; original U input visual. H1 only bounds rotational twist components. No physical calibration assumed.",
        ),
    )


def history():
    assert cmd("git", "-C", str(H.parents[2]), "rev-parse", "HEAD") == BASE
    assert cmd("git", "ls-remote", "origin", "refs/heads/" + PARENT).split()[0] == BASE
    assert cmd("git", "merge-base", "HEAD", BASE) == BASE
    files = []
    for name in ["step14a", "direct14b", "step14c", "step14cu", "step14d", "step14e1"]:
        for p in sorted((ROOT / "scripts" / name).glob("*.py")):
            mod = ast.parse(p.read_text())
            files.append(
                dict(
                    source=str(p.relative_to(ROOT)),
                    sha=sha(p),
                    definitions=len(
                        [a for a in ast.walk(mod) if isinstance(a, ast.FunctionDef)]
                    ),
                )
            )
    for folder in sorted((ROOT / "results").glob("step14*")):
        if folder == R:
            continue
        for p in sorted(folder.rglob("*")):
            if p.suffix not in (".json", ".md") or not any(
                w in p.name.lower()
                for w in [
                    "diagnosis",
                    "protocol",
                    "interface",
                    "plan",
                    "manifest",
                    "engineering",
                    "notes",
                ]
            ):
                continue
            if p.suffix == ".json":
                read(p)
            else:
                p.read_text()
            files.append(dict(source=str(p.relative_to(ROOT)), sha=sha(p)))
    table("history.csv", files)
    write(
        R / "environment.json",
        dict(
            parent=PARENT,
            base=BASE,
            branch=BRANCH,
            python=sys.executable,
            version=platform.python_version(),
            packages={
                k: version(k)
                for k in [
                    "numpy",
                    "scipy",
                    "pandas",
                    "gsplat",
                    "torch",
                    "torchvision",
                    "lpips",
                    "matplotlib",
                    "Pillow",
                ]
            },
            cuda=torch.version.cuda,
            devices=cmd(
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,driver_version",
                "--format=csv",
            ),
        ),
    )


def inputs():
    j = read(HR / "vggt_high.json")
    assert (
        j["split"] == "TRAIN"
        and j["scene_forwards"] == 1
        and len(j["global_attention"]) == 24
        and not any(j[k] for k in ["input_K", "gt_depth", "gt_extrinsics"])
    )
    vg = Path.home() / ".cache/vggt/model.pt"
    assert sha(vg) == j["identity"]["weights_sha256"]
    assert (
        cmd("git", "-C", str(ROOT.parents[1] / "vggt-step14a"), "rev-parse", "HEAD")
        == j["identity"]["revision"]
    )
    files = {**j["files"]}
    e = read(HR / "E5a_init.json")
    files.update(
        {
            "E5a.npz": e["scene_sha"],
            "E5a_init.pt": e["init_sha"],
            "E5a-F.pt": read(HR / "E5a-F_fit.json")["checkpoint_sha"],
            "highres_train.npz": read(HR / "highres_capture.json")["output"]["train"][
                "sha256"
            ],
            "matches.npz": read(HR / "matches.json")["sha"],
        }
    )
    for name, h in files.items():
        assert sha(H / name) == h, name
    ids = train_ids()
    with np.load(H / "highres_train.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids)
        hi = z["rgb"]
        assert hi.shape == (210, 480, 640, 3)
        for i, item, a in zip(ids, j["inputs"], hi, strict=True):
            f = H / "vggt_high_rgb" / item["path"]
            assert i == item["id"] and sha(f) == item["sha256"]
            with Image.open(f) as im:
                np.testing.assert_array_equal(np.asarray(im), a)
    v = np.load(H / "vggt_high160.npz")
    b = np.load(H / "E5a.npz")
    for z in [v, b]:
        np.testing.assert_array_equal(z["ids"], ids)
    assert digest(b["schedule"]) == e["schedule_sha"]
    assert sha(D / "vision.npz") == read(DR / "input_manifest.json")["sha256"]
    with np.load(D / "vision.npz") as z:
        np.testing.assert_array_equal(z["ids"].flatten(), ids)
        np.testing.assert_array_equal(z["rgb"].reshape(b["rgb"].shape), b["rgb"])
    c = v["c2w"]
    d = v["depth"]
    s = 2.0 / np.median(d[d > 0])
    assert s == e["scale"]
    c = np.linalg.inv(c[0]) @ c
    c[:, :3, 3] *= s
    for k, a in [("K", v["K"]), ("c2w", c), ("depth", d * s)]:
        np.testing.assert_array_equal(b[k], a)
    write(
        R / "inputs.json",
        dict(
            H=str(H),
            files=files,
            verified_global_layers=24,
            scene_forwards=1,
            VGGT=artifact(vg),
            identity=j["identity"],
            scale=s,
            schedule_sha=e["schedule_sha"],
            sample_indices_sha=e["sample_indices_sha"],
            train=split()["split"]["train"],
            split_sha=LOCK,
            shared_centres_sha256=digest(b["c2w"][:, :3, 3]),
            raw_c2w_sha256=digest(v["c2w"]),
            train_rgb_sha256=digest(b["rgb"]),
            train_native_rgb_sha256=digest(hi),
        ),
    )


if __name__ == "__main__":
    require(not (R / "pose_seal.json").exists(), "Already sealed")
    history()
    models()
    inputs()
