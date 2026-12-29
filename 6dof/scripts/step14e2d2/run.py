"""A100 runner. No evaluator import until all five Fixed endpoints are sealed."""
import argparse
import csv
import os
import uuid
from pathlib import Path

import numpy as np
import torch

from step14e1.paths import ROOT, DR, exclusive, sha, train_ids, read, write
from .cloud import align_predictions
from .experiment import GROUPS, NAMES, PROTOCOLS, digest, initialize, sample, paired

W = ROOT / "outputs/step14E2D2"
R = ROOT / "results/step14E2D2/gpu"
D1 = ROOT / "results/step14E2D1"
E1 = ROOT / "results/step14E1"


def checked(path, expected):
    path = Path(path)
    if sha(path) != expected:
        raise ValueError(f"Unexpected input digest for {path.name}")
    return path


def archive(path):
    with np.load(path, allow_pickle=False) as source:
        return {key: source[key] for key in source.files}


def load(path, device="cpu"):
    return torch.load(path, map_location=device, weights_only=True)


def keep_partial(files):
    """Move only this runner's interrupted stage outputs, never replace a file."""
    dest = W / "interrupted" / uuid.uuid4().hex
    for path in files:
        if path.is_file():
            dest.mkdir(exist_ok=True, parents=True)
            path.rename(dest / path.name)
            print("Preserved partial file", dest / path.name, flush=True)


def read_inputs():
    info = read(E1 / "E5a_init.json")
    source = read(D1 / "sources.json")["sources"]["A"]
    seal = read(D1 / "prediction_seal.json")
    e1 = Path(os.getenv("E5A_DIR", str(Path(source["poses"]["path"]).parent)))
    pred = os.getenv("D1_PREDICTIONS", seal["predictions"]["path"])
    scene = archive(checked(e1 / "E5a.npz", info["scene_sha"]))
    state = load(checked(e1 / "E5a_init.pt", info["init_sha"]))
    streams = read(DR / "experiment_protocol.json")["streams"]
    np.testing.assert_array_equal(scene["ids"], train_ids())
    assert digest(scene["ids"].astype(np.int64)) == source["order"]
    assert digest(scene["schedule"]) == info["schedule_sha"] == streams["sha256"]
    assert scene["depth"].shape == (210, 120, 160) and scene["K"].shape == (210, 3, 3)
    assert scene["rgb"].shape == (210, 120, 160, 3) and scene["rgb"].dtype == np.uint8
    assert scene["c2w"].shape == (210, 4, 4)
    with np.load(checked(pred, seal["predictions"]["sha256"]), allow_pickle=False) as bank:
        raw, r4 = bank["A_R0_0"], bank["A_R4_1000"]
        assert digest(raw) == seal["arrays"]["A_R0_0"]
        assert digest(r4) == seal["arrays"]["A_R4_1000"]
    corrected = align_predictions(raw, r4, scene["c2w"], info["scale"])
    idx = sample(scene["depth"], streams["gaussians"], info["sample_indices_sha"])
    provenance = dict(E5a=info["scene_sha"], init=info["init_sha"], R4=digest(r4),
                      predictions=seal["predictions"]["sha256"], scale=info["scale"],
                      sample_indices=info["sample_indices_sha"], schedule=info["schedule_sha"])
    return scene, state, corrected, idx, provenance


def smoke(state, scene):
    """Full initial TRAIN coverage plus a short disposable optimizer check."""
    from step14d.train import config, gaussian, render_gaussians, render_loss
    cfg = config()
    model = gaussian({k: v.cuda() for k, v in state.items()})
    opt = torch.optim.Adam(model.groups(cfg))
    cameras, K = (torch.as_tensor(scene[k], device="cuda", dtype=torch.float32)
                  for k in ("c2w", "K"))
    rgb = torch.as_tensor(scene["rgb"], device="cuda", dtype=torch.float32) / 255
    empty, losses, norms = [], [], []
    with torch.no_grad():
        for j in range(len(rgb)):
            p, a, _ = render_gaussians(model.values(), cameras[j], K[j], 160, 120)
            assert p.shape == (1, 120, 160, 3) and torch.isfinite(p).all() and torch.isfinite(a).all()
            if a.max().item() == 0:
                empty.append(j)
            losses.append(float(render_loss(p, rgb[j:j+1], cfg["loss_dssim_weight"])[0]))
    for j in map(int, scene["schedule"][:10]):
        opt.zero_grad(set_to_none=True)
        p, _, _ = render_gaussians(model.values(), cameras[j], K[j], 160, 120)
        loss = render_loss(p, rgb[j:j+1], cfg["loss_dssim_weight"])[0]
        assert torch.isfinite(loss)
        loss.backward()
        norms.append(float(torch.nn.utils.clip_grad_norm_(
            model.parameters(), cfg["gaussian_clip_norm"], error_if_nonfinite=True)))
        opt.step()
    assert max(norms) > 0 and all(torch.isfinite(t).all() for t in model.parameters())
    return dict(initial_empty_train=empty, mean_initial_loss=float(np.mean(losses)), smoke_grad_norms=norms)


def prepare():
    assert not R.exists() and not W.exists(), "Use a fresh result directory"
    scene, state, corrected, idx, provenance = read_inputs()
    xyz, details, extras = initialize(scene, corrected, state["xyz"].numpy(), idx)
    assert torch.cuda.is_available() and "A100" in torch.cuda.get_device_name()
    W.mkdir(parents=True)
    R.mkdir(parents=True)
    i, y, x = idx
    exclusive(W / "clouds.npz", i=i, y=y, x=x, rgb=scene["rgb"][idx],
              source_z=scene["depth"][idx], **xyz, **extras)
    for g, name in zip(GROUPS, NAMES):
        case = {k: scene[k] for k in ("ids", "K", "rgb", "schedule")}
        case["c2w"] = scene["c2w"] if g in ("G0", "G4") else corrected
        scene_path, init_path = W / f"{g}.npz", W / f"{g}_init.pt"
        exclusive(scene_path, **case)
        with init_path.open("xb") as f:
            torch.save(dict(state, xyz=torch.from_numpy(xyz[g])), f)
        check = load(init_path)
        assert all(torch.equal(check[k], v) for k, v in state.items() if k != "xyz")
        assert digest(check["xyz"].numpy()) == details[g]["xyz_sha"]
        info = dict(group=g, description=name, scene_sha=sha(scene_path), init_sha=sha(init_path),
                    camera_sha=digest(case["c2w"]), **details[g], **smoke(check, case))
        print(g, name, "initial empty TRAIN", len(info["initial_empty_train"]), flush=True)
        write(R / f"{g}_init.json", info)
    write(R / "preflight.json", dict(inputs=provenance, clouds=sha(W/"clouds.npz"),
          init_records={g: sha(R/f"{g}_init.json") for g in GROUPS},
          scripts={p.name: sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
          trainer=sha(ROOT / "scripts/step14e1/fit.py"),
          evaluator=sha(ROOT / "scripts/step14e1/evaluate.py")))


def check_preflight():
    doc = read(R / "preflight.json")
    checked(W/"clouds.npz", doc["clouds"])
    for name, code_hash in doc["scripts"].items():
        checked(Path(__file__).parent / name, code_hash)
    for name, mod in (("trainer", "fit"), ("evaluator", "evaluate")):
        checked(ROOT / f"scripts/step14e1/{mod}.py", doc[name])
    for g in GROUPS:
        info = read(checked(R / f"{g}_init.json", doc["init_records"][g]))
        checked(W / f"{g}_init.pt", info["init_sha"])
        checked(W / f"{g}.npz", info["scene_sha"])
    return doc


def endpoint(g):
    name = f"{g}-F"
    init = read(R/f"{g}_init.json")
    rep = read(R/f"{name}_fit.json")
    assert rep["steps"] == 3000 and rep["gaussians"] == 24000
    assert rep["init_sha"] == init["init_sha"] and rep["scene_sha"] == init["scene_sha"]
    assert rep["schedule_sha"] == read(R/"preflight.json")["inputs"]["schedule"]
    path = checked(W/f"{name}.pt", rep["checkpoint_sha"])
    state = load(path)
    assert state["step"] == 3000 and state["run"] == name
    assert all(torch.isfinite(t).all() for t in state["gaussians"].values())
    with np.load(W / f"{g}.npz", allow_pickle=False) as s:
        assert digest(s["c2w"]) == init["camera_sha"]
        np.testing.assert_array_equal(state["c2w"].numpy(), s["c2w"].astype("f"))
    return rep["checkpoint_sha"]


def train():
    from step14e1 import fit
    assert not (R/"sealed.json").exists()
    check_preflight()
    fit.W, fit.R = W, R
    seals = {}
    for g in GROUPS:
        if not (R / f"{g}-F_fit.json").exists():
            keep_partial([W/f"{g}-F{s}.pt" for s in ("_s600", "_s1500", "")]
                         + [R/f"{g}-F_curve.csv"])
            fit.train(f"{g}-F")
            torch.cuda.empty_cache()
        seals[g] = endpoint(g)
    write(R/"sealed.json", dict(endpoints=seals, preflight=sha(R/"preflight.json")))


def table(path, rows):
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def score():
    assert not (R / "complete.json").exists()
    seal = read(R/"sealed.json")
    checked(R/"preflight.json", seal["preflight"])
    check_preflight()
    assert {g: endpoint(g) for g in GROUPS} == seal["endpoints"]
    from step14e1 import evaluate as ev
    ev.W, ev.R = W, R
    shared = archive(W/"G0.npz")["c2w"]
    keep_partial([R/"summary.csv", R/"paired.csv", W/"preview.png"])
    summaries, frames = [], {}
    for g in GROUPS:
        name = f"{g}-F"
        keep_partial([R/f"{name}_{k}.csv" for k in ("summary", "frames", "trajectory", "pose", "pose_trajectory")]
                     + [R/f"{name}_audit.json", W/f"{name}_val_160x120.npz"])
        scene = archive(W/f"{g}.npz")
        state = load(W/f"{name}.pt", "cuda")
        result = ev.evaluate(name, ev.frozen_renderer(state), state["c2w"].cpu().numpy(),
             scene["c2w"], shared, scene["K"], scene["rgb"], ids=scene["ids"],
             protocols=PROTOCOLS, provenance=dict(checkpoint=seal["endpoints"][g],
                                                  seal=sha(R/"sealed.json")))
        audit = read(R/f"{name}_audit.json")
        assert audit["shared_centres_sha256"] == digest(shared[:, :3, 3])
        assert audit["rows"] == 300 and not audit["failures"]
        assert endpoint(g) == seal["endpoints"][g]
        summaries.extend(result["summary"])
        frames[g] = result["frames"]
    comparisons = list(paired(frames))
    from .preview import preview
    preview(W)
    table(R / "summary.csv", summaries)
    table(R / "paired.csv", comparisons)
    for row in comparisons:
        if row["trajectory"] == "all":
            print(row, flush=True)
    write(R/"complete.json", dict(results={p.name: sha(p) for p in sorted(R.iterdir()) if p.is_file()},
          preview_sha=sha(W/"preview.png"),
          scope="office_2, seed 401, R4 trained on A, held-out views, exploratory"))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without Python optimization")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "train", "score"))
    stage = parser.parse_args().stage
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    {"prepare": prepare, "train": train, "score": score}[stage]()
