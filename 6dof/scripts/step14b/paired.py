"""Factorial correction study. Every arm observes the same six-span context.

M1/M6 use learned latent transport. D1/D6 use the explicit group action.
The suffix counts supervised spans for both the motion and latent losses.
The Step12A D1 checkpoint initializes every arm, including M1 and M6.
"""
import copy
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch

from step14a import train
from step14a.assets import CELL, SEED, digest, require, sha, write
from step14a.metrics import checked
from step14a.model import Corrector, FRAMES, HORIZONS
from step14as.correction import _check_train


BASE = {"M1": "B1", "M6": "B1", "D1": "B2", "D6": "B3"}
ARMS = tuple(BASE)


def _arms(arms):
    arms = tuple(arms)
    require(arms and len(set(arms)) == len(arms) and set(arms) <= set(ARMS),
            "Select distinct arms from M1, M6, D1 and D6")
    return arms


def _spans(arm):
    return (1,) if arm in ("M1", "D1") else HORIZONS


def _set_single_span(model, k):
    # These two buffers are non-persistent in Step14A. Do not alter links or valid.
    model.horizons = (k,)
    model.starts = torch.arange(FRAMES - k, device=model.links.device)
    model.ends = model.starts + k


class PairedCorrector(Corrector):
    def __init__(self, arm, d1):
        _arms((arm,))
        super().__init__(BASE[arm], d1)
        self.arm = arm
        if arm == "M1":
            _set_single_span(self, 1)
        self.verify_arm(arm)

    def verify_arm(self, arm):
        device = self.links.device
        offsets = torch.tensor([s*k for k in HORIZONS for s in (-1, 1)], device=device)
        links = torch.arange(FRAMES, device=device)[:, None] + offsets
        require(torch.equal(self.links, links.clamp(0, FRAMES-1))
                and torch.equal(self.valid, (links >= 0) & (links < FRAMES)),
                "Input motion context changed")
        spans = _spans(arm)
        starts = torch.cat([torch.arange(FRAMES-k, device=device) for k in spans])
        ends = torch.cat([torch.arange(k, FRAMES, device=device) for k in spans])
        require(self.arm == arm and self.method == BASE[arm] and self.horizons == spans
                and torch.equal(self.starts, starts) and torch.equal(self.ends, ends),
                f"Wrong architecture or supervision for {arm}")


def _gradient_vector(term, params, retain_graph):
    grads = torch.autograd.grad(term, params, retain_graph=retain_graph, allow_unused=True)
    # Include zero blocks so the dot products use identical parameter coordinates.
    return torch.cat([(g if g is not None else torch.zeros_like(p)).detach().flatten()
                      for g, p in zip(grads, params)]).double()


def _cosine(a, b):
    denom = a.norm() * b.norm()
    if not denom:
        return None
    return float((a.dot(b) / denom).clamp(-1., 1.))


def _initial_gradients(model, x, y, cal):
    """Full TRAIN diagnostic on a disposable copy, independent of the update graph.

    Measure each term in isolation, including inactive spans as counterfactuals.
    Algebraic coefficients apply before summation and global gradient clipping.
    """
    probe = copy.deepcopy(model)
    params = tuple(probe.parameters())
    references, rows = {}, []
    for k in HORIZONS:
        _set_single_span(probe, k)
        terms = probe.losses(x, y)
        for key in ("motion", "latent"):
            g = _gradient_vector(terms[key], params, retain_graph=(key == "motion"))
            require(bool(torch.isfinite(g).all()), f"Non-finite initial {key} gradient at k={k}")
            if k == 1:
                references[key] = g
            coefficient = cal["weights"][key] / len(model.horizons) if k in model.horizons else 0.
            rows.append(dict(arm=model.arm, split="TRAIN", trajectories=len(x), term=key, k=k,
                             pairs=len(x)*(FRAMES-k), active=k in model.horizons,
                             unweighted_loss=float(terms[key].detach()), gradient_l2=float(g.norm()),
                             cosine_with_same_term_k1=_cosine(g, references[key]),
                             coefficient=coefficient, scaled_gradient_l2=coefficient * float(g.norm())))
    return rows


def _save_gradients(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def replay_initial_gradients(d1, x, y, previous, out):
    """Untrained copies for L, using the recorded Step14A-S coefficients."""
    rows = []
    for arm in ("M6", "D1", "D6"):
        torch.manual_seed(SEED)
        model = PairedCorrector(arm,d1).to(x.device)
        archived = previous["arms"][BASE[arm]]
        require(digest(model.head.state_dict()) == archived["head_initial_sha256"],
                "Seed replay failed for the archived arms")
        rows.extend(_initial_gradients(model,x,y,archived["calibration"]))
    _save_gradients(out/"replayed_initial_gradients.csv",rows)


def _arm_identity(identity, arm):
    return dict(identity, arm=arm, base_method=BASE[arm], supervision=list(_spans(arm)),
                input_context=list(HORIZONS))


def _reload(d1, pilot, folder, device, arms):
    """Check the arm metadata in addition to weights, especially for M1 vs M6."""
    require(pilot["passed"] and set(arms) == set(pilot["arms"]), "Incomplete pilot")
    require(pilot["identity"]["d1_state_sha256"] == digest(d1.state_dict()), "D1 source changed")
    models = {}
    for arm in arms:
        info = pilot["arms"][arm]
        path = folder / info["checkpoint"]
        require(sha(path) == info["sha256"], f"Corrupt pilot checkpoint for {arm}")
        ck = torch.load(path, map_location="cpu", weights_only=True)
        require(ck["identity"] == _arm_identity(pilot["identity"], arm)
                and ck["method"] == BASE[arm] and ck["step"] == train.PILOT
                and ck["calibration"] == info["calibration"], f"Wrong pilot identity for {arm}")
        model = PairedCorrector(arm, d1)
        model.load_state_dict(ck["model"], strict=True)
        model.verify_arm(arm)
        require(digest(model.state_dict()) == info["model_sha256"], "Frozen reload mismatch")
        models[arm] = model.eval().requires_grad_(False).to(device)
    return models


def train_and_freeze(d1, train_input, train_gt, out, work, device, arms=ARMS):
    """Run in separate fresh output and work directories for each input scale path."""
    arms = _arms(arms)
    _check_train(train_input, train_gt)
    out, folder = Path(out), Path(work) / "checkpoints"
    folder.mkdir(parents=True, exist_ok=True)
    require(not any(folder.iterdir()) and not (out / "paired_protocol.json").exists(),
            "Use a fresh output and work directory for each input")
    require(0 < train.SMOKE <= train.PILOT, "Invalid phase lengths")
    x, y = train.tensor(train_input, device), train.tensor(train_gt, device)
    rng = np.random.default_rng(SEED)
    ids = np.stack([rng.choice(len(x), train.BATCH, replace=False)
                    for _ in range(train.PILOT)]).astype("<i8")
    schedule = torch.from_numpy(ids).to(device)
    np.save(folder / "train_schedule.npy", ids)
    identity = dict(experiment="step14b", cell=CELL, mode="metric", d1_state_sha256=digest(d1.state_dict()),
                    train_schedule_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
                    train_paths=sorted(train_input), train_tensor_sha256=digest({"x": x, "y": y}))
    write(out / "paired_protocol.json", dict(
        identity=identity, selected=list(arms), seed=SEED, batch=train.BATCH, lr=train.LR,
        clip=train.CLIP, smoke=train.SMOKE, pilot=train.PILOT,
        initialization="Same Step12A D1 for every arm. Pilot restarts after all selected smoke checks",
        optimizer="Fresh Adam per arm and phase, paired Step14A-S schedule",
        methods={a: dict(base=BASE[a], transport="MLP" if a.startswith("M") else "group action",
                         motion_and_latent=list(_spans(a))) for a in arms},
        input_context=list(HORIZONS), calibration="Step14A-S initial full TRAIN per-arm gradient ratios",
        gradients="Full TRAIN before step 1. One same-term gradient per k, over all parameters. "
                  "Inactive spans are diagnostics only. Coefficients precede summation and clipping."))
    manifest = dict(identity=identity, phases={}, frozen=False)
    diagnostics = []
    initial = {}
    for phase, n in (("smoke", train.SMOKE), ("pilot", train.PILOT)):
        info = dict(identity=identity, passed=False, arms={})
        for arm in arms:
            torch.manual_seed(SEED)
            model = PairedCorrector(arm, d1).to(device)
            before = digest(model.state_dict())
            require(initial.setdefault(BASE[arm], before) == before, "Unpaired model initialization")
            cal = train.calibrate(model, x, y)
            if phase == "smoke":
                diagnostics.extend(_initial_gradients(model, x, y, cal))
                require(before == digest(model.state_dict()), "Gradient diagnostic changed model state")
            arm_dir = folder / arm
            arm_dir.mkdir(exist_ok=True)
            print(f"{phase} {arm} supervised horizons={model.horizons}",flush=True)
            row = train._run_arm(model, x, y, schedule[:n], cal, phase, arm_dir,
                                 out / f"{arm}_{phase}_training.csv", _arm_identity(identity, arm))
            row.update(arm=arm, base_method=BASE[arm], supervision=list(model.horizons),
                       model_initial_sha256=before, parameters=sum(p.numel() for p in model.parameters()),
                       per_span_coefficients={key: cal["weights"][key] / len(model.horizons)
                                              for key in ("motion", "latent")})
            if row["passed"]:
                row["checkpoint"] = str(Path(arm) / row["checkpoint"])
            info["arms"][arm] = row
            write(out / f"{phase}_metrics.json", info)
            require(row["passed"], f"{phase}/{arm} failed gates: {row['gates']}")
        require(len({a["head_initial_sha256"] for a in info["arms"].values()}) == 1,
                "Unpaired head initialization")
        info["passed"] = True
        write(out / f"{phase}_metrics.json", info)
        if phase == "smoke":
            _save_gradients(out/"initial_gradients.csv", diagnostics)
        manifest["phases"][phase] = {
            a: {k: row[k] for k in ("checkpoint", "sha256", "model_sha256", "supervision")}
            for a, row in info["arms"].items()}
        write(out / "paired_checkpoint_manifest.json", manifest)
    models = _reload(d1, info, folder, device, arms)
    manifest["frozen"] = True
    write(out / "paired_checkpoint_manifest.json", manifest)
    return models


@torch.inference_mode()
def predict(models, paths, device):
    """Return only the selected frozen arms. There is no label argument."""
    for arm in _arms(models):
        models[arm].verify_arm(arm)
    require(bool(paths), "No input trajectories")
    for value in paths.values():
        checked(value)
    preds, checks = train.predict(models, paths, device)
    return {arm: preds[arm] for arm in models}, checks
