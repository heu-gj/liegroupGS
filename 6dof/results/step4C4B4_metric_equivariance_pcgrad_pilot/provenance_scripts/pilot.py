"""Preflight, smoke, and the authorized 100-update symmetric-PCGrad Pilot."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import copy
import csv
import hashlib
import importlib.util
import json
import math
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/shares2/zhangqun/LiePoseGS")
OUT = ROOT / "6dof/outputs/MS_SE3_DeepLie/step4C4B4_metric_equivariance_pcgrad_pilot"
OLD = ROOT / "6dof/outputs/MS_SE3_DeepLie/step4C4A_time_diagnostic_v1"
B2 = ROOT / "6dof/results/step4C4B2_synthetic_angle_support_pilot"
B3 = ROOT / "6dof/results/step4C4B3_historical_gradient_synthesis"
IM = ROOT / "6dof/outputs/se3_deeplie_equivariance_improve_v1"
PRE = ROOT / "6dof/outputs/se3_deeplie_pretrain_v1"
GA = ROOT / "6dof/outputs/MS_SE3_DeepLie/step4C4B0_loss_gradient_audit"
CP100 = IM / "smoke/C0/trial0/resume_step100.pt"
BASE200 = OLD / "checkpoints/C0_seed401_step200.pt"
POOL_PATH = IM / "data/original_pool.pt"
SCHEDULE_PATH = IM / "data/schedule_seed401.pt"
DATA_PATH = PRE / "frozen_data.pt"
PROTOCOL_PATH = ROOT / "6dof/configs/se3_deeplie_equivariance_improve_v1/protocol.json"
PROBE_PATH = IM / "data/evaluation_probes.pt"
HISTORICAL_RUNNER = OLD / "scripts/run.py"

EXPECTED = {
    str(CP100): "384c80d228d75f1f3ce00b5cd2a7fea68cf160c3064e25948eeaaf8e6280b9b6",
    str(BASE200): "db4d6814c69a4040c474ec0371556692e37c2d57ef83d2ffb2c04e2ea25da0f2",
    str(POOL_PATH): "3382e80e014129247b080bd5f4c506615b2971d59670d68017caad1d48d97ab3",
    str(SCHEDULE_PATH): "810a00c3cf7e9738c35a868cf6e934db954fe22808cfdc2ffc8a8f8e2433b7de",
    str(DATA_PATH): "4e4d41ba3de4949c5ad8f5e8ffd962c8998cfccec64ee6cff2d8d48a7077fefb",
    str(PROTOCOL_PATH): "0f10c64cae9af7a76b9b938ebc0230c9c55a5b54a3cad52e9a868a8461aa831d",
}
LOSS_WEIGHTS = {"reconstruction": 1.0, "metric": 0.1, "variance_floor": 0.1, "lie_equivariance_C_only": 1.0}
PCGRAD_EPS = 1e-12

sys.path.insert(0, str(ROOT / "6dof"))
sys.path.insert(0, str(ROOT / "6dof/scripts/se3_deeplie_equivariance_improve_v1"))
spec = importlib.util.spec_from_file_location("historical_4c4a_runner", HISTORICAL_RUNNER)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
base.OUT = OUT
from src.se3_deeplie_v1.losses import representation_loss

# The imported historical runner already fixes both Torch thread pools to two.


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def thash(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def native(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [native(v) for v in value]
    return value


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(name, value):
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(native(value), f, indent=2, allow_nan=False)
        f.write("\n")


def write_text(name, value):
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        f.write(value)


def write_csv(name, rows):
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(native(rows))


def finite(value):
    return base.finite(value)


def zeros_like_grads(grads, params):
    return [torch.zeros_like(p) if g is None else g for g, p in zip(grads, params)]


def dot_grads(a, b):
    return sum((x * y).sum() for x, y in zip(a, b))


def norm_grads(a):
    return torch.sqrt(sum(x.square().sum() for x in a))


def cosine_grads(a, b):
    denominator = norm_grads(a) * norm_grads(b)
    return float(dot_grads(a, b) / denominator.clamp_min(1e-30))


def add_grads(*groups):
    return [sum(parts) for parts in zip(*groups)]


def symmetric_projection(g_metric, g_equivariance, eps=PCGRAD_EPS):
    dot = dot_grads(g_metric, g_equivariance)
    if float(dot) >= 0:
        return [g.clone() for g in g_metric], [g.clone() for g in g_equivariance], False
    metric_sq = dot_grads(g_metric, g_metric)
    equivariance_sq = dot_grads(g_equivariance, g_equivariance)
    metric_new = [gm - dot / (equivariance_sq + eps) * ge for gm, ge in zip(g_metric, g_equivariance)]
    equivariance_new = [ge - dot / (metric_sq + eps) * gm for gm, ge in zip(g_metric, g_equivariance)]
    return metric_new, equivariance_new, True


def component_gradients(model, pair):
    encoder = list(model.encoder.parameters())
    encoder_ids = {id(p) for p in encoder}
    nonencoder = [p for p in model.parameters() if id(p) not in encoder_ids]
    all_parameters = list(model.parameters())
    total, parts = representation_loss(model, pair[:, 0], pair[:, 1], LOSS_WEIGHTS, 0.01)
    terms = {
        "reconstruction": parts["reconstruction"],
        "metric": 0.1 * parts["metric"],
        "variance": 0.1 * parts["variance_floor"],
        "equivariance": parts["equivariance"],
    }
    gradients = {}
    for index, (name, value) in enumerate(terms.items()):
        gradients[name] = zeros_like_grads(
            torch.autograd.grad(value, encoder, retain_graph=True, allow_unused=True), encoder
        )
    nonencoder_total = zeros_like_grads(
        torch.autograd.grad(total, nonencoder, retain_graph=True, allow_unused=True), nonencoder
    )
    all_total = zeros_like_grads(
        torch.autograd.grad(total, all_parameters, retain_graph=False, allow_unused=True), all_parameters
    )
    return total, parts, encoder, nonencoder, all_parameters, gradients, nonencoder_total, all_total


def pcgrad_assign(model, pair):
    total, parts, encoder, nonencoder, all_parameters, gradients, nonencoder_total, all_total = component_gradients(model, pair)
    original_encoder = add_grads(
        gradients["reconstruction"], gradients["variance"], gradients["metric"], gradients["equivariance"]
    )
    projected_metric, projected_equivariance, conflict = symmetric_projection(
        gradients["metric"], gradients["equivariance"]
    )
    projected_encoder = add_grads(
        gradients["reconstruction"], gradients["variance"], projected_metric, projected_equivariance
    )
    for parameter, gradient in zip(encoder, projected_encoder):
        parameter.grad = gradient.detach().clone()
    for parameter, gradient in zip(nonencoder, nonencoder_total):
        parameter.grad = gradient.detach().clone()
    assert all(p.grad is not None and finite(p.grad) for p in all_parameters)
    return {
        "total": total,
        "parts": parts,
        "encoder": encoder,
        "nonencoder": nonencoder,
        "all_parameters": all_parameters,
        "all_total": all_total,
        "gradients": gradients,
        "nonencoder_total": nonencoder_total,
        "original_encoder": original_encoder,
        "projected_metric": projected_metric,
        "projected_equivariance": projected_equivariance,
        "projected_encoder": projected_encoder,
        "conflict": conflict,
    }


def model_from_checkpoint(checkpoint):
    model = base.make_model(checkpoint["normalization"])
    model.load_state_dict(checkpoint["model"], strict=True)
    return model


def load_assets():
    checkpoint = torch.load(CP100, weights_only=True, map_location="cpu")
    control = torch.load(BASE200, weights_only=True, map_location="cpu")
    data = torch.load(DATA_PATH, weights_only=True, map_location="cpu")
    pool = torch.load(POOL_PATH, weights_only=True, map_location="cpu")
    schedule = torch.load(SCHEDULE_PATH, weights_only=True, map_location="cpu")["original"]
    protocol = read_json(PROTOCOL_PATH)
    probes = torch.load(PROBE_PATH, weights_only=True, map_location="cpu")["sets"]
    return checkpoint, control, data, pool, schedule, protocol, probes


def fixed_batches(pool):
    result = []
    manifest = read_json(GA / "fixed_batch_manifest.json")
    for path, expected in manifest["sources"].items():
        assert sha(path) == expected
    for batch in manifest["batches"]:
        ids = torch.tensor([record["global_pair_id"] for record in batch["records"]])
        pair = pool["pairs"][ids]
        assert thash(pair) == batch["pair_tensor_float32_sha256"]
        result.append({"scene": batch["scene"], "batch_id": batch["batch_id"], "pair": pair})
    assert len(result) == 6
    return result


def smoke_tests(checkpoint, pool, schedule):
    checks = {}
    a = [torch.tensor([1.0, 0.0]), torch.tensor([0.0])]
    b = [torch.tensor([1.0, 1.0]), torch.tensor([1.0])]
    ap, bp, conflict = symmetric_projection(a, b)
    checks["no_conflict_detected"] = not conflict
    checks["no_conflict_unchanged"] = all(torch.equal(x, y) for x, y in zip(a, ap)) and all(torch.equal(x, y) for x, y in zip(b, bp))
    a = [torch.tensor([1.0, 0.0], dtype=torch.float64)]
    b = [torch.tensor([-1.0, 1.0], dtype=torch.float64)]
    original_a, original_b = [x.clone() for x in a], [x.clone() for x in b]
    ap, bp, conflict = symmetric_projection(a, b)
    checks["conflict_detected"] = conflict
    expected_a = original_a[0] - (original_a[0] @ original_b[0]) / (original_b[0] @ original_b[0] + PCGRAD_EPS) * original_b[0]
    expected_b = original_b[0] - (original_a[0] @ original_b[0]) / (original_a[0] @ original_a[0] + PCGRAD_EPS) * original_a[0]
    checks["symmetric_formula_exact"] = torch.allclose(ap[0], expected_a, atol=1e-14, rtol=0) and torch.allclose(bp[0], expected_b, atol=1e-14, rtol=0)
    checks["projected_pair_nonnegative"] = float(dot_grads(ap, bp)) >= -1e-12
    checks["original_vectors_not_mutated"] = torch.equal(a[0], original_a[0]) and torch.equal(b[0], original_b[0])

    model = model_from_checkpoint(checkpoint).float().train()
    pair = pool["pairs"][schedule[100]].float()
    model.zero_grad(set_to_none=True)
    result = pcgrad_assign(model, pair)
    total_by_parameter = {id(parameter): gradient for parameter, gradient in zip(result["all_parameters"], result["all_total"])}
    total_encoder_reference = [total_by_parameter[id(parameter)] for parameter in result["encoder"]]
    total_nonencoder_reference = [total_by_parameter[id(parameter)] for parameter in result["nonencoder"]]
    checks["encoder_decomposition_matches_total"] = all(
        torch.allclose(a, b, atol=2e-6, rtol=2e-5)
        for a, b in zip(result["original_encoder"], total_encoder_reference)
    )
    checks["nonencoder_matches_original_total"] = all(
        torch.equal(a, b) for a, b in zip(result["nonencoder_total"], total_nonencoder_reference)
    )
    checks["encoder_parameter_tensors"] = len(result["encoder"]) == 6
    checks["nonencoder_parameter_tensors"] = len(result["nonencoder"]) == 7
    checks["all_component_gradients_finite"] = all(
        finite(g) for group in result["gradients"].values() for g in group
    )
    checks["single_batch_forward_backward"] = finite(result["total"]) and all(p.grad is not None for p in model.parameters())
    norm_before = float(torch.sqrt(sum(p.grad.square().sum() for p in model.parameters())))
    returned = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0, error_if_nonfinite=True))
    norm_after = float(torch.sqrt(sum(p.grad.square().sum() for p in model.parameters())))
    checks["clip_return_matches_preclip"] = abs(returned - norm_before) <= 1e-5 * max(1.0, norm_before)
    checks["global_clip_bound"] = norm_after <= 10.00001
    checks["formal_checkpoint_unmodified"] = sha(CP100) == EXPECTED[str(CP100)]
    report = {
        "passed": all(checks.values()),
        "checks": checks,
        "actual_batch_preprojection_cosine": cosine_grads(result["gradients"]["metric"], result["gradients"]["equivariance"]),
        "actual_batch_postprojection_cosine": cosine_grads(result["projected_metric"], result["projected_equivariance"]),
        "actual_batch_conflict": result["conflict"],
        "gradient_norm_before_clip": norm_before,
        "gradient_norm_after_clip": norm_after,
        "optimizer_steps": 0,
        "model_scope": "independent in-memory copy loaded from step100",
    }
    if not report["passed"]:
        raise AssertionError(report)
    return report


def preflight():
    assert (OUT / "audit/protected_before.json").exists()
    assert not (OUT / "training_log.csv").exists()
    assert not list((OUT / "checkpoints").glob("*"))
    for path, expected in EXPECTED.items():
        assert sha(path) == expected, path
    checkpoint, control, data, pool, schedule, protocol, probes = load_assets()
    assert set(checkpoint) == {"model", "optimizer", "normalization", "step", "group", "lambda"}
    assert checkpoint["step"] == 100 and checkpoint["group"] == "C0" and checkpoint["lambda"] == 0
    assert control["step"] == control["global_step"] == 200
    assert control["source_checkpoint_sha256"] == EXPECTED[str(CP100)]
    assert control["training_config_sha256"] == sha(OLD / "training_config.json")
    assert control["sampler_state"]["pool_sha256"] == EXPECTED[str(POOL_PATH)]
    assert torch.equal(control["sampler_state"]["original_schedule"], schedule)
    assert control["sampler_state"]["completed_new_rows"] == list(range(100, 200))
    assert int(next(iter(control["optimizer"]["state"].values()))["step"]) == 200
    old_config = read_json(OLD / "training_config.json")
    assert old_config["sampler"] == "unchanged original_schedule; frozen indices rows100:400"
    assert old_config["loss_weights"] == LOSS_WEIGHTS and old_config["batch_size"] == 96
    assert old_config["learning_rate"] == 0.001 and old_config["gradient_clip_norm"] == 10
    assert data["training_only"] is True and "test" not in data
    assert list(data["train"]) == ["office_0", "office_1"] and list(data["val"]) == ["office_0", "office_1"]
    assert all(len(data["train"][scene]["poses"]) == 210 for scene in data["train"])
    assert all(len(data["val"][scene]["poses"]) == 45 for scene in data["val"])
    assert torch.equal(pool["pairs"], torch.cat([x["pair_T"] for x in data["train"].values()]).float())
    assert schedule.shape == (5000, 96)
    assert protocol["batch_size"] == 96 and protocol["gradient_clip_norm"] == 10
    assert protocol["original_loss_weights"] == LOSS_WEIGHTS and protocol["variance_floor"] == 0.01
    model = model_from_checkpoint(checkpoint)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    optimizer.load_state_dict(checkpoint["optimizer"])
    assert model.parameter_counts() == {"total": 11985, "encoder": 6032, "decoder": 5833, "motion_gauge": 120}
    assert len(list(model.encoder.parameters())) == 6 and len(optimizer.state) == 13
    assert all(int(state["step"]) == 100 for state in optimizer.state.values())
    group = optimizer.param_groups[0]
    assert group["lr"] == 0.001 and group["betas"] == (0.9, 0.999) and group["eps"] == 1e-8
    assert group["weight_decay"] == 0 and not group["amsgrad"]
    assert sha(PROBE_PATH) == read_json(IM / "audit/evaluation_probe_lock.json")["sha256"]
    assert all(value["source_split"] in {"train", "val"} for value in probes.values())
    fixed = fixed_batches(pool)

    sources = dict(EXPECTED)
    for path in [
        PROBE_PATH,
        HISTORICAL_RUNNER,
        ROOT / "6dof/scripts/se3_deeplie_equivariance_improve_v1/common.py",
        ROOT / "6dof/scripts/se3_deeplie_equivariance_improve_v1/eval_core.py",
        ROOT / "6dof/src/se3_deeplie_v1/losses.py",
        ROOT / "6dof/src/se3_deeplie_v1/representation.py",
        OLD / "training_config.json",
        OLD / "audit/pair_sequence.json",
        GA / "fixed_batch_manifest.json",
        B2 / "summary.json",
        B3 / "diagnosis.md",
        B3 / "next_experiment_proposal.md",
        Path(__file__),
    ]:
        sources[str(path)] = sha(path)
    write_json("source_hashes.json", {"assets": sources, "verified_before_training": True})

    protocol_lock = {
        "experiment": "Step4C4B-4 symmetric Metric-Equivariance PCGrad Pilot",
        "frozen_before_training": True,
        "seed": 401,
        "start_global_step": 100,
        "end_global_step": 200,
        "optimizer_updates": 100,
        "device": "CPU two threads",
        "dtype": "float32",
        "control": "historical original C0 step200 checkpoint; no retraining",
        "treatment_only_change": "symmetric projection between weighted Metric and Equivariance gradients on six shared Encoder parameter tensors",
        "pcgrad_epsilon": PCGRAD_EPS,
        "projection": "both projections use original pre-projection gradients",
        "nonencoder": "unchanged original weighted total-loss gradients",
        "loss_weights": LOSS_WEIGHTS,
        "optimizer": {"kind": "Adam", "lr": 0.001, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0},
        "gradient_clip": {"max_norm": 10, "position": "after all parameter gradients assigned, before the single optimizer.step"},
        "schedule_rows_zero_based": [100, 199],
        "batch_size": 96,
        "checkpoint_steps": [150, 200],
        "mechanism_gate": {
            "metric_equivariance_mean_cosine": "must move in positive direction on the six fixed train-only batches",
            "conflict_batches": "must decrease",
            "monitor_conflict_transfer": "Reconstruction-Equivariance and Reconstruction-Metric",
        },
        "nondegradation": {
            "per_scene_val_equivariance_max_relative_worsening_percent": 2.0,
            "per_scene_val_translation_RMSE_max_relative_worsening_percent": 2.0,
            "per_scene_val_rotation_RMSE_max_relative_worsening_percent": 2.0,
            "per_scene_large_rotation_probe_max_relative_worsening_percent": 2.0,
            "per_scene_val_Jacobian_rank6": "45/45",
            "per_scene_val_condition_max_relative_worsening_percent": 10.0,
        },
        "actual_benefit": {
            "equivariance_scene_macro_relative_improvement_percent": 3.0,
            "or_pose_four_RMSE_relative_improvement_macro_percent": 3.0,
            "pose_macro_definition": "arithmetic mean of relative reductions for translation and rotation RMSE across two scenes",
        },
        "effective_rank": "auxiliary diagnostic only; never a hard success gate",
        "primary_metrics": ["six-DoF pose reconstruction", "SE(3) equivariance", "six-axis Jacobian", "fixed unseen validation trajectories"],
        "no_test": True,
        "no_3DGS": True,
        "no_B2_treatment_data": True,
        "no_post200_updates": True,
    }
    write_json("protocol_lock.json", protocol_lock)
    write_text("audit/protocol_lock.sha256", sha(OUT / "protocol_lock.json") + "  protocol_lock.json\n")
    write_text("method_definition.md", """# Symmetric Metric–Equivariance PCGrad

The original scalar losses and weights remain unchanged. On the six shared Encoder tensors only, compute `g_m=grad(0.1 L_metric)` and `g_e=grad(L_eq)`. If their dot product is negative, project both using the original gradients: `g_m'=g_m-dot*g_e/(||g_e||²+eps)` and `g_e'=g_e-dot*g_m/(||g_m||²+eps)`. The Encoder receives `g_rec+g_var+g_m'+g_e'`. Decoder, Gauge, and every other parameter receive the original total-loss gradient. Global norm clipping at10 is applied after assignment, followed by exactly one Adam step.

No network, loss value, weight, Pair, order, normalization, exposure, probe, or selection rule changes. Effective rank is auxiliary only.
""")
    training_config = {
        "source_checkpoint": str(CP100),
        "control_checkpoint": str(BASE200),
        "normalization": checkpoint["normalization"],
        "model": {"kind": "C", "width": 64, "latent_dim": 16, "parameters": model.parameter_counts()},
        "encoder_parameter_names": [name for name, _ in model.named_parameters() if name.startswith("encoder.")],
        "nonencoder_parameter_names": [name for name, _ in model.named_parameters() if not name.startswith("encoder.")],
        "optimizer_parameters": {k: native(v) for k, v in group.items() if k != "params"},
        "scheduler": None,
        "schedule": "original immutable rows100:200",
        "pair_pool": "original_pool.pt only",
        "rng": "fixed seed401; controlled continuation because historical RNG snapshot is absent",
        "protocol_lock_sha256": sha(OUT / "protocol_lock.json"),
        "source_hashes_sha256": sha(OUT / "source_hashes.json"),
        "versions": {"python": sys.version, "torch": str(torch.__version__), "numpy": np.__version__, "platform": platform.platform()},
    }
    write_json("training_config.json", training_config)
    smoke = smoke_tests(checkpoint, pool, schedule)
    write_json("audit/smoke_tests.json", smoke)
    preflight_report = {
        "passed": smoke["passed"],
        "all_required_hashes_match": True,
        "control_provenance_exact": True,
        "control_not_retrained": True,
        "step100_model_and_Adam_complete": True,
        "step100_historical_RNG_missing": True,
        "controlled_continuation_disclosed": True,
        "original_pool_and_schedule_exact": True,
        "original_normalization_exact": True,
        "frozen_probe_exact": True,
        "fixed_gradient_batches": len(fixed),
        "encoder_parameter_tensors": 6,
        "nonencoder_parameter_tensors": 7,
        "smoke": smoke,
        "formal_optimizer_updates": 0,
        "test_used": False,
        "GPU_used": False,
        "3DGS_run": False,
    }
    write_json("audit/preflight_report.json", preflight_report)
    write_text("preflight_report.md", """# Step4C4B-4 Preflight

All five fixed input hashes, the protocol hash, the historical Control provenance, step100 model and 13 Adam states, original Pair pool, schedule rows101–200, normalization, fixed probes, and six historical diagnostic batches were verified. The Control is the existing C0 step200 checkpoint and is not retrained.

The Encoder scope is exactly three Linear weights and biases (six tensors); the remaining seven tensors retain the original total-loss gradient. Synthetic no-conflict/conflict projections, finite gradients, Encoder decomposition, non-Encoder equality, global clipping, and one-batch forward/backward smoke all passed on an independent model copy. No formal optimizer update occurred during preflight.

The historical step100 checkpoint has no RNG snapshot. The explicit Pair schedule is exact and the model has no stochastic layers, but this is a controlled continuation rather than bitwise restoration. No test data, GPU, B2 treatment data, or 3DGS is used.
""")
    print(json.dumps(preflight_report, indent=2), flush=True)


def rng_state():
    return base.rng_state()


def save_checkpoint(step, model, optimizer, schedule, config, update_seconds):
    rng = rng_state()
    poses = torch.load(DATA_PATH, weights_only=True, map_location="cpu")["train"]["office_0"]["poses"][:4].float()
    with torch.no_grad():
        latent = model(poses)
        reconstructed = model.reconstruct_pose(latent)
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "normalization": config["normalization"],
        "step": step,
        "global_step": step,
        "group": "C0_PCGrad",
        "seed": 401,
        "method": "symmetric_metric_equivariance_pcgrad",
        "config": config,
        "scheduler_state": None,
        "rng_state": rng,
        "sampler_state": {
            "algorithm": "unchanged original_schedule",
            "original_schedule": schedule,
            "original_schedule_tensor_sha256": thash(schedule),
            "next_row_zero_based": step,
            "next_pair_ids_sha256": thash(schedule[step]),
            "completed_new_rows": list(range(100, step)),
            "pool_path": str(POOL_PATH),
            "pool_sha256": sha(POOL_PATH),
        },
        "model_tensor_sha256": base.model_digest(model),
        "reload_probe": {"T": poses, "latent_sha256": thash(latent), "pose_sha256": thash(reconstructed)},
        "source_checkpoint_sha256": sha(CP100),
        "protocol_lock_sha256": sha(OUT / "protocol_lock.json"),
        "training_config_sha256": sha(OUT / "training_config.json"),
        "optimizer_updates_from_source": step - 100,
        "cpu_update_seconds": update_seconds,
    }
    path = OUT / f"checkpoints/C0_PCGrad_seed401_step{step}.pt"
    torch.save(payload, path)
    digest = sha(path)
    write_text(f"checkpoints/C0_PCGrad_seed401_step{step}.pt.sha256", digest + "  " + path.name + "\n")
    process = subprocess.run(
        [sys.executable, "-B", __file__, "verify", str(path)], capture_output=True, text=True, env=os.environ.copy()
    )
    write_text(f"logs/reload_step{step}.log", process.stdout + process.stderr)
    if process.returncode:
        raise RuntimeError(process.stdout + process.stderr)
    return {"step": step, "path": str(path), "sha256": digest, "independently_loadable": True, "cpu_update_seconds": update_seconds}


def verify_checkpoint(path):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    model = model_from_checkpoint(checkpoint).eval()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    optimizer.load_state_dict(checkpoint["optimizer"])
    assert checkpoint["step"] == checkpoint["global_step"]
    assert checkpoint["method"] == "symmetric_metric_equivariance_pcgrad"
    assert base.model_digest(model) == checkpoint["model_tensor_sha256"]
    assert len(optimizer.state) == 13 and all(int(state["step"]) == checkpoint["step"] for state in optimizer.state.values())
    assert finite(optimizer.state_dict()) and finite(model.state_dict())
    assert checkpoint["sampler_state"]["next_row_zero_based"] == checkpoint["step"]
    assert thash(checkpoint["sampler_state"]["original_schedule"]) == checkpoint["sampler_state"]["original_schedule_tensor_sha256"]
    with torch.no_grad():
        latent = model(checkpoint["reload_probe"]["T"])
        pose = model.reconstruct_pose(latent)
    assert thash(latent) == checkpoint["reload_probe"]["latent_sha256"]
    assert thash(pose) == checkpoint["reload_probe"]["pose_sha256"]
    print("RELOAD_PASS", checkpoint["step"], flush=True)


def rotation_geometry(pair):
    relative = base.inverse(pair[:, 0].double()) @ pair[:, 1].double()
    phi = base.se3_exp.__globals__["so3_log"](relative[:, :3, :3])
    angle = phi.norm(dim=-1) * 180 / math.pi
    axis = phi / phi.norm(dim=-1, keepdim=True).clamp_min(1e-20)
    labels = torch.full((len(pair),), 3, dtype=torch.long)
    labels[axis[:, 0].abs() >= 0.8] = 0
    labels[axis[:, 1].abs() >= 0.8] = 1
    labels[axis[:, 2].abs() >= 0.8] = 2
    labels[angle < 1e-4] = 4
    return angle, labels


def probe_buckets(model, probes, condition):
    edges = [0, 5, 15, 30, 60, 90, 120, 170, 179, 180.000001]
    names = ["0-5", "5-15", "15-30", "30-60", "60-90", "90-120", "120-170", "170-179", "179-180"]
    axes = ["X", "Y", "Z", "Composite", "Undefined"]
    model = copy.deepcopy(model).eval().requires_grad_(False)
    gauge = model.gauge().detach()
    accum = {}
    with torch.no_grad():
        for probe in probes.values():
            if probe["source_split"] != "val":
                continue
            pair = torch.stack((probe["Ti"], probe["Tj"]), 1).float()
            a, b = pair[:, 0], pair[:, 1]
            residual = (base.E(model, b, gauge) - base.action(model, b @ base.inverse(a), base.E(model, a, gauge), gauge)).square().sum(-1).double()
            denominator = (base.physical_embedding(model.normalizer, b) - base.physical_embedding(model.normalizer, a)).square().sum(-1).double()
            angle, label = rotation_geometry(pair)
            for index, name in enumerate(names):
                angle_mask = (angle >= edges[index]) & (angle < edges[index + 1])
                for axis_index, axis_name in enumerate(axes):
                    mask = angle_mask & (label == axis_index)
                    key = (probe["scene"], name, axis_name)
                    row = accum.setdefault(key, [0, 0.0, 0.0])
                    row[0] += int(mask.sum())
                    if mask.any():
                        row[1] += float(residual[mask].sum())
                        row[2] += float(denominator[mask].sum())
    rows = []
    for (scene, angle, axis), (n, numerator, denominator) in sorted(accum.items()):
        rows.append({
            "condition": condition, "scene": scene, "split": "val", "angle_bin_deg": angle, "axis": axis, "n": n,
            "normalized_equivariance_RMSE": None if n == 0 else math.sqrt(numerator / max(denominator, 1e-12)),
            "sum_squared_latent_residual": numerator, "sum_squared_physical_motion": denominator,
        })
    return rows


def train():
    preflight_report = read_json(OUT / "audit/preflight_report.json")
    assert preflight_report["passed"] and preflight_report["formal_optimizer_updates"] == 0
    assert sha(OUT / "protocol_lock.json") == (OUT / "audit/protocol_lock.sha256").read_text().split()[0]
    for path, expected in read_json(OUT / "source_hashes.json")["assets"].items():
        assert sha(path) == expected, path
    assert not (OUT / "training_log.csv").exists() and not list((OUT / "checkpoints").glob("*"))
    checkpoint, control, data, pool, schedule, protocol, probes = load_assets()
    model = model_from_checkpoint(checkpoint).float().train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    optimizer.load_state_dict(checkpoint["optimizer"])
    config = read_json(OUT / "training_config.json")
    random.seed(401)
    np.random.seed(401)
    torch.manual_seed(401)
    fields = [
        "global_step", "source_schedule_row", "pair_ids", "total_loss", "reconstruction_loss", "metric_loss",
        "variance_loss", "equivariance_loss", "mean_variance", "raw_metric_gradient_norm",
        "raw_equivariance_gradient_norm", "projected_metric_gradient_norm", "projected_equivariance_gradient_norm",
        "metric_equivariance_cosine_before", "metric_equivariance_cosine_after", "conflict", "encoder_total_norm_before_projection",
        "encoder_total_norm_after_projection", "global_gradient_norm_before_clip", "global_gradient_norm_after_clip",
        "gradient_clip_coefficient", "parameter_update_L2", "optimizer_step_calls", "Adam_step", "learning_rate",
        "update_seconds", "cumulative_update_seconds", "finite",
    ]
    checkpoints = []
    update_seconds = 0.0
    optimizer_step_calls = 0
    with (OUT / "training_log.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for step in range(101, 201):
            tic = time.monotonic()
            ids = schedule[step - 1]
            batch = pool["pairs"][ids].float()
            optimizer.zero_grad(set_to_none=True)
            before = [p.detach().clone() for p in model.parameters()]
            result = pcgrad_assign(model, batch)
            gradients = result["gradients"]
            cosine_before = cosine_grads(gradients["metric"], gradients["equivariance"])
            cosine_after = cosine_grads(result["projected_metric"], result["projected_equivariance"])
            encoder_before = float(norm_grads(result["original_encoder"]))
            encoder_after = float(norm_grads(result["projected_encoder"]))
            global_before = float(torch.sqrt(sum(p.grad.square().sum() for p in model.parameters())))
            clip_return = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0, error_if_nonfinite=True))
            global_after = float(torch.sqrt(sum(p.grad.square().sum() for p in model.parameters())))
            clip_coefficient = min(1.0, 10.0 / (global_before + 1e-6))
            assert abs(clip_return - global_before) <= 2e-5 * max(1.0, global_before)
            optimizer.step()
            optimizer_step_calls += 1
            assert optimizer_step_calls == step - 100
            assert all(int(state["step"]) == step for state in optimizer.state.values())
            assert finite(model.state_dict()) and finite(optimizer.state_dict())
            update = float(sum((p.detach() - old).square().sum() for p, old in zip(model.parameters(), before)).sqrt())
            elapsed = time.monotonic() - tic
            update_seconds += elapsed
            parts = result["parts"]
            row = {
                "global_step": step, "source_schedule_row": step - 1, "pair_ids": json.dumps(ids.tolist(), separators=(",", ":")),
                "total_loss": float(result["total"].detach()), "reconstruction_loss": float(parts["reconstruction"].detach()),
                "metric_loss": float(parts["metric"].detach()), "variance_loss": float(parts["variance_floor"].detach()),
                "equivariance_loss": float(parts["equivariance"].detach()), "mean_variance": float(parts["mean_variance"].detach()),
                "raw_metric_gradient_norm": float(norm_grads(gradients["metric"])),
                "raw_equivariance_gradient_norm": float(norm_grads(gradients["equivariance"])),
                "projected_metric_gradient_norm": float(norm_grads(result["projected_metric"])),
                "projected_equivariance_gradient_norm": float(norm_grads(result["projected_equivariance"])),
                "metric_equivariance_cosine_before": cosine_before, "metric_equivariance_cosine_after": cosine_after,
                "conflict": result["conflict"], "encoder_total_norm_before_projection": encoder_before,
                "encoder_total_norm_after_projection": encoder_after, "global_gradient_norm_before_clip": global_before,
                "global_gradient_norm_after_clip": global_after, "gradient_clip_coefficient": clip_coefficient,
                "parameter_update_L2": update, "optimizer_step_calls": optimizer_step_calls, "Adam_step": step,
                "learning_rate": optimizer.param_groups[0]["lr"], "update_seconds": elapsed,
                "cumulative_update_seconds": update_seconds, "finite": True,
            }
            writer.writerow(row)
            f.flush()
            if step in {125, 150, 175, 200}:
                print("TRAIN", step, "loss", row["total_loss"], "raw_cos", cosine_before, "projected_cos", cosine_after, flush=True)
            if step in {150, 200}:
                checkpoints.append(save_checkpoint(step, model, optimizer, schedule, config, update_seconds))
    assert optimizer_step_calls == 100 and all(int(state["step"]) == 200 for state in optimizer.state.values())

    fixed = fixed_batches(pool)
    evaluation = base.evaluate(200, model, data, probes, fixed, protocol)
    control_model = model_from_checkpoint(control).float().eval()
    bucket_rows = probe_buckets(control_model, probes, "Control") + probe_buckets(model, probes, "PCGrad")
    write_csv("raw/rotation_bucket_step200.csv", bucket_rows)
    logs = list(csv.DictReader((OUT / "training_log.csv").open()))
    write_csv("gradient_projection_statistics.csv", [{k: row[k] for k in [
        "global_step", "raw_metric_gradient_norm", "raw_equivariance_gradient_norm", "projected_metric_gradient_norm",
        "projected_equivariance_gradient_norm", "metric_equivariance_cosine_before", "metric_equivariance_cosine_after",
        "conflict", "encoder_total_norm_before_projection", "encoder_total_norm_after_projection",
        "global_gradient_norm_before_clip", "global_gradient_norm_after_clip", "gradient_clip_coefficient"
    ]} for row in logs])
    write_json("checkpoint_manifest.json", {
        "source_step100": {"path": str(CP100), "sha256": sha(CP100), "read_only": True},
        "control_step200": {"path": str(BASE200), "sha256": sha(BASE200), "read_only": True, "retrained": False},
        "treatment": checkpoints,
        "all_independently_loadable": True,
        "global_step": 200,
        "new_optimizer_updates": optimizer_step_calls,
        "no_post200_updates": True,
    })
    write_json("audit/run_completion.json", {
        "completed": True, "start_step": 100, "global_step": 200, "optimizer_updates": optimizer_step_calls,
        "optimizer_step_calls": optimizer_step_calls, "pair_exposures": 9600, "endpoint_exposures": 19200,
        "CPU_update_seconds": update_seconds, "GPU_used": False, "test_used": False, "3DGS_run": False,
        "no_post200_updates": True, "final_checkpoint_sha256": checkpoints[-1]["sha256"],
    })
    print("COMPLETE global200 exactly100updates", update_seconds, "CPU seconds", flush=True)


if __name__ == "__main__":
    try:
        if sys.argv[1:] == ["preflight"]:
            preflight()
        elif len(sys.argv) == 3 and sys.argv[1] == "verify":
            verify_checkpoint(Path(sys.argv[2]))
        elif sys.argv[1:] == ["train"]:
            train()
        else:
            raise SystemExit("usage: pilot.py preflight|train|verify CHECKPOINT")
    except Exception as error:
        import traceback
        interruption = OUT / "audit/interruption.json"
        if not interruption.exists():
            with interruption.open("x") as f:
                json.dump({"error": repr(error), "traceback": traceback.format_exc(), "stopped": True, "no_auto_retry": True}, f, indent=2)
                f.write("\n")
        raise
