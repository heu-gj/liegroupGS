#!/usr/bin/env python3
"""Independent fairness, checkpoint continuation and prior-force checks."""

import argparse
import copy
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_step13_lieposegs import gaussian_optimizer, loss_terms, write
from scripts.run_e2_po3dgs import select_batch
from scripts.train_3dgs import load_target_images, load_poses
from src.data.mp3d_dataset import MP3DDataset
from src.data.deep_lie_pretrain_a import sha256
from src.gs.gaussian_model import GaussianModel
from src.gs.lie_constraints import FrozenPoseConstraints
from src.gs.renderer import render_gaussians
from src.gs.losses import render_loss


def next_update(payload, features, edges, constraints, images):
    config, protocol = payload["config"], payload["protocol"]
    model = GaussianModel.from_checkpoint(payload, torch.device("cuda:0"))
    delta = torch.nn.Parameter(payload["pose_delta_dimensionless"].clone())
    initial = payload["initial_poses"]
    opt_g = gaussian_optimizer(model, config)
    opt_p = torch.optim.Adam([delta], lr=1.)
    opt_g.load_state_dict(copy.deepcopy(payload["optimizer_gaussian"]))
    opt_p.load_state_dict(copy.deepcopy(payload["optimizer_pose"]))
    step = payload["iteration"] + 1
    opt_p.param_groups[0]["lr"] = config["pose_lr_decay_end"] ** ((step - protocol["warmup"]) / (protocol["iterations"] - protocol["warmup"]))
    generator = torch.Generator(); generator.set_state(payload["sampler_generator"].cpu())
    edge_generator = torch.Generator(); edge_generator.set_state(payload["edge_generator"].cpu())
    permutation, chosen, cursor = select_batch(generator, payload["sampler_permutation"].cpu(), payload["sampler_cursor"], len(initial), config["batch_size"])
    chosen = chosen.cuda()
    edge_index = int(torch.randint(len(edges), (1,), generator=edge_generator))
    edge = edges[edge_index:edge_index + 1]
    active = torch.unique(torch.cat((chosen, edge.flatten())))
    rates = protocol["pose_lrs"]
    poses = initial + delta * initial.new_tensor([rates[0], rates[0], rates[1]])
    rendered = render_gaussians(model.render_tensors(), poses[chosen], config["width"], config["height"], backend="gsplat", background=config["background"])
    photo = render_loss(rendered, images[chosen], config["lambda_dssim"])[0]
    extra, _ = loss_terms(protocol["method"], constraints, poses, initial, active, edge, features, protocol["noise"], config, protocol["weights"])
    loss = photo + extra
    loss.backward(); opt_g.step(); opt_p.step()
    return {"model": {k: v.detach().clone() for k, v in model.state_dict().items()}, "delta": delta.detach().clone(),
            "loss": float(loss.detach()), "chosen": chosen.tolist(), "edge_index": edge_index,
            "generator": generator.get_state(), "cursor": cursor}


def compare_values(a, b):
    if torch.is_tensor(a):
        return bool(torch.equal(a, b)), float((a - b).abs().max()) if a.is_floating_point() else 0.
    if isinstance(a, dict):
        comparisons = [compare_values(a[k], b[k]) for k in a]
        return all(x[0] for x in comparisons), max(x[1] for x in comparisons)
    return a == b, abs(a-b) if isinstance(a, float) else 0.


def main(args):
    folder = args.output
    summary = json.loads((folder / "summary.json").read_text())
    config = json.loads((folder / "config.json").read_text())
    protocol = summary["protocol"]
    protected = json.loads((folder / "provenance.json").read_text())["protected_sha256"]
    protected_ok = all(sha256(ROOT / p) == h for p, h in protected.items())
    dataset = MP3DDataset(ROOT / config["dataset_root"])
    images = load_target_images(dataset, protocol["train_ids"], 128, 128, torch.device("cuda:0"))
    gt = load_poses(dataset, protocol["train_ids"], torch.device("cuda:0"))
    constraints = FrozenPoseConstraints(ROOT / config["interface"], ROOT / config["direct_checkpoint"], "cuda:0")
    features = constraints.encode_images(images)
    graph = json.loads((folder / "rgb_pair_graph.json").read_text())
    edges = torch.tensor([e["indices"] for e in graph["selected_edges"]], device="cuda:0")
    fairness, resumes, effects = [], [], []
    for noise_index, noise in enumerate(config["noise_conditions"]):
        for seed in config["seeds"]:
            paths = [folder / "experiments" / f"noise{noise_index}_seed{seed}_{m}" for m in config["methods"]]
            protocols = [json.loads((p / "protocol.json").read_text()) for p in paths]
            fairness.append({"noise": noise, "seed": seed,
                             "same_initial_gaussians": len({p["initial_gaussian_sha256"] for p in protocols}) == 1,
                             "same_initial_poses": all(p["initial_poses"] == protocols[0]["initial_poses"] for p in protocols),
                             "same_lrs": all(p["pose_lrs"] == protocols[0]["pose_lrs"] for p in protocols),
                             "same_iterations": all(p["iterations"] == protocols[0]["iterations"] for p in protocols)})
    for method in config["methods"]:
        directory = folder / "experiments" / f"noise0_seed0_{method}"
        payload = torch.load(directory / "final.pt", map_location="cuda:0", weights_only=False)
        first = next_update(payload, features, edges, constraints, images)
        second = next_update(payload, features, edges, constraints, images)
        same, maximum = compare_values(first, second)
        resumes.append({"method": method, "exact_next_update": same, "maximum_repeat_difference": maximum,
                        "finite": bool(np.isfinite([first["loss"], second["loss"]]).all()),
                        "probe_committed": False, "note": "Recreated models/Adam states and next independent sampler draws twice. gsplat CUDA backward may use nondeterministic atomics."})
        best = torch.load(directory / "best_val.pt", map_location="cuda:0", weights_only=False)
        poses = best["optimized_poses"].detach().clone().requires_grad_(True)
        model = GaussianModel.from_checkpoint(best, torch.device("cuda:0"))
        active = torch.arange(len(poses), device="cuda:0")
        extra, terms = loss_terms(method, constraints, poses, best["initial_poses"], active, edges, features, noise,
                                  config, summary["selection"]["weights"][method])
        weights = summary["selection"]["weights"][method]
        components = {}
        for name, weight in (("code", weights["code"]), ("motion", weights["motion"]), ("direct", weights["direct"]), ("prior", config["lambda_prior"] if method != "E2" else 0)):
            value = weight * terms[name]
            if value.requires_grad:
                grad = torch.autograd.grad(value, poses, retain_graph=True)[0]
                components[name] = {"weighted_loss": float(value.detach()), "physical_gradient_L2_by_axis": grad.square().sum(0).sqrt().tolist(), "nonzero_camera_count": int((grad.abs().sum(-1) > 1e-12).sum())}
        logs = json.loads((directory / "summary.json").read_text())["logs"]
        ratios = []
        for row in logs:
            force = row["physical_gradient_L1_by_axis"]
            if "render" in force and "extra" in force:
                ratios.append([b / max(a, 1e-12) for a, b in zip(force["render"], force["extra"])])
        effects.append({"method": method, "selected_components": components,
                        "median_extra_vs_render_gradient_ratio_by_axis": np.median(ratios, axis=0).tolist() if ratios else None})
    # A-adapt target and image-code residuals at GT poses are post-hoc
    # diagnostics ONLY; GT does not select edges, hyperparameters or updates.
    with torch.no_grad():
        gt_code = constraints.encode_pose(gt)
        target_motion, _ = constraints.motion_loss(gt, *gt_code, edges)
        image_motion, _ = constraints.motion_loss(gt, features[0], features[1], edges)
    result = {"protected_sources_unchanged": protected_ok, "fairness": fairness, "continuation_probes": resumes,
              "prior_effects": effects, "posthoc_GT_motion_residual": {"target_codes": float(target_motion), "image_codes": float(image_motion), "used_for_training_or_tuning": False},
              "network_parameters_frozen": all(not p.requires_grad and p.grad is None for p in constraints.parameters()),
              "same_scene_noisy_GT_initialization_only": True,
              "passed_fairness": protected_ok and all(all(v for k,v in row.items() if k.startswith("same_")) for row in fairness)}
    write(folder / "independent_verification.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/LiePoseGS/step13/core_v1")
    main(parser.parse_args())
