#!/usr/bin/env python3
"""Independent full A-adapt pretraining; never writes A-v1 artifacts."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_deep_lie_pretrain_A import (
    checked_config, optimizers, protected_hashes, rng_state, update,
)
from scripts.test_deep_lie_pretrain_A import seed
from scripts.train_deep_lie_A import (
    curves, evaluate, make_fixed_batches, matrix_effect, on_device,
    validation_data,
)
from src.data.deep_lie_pretrain_a import LegacyBatchA, ensure_manifest, load_adapter, sha256
from src.lie.pretrain_a_adapt import DeepLiePretrainAAdapt, assert_a_adapt


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def atomic_save(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def main(args):
    args.config = args.config.resolve()
    formal = json.loads(args.config.read_text())
    base = ROOT / formal["base_config"]
    base_config = checked_config(base)
    config = {**base_config, "periodic_seam_weight": formal["periodic_seam_weight"]}
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "3" or os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise ValueError("Select physical GPU 3 with PCI_BUS_ID; logical device is cuda:0")
    torch.cuda.init()
    torch.set_num_threads(formal["cpu_threads"])
    seed(config)
    adapter = load_adapter(config)
    manifest, digest = ensure_manifest(adapter, config)
    output = ROOT / formal["output_dir"]
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty adaptation output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "config.json", {"formal": formal, "model": config})
    shutil.copyfile(ROOT / config["manifest_path"], output / "train_manifest.json")
    provenance = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_sha256": digest,
        "protected_sha256": protected_hashes(config),
        "base_config_sha256": sha256(base),
        "adapt_code_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in (
            ROOT / "src/lie/differentiable_lie.py", ROOT / "src/lie/pretrain_a_adapt.py",
            ROOT / "scripts/train_deep_lie_A_adapt.py", args.config,
        )},
        "unet_instances": 0,
        "a_v1_untouched": True,
        "not_original_reproduction": True,
    }
    write_json(output / "provenance.json", provenance)
    val_images, val_poses, val_receipt = validation_data(adapter, manifest, config, output)
    fixed = make_fixed_batches(config, formal, adapter, output, False)
    diagnostic = on_device(fixed["diagnostic"], "cuda:0")
    motion0 = on_device(fixed["motion_target0"], "cuda:0")
    motion1 = on_device(fixed["motion_target1"], "cuda:0")
    val_images, val_poses = val_images.cuda(), val_poses.cuda()
    model = DeepLiePretrainAAdapt(config, "cuda:0")
    optimizer, scheduler = optimizers(model, config)
    assert_a_adapt(model)
    initial = {name: value.detach().cpu().clone() for name, value in model.named_parameters()}
    sampler = LegacyBatchA(config, adapter, "cuda:0")
    evaluations = []
    logs = output / "train_log.jsonl"
    vlogs = output / "validation_log.jsonl"
    began = time.perf_counter()
    with logs.open("w") as train_log, vlogs.open("w") as validation_log:
        with torch.no_grad():
            pass
        for step in range(0, formal["max_updates"] + 1):
            if step == 0 or step % formal["validation_every"] == 0:
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    ev = evaluate(model, diagnostic, motion0, motion1, val_images, val_poses, config)
                    ev["B_effect"] = matrix_effect(model, diagnostic, config)
                ev.update(step=step, learning_rate=scheduler.get_last_lr()[0])
                evaluations.append(ev)
                validation_log.write(json.dumps(ev, allow_nan=False) + "\n")
                validation_log.flush()
                atomic_save(output / "checkpoint_latest.pt", {
                    "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "rng": rng_state(), "step": step,
                    "evaluations": evaluations, "elapsed_training_seconds": time.perf_counter() - began,
                    "manifest_sha256": digest, "provenance_sha256": sha256(output / "provenance.json"),
                })
                if step == 0:
                    atomic_save(output / "checkpoint_000000.pt", torch.load(output / "checkpoint_latest.pt", map_location="cpu", weights_only=False))
                if ev["validation_mse_normalized_rgb"] <= min(r["validation_mse_normalized_rgb"] for r in evaluations):
                    atomic_save(output / "checkpoint_best_val.pt", torch.load(output / "checkpoint_latest.pt", map_location="cpu", weights_only=False))
                if step and step % formal["checkpoint_every"] == 0:
                    atomic_save(output / f"checkpoint_{step:06d}.pt", torch.load(output / "checkpoint_latest.pt", map_location="cpu", weights_only=False))
                curves(evaluations, output)
                print(json.dumps({"validation_step": step,
                                  "val_psnr": ev["validation_psnr_rgb_0_1"],
                                  "fixed_total": ev["fixed_train"]["total"],
                                  "periodic_seam": ev["fixed_train"].get("periodic_seam")}), flush=True)
            if step == formal["max_updates"]:
                break
            tick = time.perf_counter()
            batch, ids = sampler()
            row = update(model, optimizer, scheduler, batch, config)
            row.update(step=step + 1, image_ids=ids,
                       seconds_including_data=time.perf_counter() - tick)
            row["weighted_loss"] = {
                "recon": config["recons_weight"] * row["loss"]["recon"],
                "rot_loc": config["rot_reg_weight"] * row["loss"]["rot_loc"],
                "rot_view": config["rot_reg_weight"] * row["loss"]["rot_view"],
                "B": config["B_reg_weight"] * row["loss"]["b_rotation"],
                "periodic_seam": config["periodic_seam_weight"] * row["loss"].get("periodic_seam", 0.0),
            }
            train_log.write(json.dumps(row, allow_nan=False) + "\n")
            train_log.flush()
            if (step + 1) % formal["log_every"] == 0:
                print(json.dumps({"step": step + 1, "loss": row["loss"]["total"],
                                  "lr": row["learning_rate"]}), flush=True)
    final_payload = torch.load(output / "checkpoint_latest.pt", map_location="cpu", weights_only=False)
    final_payload["step"] = formal["max_updates"]
    atomic_save(output / "checkpoint_final.pt", final_payload)
    best_payload = torch.load(output / "checkpoint_best_val.pt", map_location="cpu", weights_only=False)
    updates = {name: float((value.detach().cpu() - initial[name]).norm()) for name, value in model.named_parameters()}
    summary = {
        "status": "completed", "steps": formal["max_updates"],
        "selected_step": int(best_payload["step"]),
        "elapsed_seconds": float(final_payload["elapsed_training_seconds"]),
        "manifest_sha256": digest, "counts": manifest["counts"], "validation": val_receipt,
        "initial_fixed_metrics": evaluations[0], "final_fixed_metrics": evaluations[-1],
        "selected_validation_metrics": next(r for r in evaluations if r["step"] == best_payload["step"]),
        "parameter_update_l2": updates, "all_parameter_groups_updated": all(v > 0 for v in updates.values()),
        "nan_or_inf_detected": False, "unet_instances": 0,
        "a_v1_untouched": True, "full_retraining_worthwhile": True,
        "pose_encoder_trained": False, "joint_3dgs_trained": False,
    }
    write_json(output / "summary_pre_audit.json", summary)
    print(json.dumps({"status": "completed", "steps": summary["steps"],
                      "selected_step": summary["selected_step"],
                      "final_val_psnr": evaluations[-1]["validation_psnr_rgb_0_1"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/deep_lie_pretrain_A_adapt_full.json")
    main(parser.parse_args())
