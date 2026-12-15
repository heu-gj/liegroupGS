#!/usr/bin/env python3
"""Step 12: train Pose Encoder, direct pose baseline, and D_psi readout."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time

import cv2
import imageio.v2 as imageio
import numpy as np
import skimage
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.train_deep_lie_A import validation_data
from src.data.deep_lie_pretrain_a import ensure_manifest, load_adapter, sha256
from src.lie.pretrain_a_adapt import DeepLiePretrainAAdapt
from src.pose_encoder import (
    ContinuousPoseDecoder,
    DirectPoseEncoder,
    LegacySingleSceneBackbone,
    decode_pose,
    pose_loss,
    pose_metrics,
)


def write_json(path: Path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def seed(config):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    random.seed(config["seed_python"])
    np.random.seed(config["seed_numpy"])
    torch.manual_seed(config["seed_torch"])
    torch.cuda.manual_seed_all(config["seed_torch"])


def load_rgb(path: str, width: int, height: int) -> torch.Tensor:
    image = imageio.imread(path)[:, :, :3]
    image = skimage.img_as_float32(image)
    image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    image = (image - 0.5) * 2.0
    return torch.from_numpy(image).permute(2, 0, 1).contiguous()


def load_train_cache(manifest, config, output):
    cache = output / "train_cache.pt"
    if cache.exists():
        value = torch.load(cache, map_location="cpu", weights_only=False)
        return value["images"], value["poses"], value["ids"]
    images, poses, ids = [], [], []
    for row in manifest["records"]:
        images.append(load_rgb(row["image_path"], config["image_width"], config["image_height"]))
        poses.append([row["x"], row["z"], row["yaw_degree"]])
        ids.append(row["image_id"])
    value = {"images": torch.stack(images), "poses": torch.tensor(poses, dtype=torch.float32), "ids": ids}
    torch.save(value, cache)
    return value["images"], value["poses"], value["ids"]


def pose_targets(poses, rep_config):
    spacing = poses.new_tensor([rep_config["x_location_length"], rep_config["y_location_length"]])
    location = poses[:, :2] / spacing
    angle = poses[:, 2] / (180.0 / rep_config["grid_num"])
    grid_loc = torch.floor(location).clamp(0, rep_config["x_location_num"]).long()
    grid_angle = torch.floor(angle).clamp(0, 2 * rep_config["grid_num"]).long()
    return {"grid_loc": grid_loc, "rest_loc": location - grid_loc.to(location.dtype),
            "grid_angle": grid_angle, "rest_angle": angle - grid_angle.to(angle.dtype)}


@torch.no_grad()
def codes_from_poses(rep_model, poses, rep_config, chunk=1024):
    rep_model.eval()
    location, view = rep_model.representation.normalized_codes()
    b_rot, b_loc, _ = rep_model.representation.build_generators()
    locations, views = [], []
    for start in range(0, len(poses), chunk):
        target = pose_targets(poses[start:start + chunk].cuda(), rep_config)
        vv, ll = rep_model.code_pair(target, location, view, b_rot, b_loc)
        locations.append(ll.cpu())
        views.append(vv.cpu())
    return torch.cat(locations), torch.cat(views)


def batch_indices(generator, count, batch_size, device="cpu"):
    return torch.randint(count, (batch_size,), generator=generator, device=device)


def code_metrics(pred_loc, pred_view, target_loc, target_view):
    return {"location_mse": float(F.mse_loss(pred_loc, target_loc)),
            "view_mse": float(F.mse_loss(pred_view, target_view))}


@torch.no_grad()
def evaluate_encoder(model, images, target_loc, target_view, poses, batch_size):
    model.eval()
    locs, views = [], []
    for start in range(0, len(images), batch_size):
        loc, view = model(images[start:start + batch_size].cuda())
        locs.append(loc.cpu()); views.append(view.cpu())
    loc, view = torch.cat(locs), torch.cat(views)
    metrics = code_metrics(loc, view, target_loc, target_view)
    metrics["location_variance_sum"] = float((loc - loc.mean(0)).square().mean(0).sum())
    metrics["view_variance_sum"] = float((view - view.mean(0)).square().mean(0).sum())
    metrics["location_norm_mean"] = float(loc.reshape(len(loc), 6, 16).norm(dim=-1).mean())
    metrics["view_norm_mean"] = float(view.norm(dim=-1).mean())
    return metrics, loc, view


@torch.no_grad()
def evaluate_direct(model, images, poses, batch_size):
    model.eval()
    predictions = []
    for start in range(0, len(images), batch_size):
        predictions.append(model(images[start:start + batch_size].cuda()).cpu())
    prediction = torch.cat(predictions)
    result = pose_metrics(prediction, poses)
    result["pose_loss"] = float(pose_loss(prediction, poses))
    return result, prediction


@torch.no_grad()
def evaluate_decoder(decoder, codes, poses, batch_size):
    decoder.eval()
    predictions = []
    for start in range(0, len(codes), batch_size):
        predictions.append(decoder(codes[start:start + batch_size].cuda()).cpu())
    prediction = torch.cat(predictions)
    metrics = pose_metrics(prediction, poses)
    metrics["pose_loss"] = float(pose_loss(prediction, poses))
    return metrics, prediction


def checkpoint(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def code_pose_gradient_audit(rep_model, rep_config):
    rep_model.eval()
    pose = torch.tensor([[0.37, 0.91, 37.0]], device="cuda:0", requires_grad=True)
    target = pose_targets(pose, rep_config)
    location, view = rep_model.representation.normalized_codes()
    b_rot, b_loc, _ = rep_model.representation.build_generators()
    vv, ll = rep_model.code_pair(target, location, view, b_rot, b_loc)
    code = torch.cat((ll, vv), dim=-1)
    probe = torch.linspace(-0.8, 0.9, code.shape[-1], device="cuda:0")
    loss = (code * probe).sum()
    grad = torch.autograd.grad(loss, pose)[0]
    finite_difference = []
    for axis, eps in ((0, 1e-2), (0, 1e-3), (0, 1e-4),
                      (1, 1e-2), (1, 1e-3), (1, 1e-4),
                      (2, 1e-2), (2, 1e-3), (2, 1e-4)):
        plus = pose.detach().clone(); minus = pose.detach().clone()
        plus[:, axis] += eps; minus[:, axis] -= eps
        with torch.no_grad():
            p0 = pose_targets(plus, rep_config); m0 = pose_targets(minus, rep_config)
            pv, pl = rep_model.code_pair(p0, location, view, b_rot, b_loc)
            mv, ml = rep_model.code_pair(m0, location, view, b_rot, b_loc)
            fd = (((torch.cat((pl, pv), -1) - torch.cat((ml, mv), -1)) / (2 * eps)) * probe).sum()
        finite_difference.append({"axis": ("x", "z", "yaw")[axis], "epsilon": eps,
                                  "autograd": float(grad[0, axis]), "finite_difference": float(fd),
                                  "absolute_error": float((grad[0, axis] - fd).abs()),
                                  "sign_agreement": bool(grad[0, axis] * fd >= 0)})
    return {"pose": pose.detach().cpu().tolist(), "output_grad_fn": type(code.grad_fn).__name__,
            "gradient": grad.detach().cpu().tolist(), "finite": bool(torch.isfinite(grad).all()),
            "nonzero": bool((grad.abs() > 1e-10).any()), "finite_difference": finite_difference}


def main(args):
    formal = json.loads(args.config.read_text())
    output = ROOT / formal["output_dir"]
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {output}")
    output.mkdir(parents=True, exist_ok=True)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "3" or os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise ValueError("Use physical GPU 3 with PCI_BUS_ID; logical device is cuda:0")
    torch.cuda.init()
    seed(formal)
    rep_dir = ROOT / "outputs/DeepLie_Pretrain/step11B_A_adapt/formal_A_adapt_full_v1"
    rep_record = json.loads((rep_dir / "config.json").read_text())
    rep_config = rep_record["model"]
    rep_checkpoint = ROOT / formal["representation_checkpoint"]
    manifest, manifest_digest = ensure_manifest(load_adapter(rep_config), rep_config)
    if manifest_digest != sha256(ROOT / formal["manifest_path"]):
        raise ValueError("Manifest digest mismatch")
    adapter = load_adapter(rep_config)
    val_images, val_poses, val_receipt = validation_data(adapter, manifest, rep_config, output)
    train_images, train_poses, train_ids = load_train_cache(manifest, formal, output)
    rep_model = DeepLiePretrainAAdapt(rep_config, "cuda:0")
    rep_payload = torch.load(rep_checkpoint, map_location="cpu", weights_only=False)
    rep_model.load_state_dict(rep_payload["model"])
    for parameter in rep_model.parameters():
        parameter.requires_grad_(False)
    rep_model.eval()
    train_loc, train_view = codes_from_poses(rep_model, train_poses, rep_config)
    val_loc, val_view = codes_from_poses(rep_model, val_poses, rep_config)
    torch.save({"location": train_loc, "view": train_view, "poses": train_poses, "ids": train_ids}, output / "train_targets.pt")
    torch.save({"location": val_loc, "view": val_view, "poses": val_poses}, output / "val_targets.pt")
    write_json(output / "provenance.json", {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "representation_checkpoint": str(rep_checkpoint),
        "representation_checkpoint_sha256": sha256(rep_checkpoint),
        "manifest_sha256": manifest_digest,
        "counts": manifest["counts"],
        "validation": val_receipt,
        "test_used_for_training_or_selection": False,
        "architecture": "legacy five-layer CNN with single-scene affine parameters",
        "baseline": "same backbone capacity, direct x/z plus periodic yaw regression",
    })
    train_images = train_images.contiguous()
    val_images = val_images.contiguous()
    encoder = LegacySingleSceneBackbone().cuda()
    direct = DirectPoseEncoder().cuda()
    opt_encoder = torch.optim.Adam(encoder.parameters(), lr=formal["lr"], betas=(formal["beta1"], formal["beta2"]))
    opt_direct = torch.optim.Adam(direct.parameters(), lr=formal["lr"], betas=(formal["beta1"], formal["beta2"]))
    sch_encoder = torch.optim.lr_scheduler.StepLR(opt_encoder, formal["scheduler_step_size"], formal["scheduler_gamma"])
    sch_direct = torch.optim.lr_scheduler.StepLR(opt_direct, formal["scheduler_step_size"], formal["scheduler_gamma"])
    generator = torch.Generator().manual_seed(formal["seed_torch"])
    history, best_code, best_direct = [], float("inf"), float("inf")
    began = time.perf_counter()
    train_log = (output / "pose_encoder_train.jsonl").open("w")
    try:
        for step in range(1, formal["pose_encoder_steps"] + 1):
            idx = batch_indices(generator, len(train_images), formal["batch_size"])
            images = train_images[idx].cuda(non_blocking=True)
            target_loc, target_view = train_loc[idx].cuda(), train_view[idx].cuda()
            poses = train_poses[idx].cuda()
            encoder.train(); direct.train()
            opt_encoder.zero_grad(set_to_none=True)
            pred_loc, pred_view = encoder(images)
            code_loss = F.mse_loss(pred_loc, target_loc) + F.mse_loss(pred_view, target_view)
            code_loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), formal["gradient_clip_norm"], error_if_nonfinite=True)
            opt_encoder.step(); sch_encoder.step()
            opt_direct.zero_grad(set_to_none=True)
            direct_loss = pose_loss(direct(images), poses)
            direct_loss.backward()
            torch.nn.utils.clip_grad_norm_(direct.parameters(), formal["gradient_clip_norm"], error_if_nonfinite=True)
            opt_direct.step(); sch_direct.step()
            if not (torch.isfinite(code_loss) and torch.isfinite(direct_loss)):
                raise FloatingPointError("Nonfinite Step 12 training loss")
            row = {"step": step, "code_loss": float(code_loss), "direct_pose_loss": float(direct_loss),
                   "learning_rate": sch_encoder.get_last_lr()[0]}
            train_log.write(json.dumps(row) + "\n")
            if step % formal["log_every"] == 0:
                train_log.flush()
                print(json.dumps(row), flush=True)
            if step % formal["validate_every"] == 0 or step == formal["pose_encoder_steps"]:
                code_val, _, _ = evaluate_encoder(encoder, val_images, val_loc, val_view, val_poses, formal["batch_size"])
                direct_val, _ = evaluate_direct(direct, val_images, val_poses, formal["batch_size"])
                row.update({"validation": code_val, "direct_validation": direct_val})
                history.append(row)
                score = code_val["location_mse"] + code_val["view_mse"]
                if score < best_code:
                    best_code = score
                    checkpoint(output / "checkpoint_pose_encoder_best.pt", {"model": encoder.state_dict(), "step": step, "validation": code_val, "manifest_sha256": manifest_digest})
                if direct_val["pose_loss"] < best_direct:
                    best_direct = direct_val["pose_loss"]
                    checkpoint(output / "checkpoint_direct_pose_best.pt", {"model": direct.state_dict(), "step": step, "validation": direct_val, "manifest_sha256": manifest_digest})
                checkpoint(output / "checkpoint_latest.pt", {"encoder": encoder.state_dict(), "direct": direct.state_dict(), "optimizer_encoder": opt_encoder.state_dict(), "optimizer_direct": opt_direct.state_dict(), "scheduler_encoder": sch_encoder.state_dict(), "scheduler_direct": sch_direct.state_dict(), "step": step, "generator": generator.get_state(), "history": history, "manifest_sha256": manifest_digest})
                write_json(output / "validation_log.json", history)
                print(json.dumps({"validation_step": step, "code_val": code_val, "direct_val": direct_val}), flush=True)
    finally:
        train_log.close()
    checkpoint(output / "checkpoint_pose_encoder_final.pt", {"model": encoder.state_dict(), "step": formal["pose_encoder_steps"], "manifest_sha256": manifest_digest})
    checkpoint(output / "checkpoint_direct_pose_final.pt", {"model": direct.state_dict(), "step": formal["pose_encoder_steps"], "manifest_sha256": manifest_digest})
    best_encoder = LegacySingleSceneBackbone().cuda()
    best_encoder.load_state_dict(torch.load(output / "checkpoint_pose_encoder_best.pt", map_location="cuda:0", weights_only=False)["model"])
    best_direct_model = DirectPoseEncoder().cuda()
    best_direct_model.load_state_dict(torch.load(output / "checkpoint_direct_pose_best.pt", map_location="cuda:0", weights_only=False)["model"])
    train_code_val, train_pred_loc, train_pred_view = evaluate_encoder(best_encoder, train_images, train_loc, train_view, train_poses, formal["batch_size"])
    val_code_val, val_pred_loc, val_pred_view = evaluate_encoder(best_encoder, val_images, val_loc, val_view, val_poses, formal["batch_size"])
    train_direct, _ = evaluate_direct(best_direct_model, train_images, train_poses, formal["batch_size"])
    val_direct, _ = evaluate_direct(best_direct_model, val_images, val_poses, formal["batch_size"])
    target_train_code = torch.cat((train_loc, train_view), -1)
    target_val_code = torch.cat((val_loc, val_view), -1)
    decoder = ContinuousPoseDecoder().cuda()
    opt_decoder = torch.optim.Adam(decoder.parameters(), lr=formal["lr"], betas=(formal["beta1"], formal["beta2"]))
    sch_decoder = torch.optim.lr_scheduler.StepLR(opt_decoder, formal["scheduler_step_size"], formal["scheduler_gamma"])
    decoder_history, best_decoder = [], float("inf")
    for step in range(1, formal["decoder_steps"] + 1):
        idx = batch_indices(generator, len(target_train_code), formal["batch_size"])
        code = target_train_code[idx].cuda(); pose = train_poses[idx].cuda()
        opt_decoder.zero_grad(set_to_none=True)
        loss = pose_loss(decoder(code), pose)
        loss.backward(); torch.nn.utils.clip_grad_norm_(decoder.parameters(), formal["gradient_clip_norm"], error_if_nonfinite=True)
        opt_decoder.step(); sch_decoder.step()
        if step % formal["validate_every"] == 0 or step == formal["decoder_steps"]:
            target_val_metric, _ = evaluate_decoder(decoder, target_val_code, val_poses, formal["batch_size"])
            pred_val_metric, _ = evaluate_decoder(decoder, torch.cat((val_pred_loc, val_pred_view), -1), val_poses, formal["batch_size"])
            decoder_history.append({"step": step, "train_loss": float(loss), "target_val": target_val_metric, "encoder_val": pred_val_metric})
            if target_val_metric["pose_loss"] < best_decoder:
                best_decoder = target_val_metric["pose_loss"]
                checkpoint(output / "checkpoint_pose_decoder_best.pt", {"model": decoder.state_dict(), "step": step, "target_val": target_val_metric})
    decoder.load_state_dict(torch.load(output / "checkpoint_pose_decoder_best.pt", map_location="cuda:0", weights_only=False)["model"])
    decoder_target_val, target_pred = evaluate_decoder(decoder, target_val_code, val_poses, formal["batch_size"])
    decoder_encoder_val, encoder_pose_pred = evaluate_decoder(decoder, torch.cat((val_pred_loc, val_pred_view), -1), val_poses, formal["batch_size"])
    decoder_train, _ = evaluate_decoder(decoder, target_train_code, train_poses, formal["batch_size"])
    gradient_audit = code_pose_gradient_audit(rep_model, rep_config)
    boundary_poses = torch.tensor([[0.37, 0.91, a] for a in (358.0, 359.0, 0.0, 1.0, 2.0, 360.0)], dtype=torch.float32)
    boundary_loc, boundary_view = codes_from_poses(rep_model, boundary_poses, rep_config)
    boundary_code_l2 = torch.linalg.vector_norm(torch.cat((boundary_loc, boundary_view), -1)[1:] - torch.cat((boundary_loc, boundary_view), -1)[:-1], dim=-1).tolist()
    summary = {
        "status": "completed", "pose_encoder_steps": formal["pose_encoder_steps"], "decoder_steps": formal["decoder_steps"],
        "elapsed_seconds": time.perf_counter() - began, "manifest_sha256": manifest_digest,
        "train_counts": manifest["counts"], "validation": val_receipt,
        "representation_checkpoint": str(rep_checkpoint), "representation_checkpoint_sha256": sha256(rep_checkpoint),
        "pose_encoder_validation": val_code_val, "direct_pose_baseline_validation": val_direct,
        "pose_encoder_train_metrics": train_code_val, "direct_pose_baseline_train_metrics": train_direct,
        "decoder_target_code_validation": decoder_target_val, "decoder_encoder_code_validation": decoder_encoder_val,
        "decoder_target_code_train": decoder_train, "gradient_audit": gradient_audit,
        "code_variance": {"target_train_location": float(train_loc.var()), "target_train_view": float(train_view.var()), "encoder_val_location": val_code_val["location_variance_sum"], "encoder_val_view": val_code_val["view_variance_sum"]},
        "yaw_boundary_target_code_adjacent_l2": boundary_code_l2,
        "yaw_boundary_target_code_0_to_360_l2": float(torch.linalg.vector_norm(torch.cat((boundary_loc, boundary_view), -1)[2] - torch.cat((boundary_loc, boundary_view), -1)[5])),
        "no_test_used": True, "nan_or_inf_detected": False,
        "pose_encoder_collapsed": val_code_val["location_variance_sum"] < 1e-6 or val_code_val["view_variance_sum"] < 1e-6,
        "decoder_frozen_for_encoder_evaluation": True,
        "joint_3dgs_trained": False,
        "a_v1_modified": False,
    }
    write_json(output / "decoder_validation_log.json", decoder_history)
    checkpoint(output / "checkpoint_pose_decoder_final.pt", {"model": decoder.state_dict(), "step": formal["decoder_steps"]})
    checkpoint(output / "step12_frozen_interface.pt", {"pose_encoder": best_encoder.state_dict(), "representation_checkpoint": str(rep_checkpoint), "representation_checkpoint_sha256": sha256(rep_checkpoint), "manifest_sha256": manifest_digest, "code_dim": 192, "pose_dim": 3})
    write_json(output / "summary.json", summary)
    print(json.dumps({"status": "completed", "pose_encoder_val": val_code_val, "direct_val": val_direct, "decoder_encoder_val": decoder_encoder_val, "elapsed_seconds": summary["elapsed_seconds"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/step12_pose_encoder.json")
    main(parser.parse_args())
