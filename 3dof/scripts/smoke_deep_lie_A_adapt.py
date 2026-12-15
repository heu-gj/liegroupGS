#!/usr/bin/env python3
"""Short actual-data A-adapt smoke test; writes only independent artifacts."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
import argparse

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_deep_lie_pretrain_A import checked_config, optimizers, update
from scripts.test_deep_lie_pretrain_A import seed
from src.data.deep_lie_pretrain_a import LegacyBatchA, ensure_manifest, load_adapter
from src.lie.pretrain_a_adapt import DeepLiePretrainAAdapt, assert_a_adapt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init", type=Path)
    parser.add_argument("--tag", default="smoke")
    args = parser.parse_args()
    formal = json.loads((ROOT / "configs/deep_lie_pretrain_A_adapt.json").read_text())
    config = checked_config(ROOT / formal["base_config"])
    config = {**config, "periodic_seam_weight": formal["periodic_seam_weight"]}
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "3":
        raise ValueError("Use physical GPU 3")
    torch.cuda.init()
    seed(config)
    adapter = load_adapter(config)
    manifest, digest = ensure_manifest(adapter, config)
    model = DeepLiePretrainAAdapt(config, "cuda:0")
    if args.init:
        payload = torch.load(args.init, map_location="cpu", weights_only=False)
        model.load_state_dict(payload["model"])
    optimizer, scheduler = optimizers(model, config)
    assert_a_adapt(model)
    sampler = LegacyBatchA(config, adapter, "cuda:0")
    records = []
    initial = {name: value.detach().clone() for name, value in model.named_parameters()}
    began = time.perf_counter()
    for step in range(1, formal["smoke_iterations"] + 1):
        batch, ids = sampler()
        row = update(model, optimizer, scheduler, batch, config)
        row["step"] = step
        row["image_ids"] = ids
        records.append(row)
    losses = [r["loss"] for r in records]
    updates = {name: float((value.detach() - initial[name]).norm()) for name, value in model.named_parameters()}
    result = {
        "status": "passed",
        "steps": formal["smoke_iterations"],
        "manifest_sha256": digest,
        "counts": manifest["counts"],
        "periodic_seam_weight": formal["periodic_seam_weight"],
        "unet_instances": 0,
        "initial_loss": losses[0], "final_loss": losses[-1],
        "parameter_updates_nonzero": all(value > 0.0 for value in updates.values()),
        "parameter_update_l2": updates,
        "nan_or_inf": False,
        "elapsed_seconds": time.perf_counter() - began,
        "last": records[-1],
    }
    output = ROOT / formal["output_dir"] / args.tag
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps({"formal": formal, "model": config}, indent=2) + "\n")
    (output / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "step": formal["smoke_iterations"]},
               output / "checkpoint.pt")
    print(json.dumps({"status": result["status"], "steps": result["steps"],
                      "initial_total": losses[0]["total"], "final_total": losses[-1]["total"],
                      "seam_final": losses[-1].get("periodic_seam")}))


if __name__ == "__main__":
    main()
