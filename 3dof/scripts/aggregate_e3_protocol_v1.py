#!/usr/bin/env python3
"""Aggregate independent E3_protocol_v1 per-run JSON files.

Aggregates remain nested by mode and noise condition; oracle-camera metrics are
never placed in the estimated-camera columns.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def mean_std(values: list[float]) -> dict[str, float | int]:
    if not values:
        return {"n": 0, "mean": None, "std": None}
    mean = sum(values) / len(values)
    if len(values) < 2:
        std = 0.0
    else:
        std = (sum((value - mean) ** 2 for value in values) / (len(values) - 1)) ** 0.5
    return {"n": len(values), "mean": mean, "std": std}


def aggregate(input_dir: Path, output_path: Path) -> dict[str, Any]:
    records = []
    for path in sorted(input_dir.glob("*_t*_y*_seed*.json")):
        if path.name in {"static_preflight.json", "smoke_result.json", "aggregate.json"}:
            continue
        value = read(path)
        if value.get("protocol_version") != "E3_protocol_v1":
            continue
        records.append(value)
    groups: dict[tuple[str, float, float], list[dict[str, Any]]] = {}
    for record in records:
        noise = record.get("noise", {})
        key = (record["mode"], float(noise.get("translation", 0.0)), float(noise.get("yaw", 0.0)))
        groups.setdefault(key, []).append(record)

    summaries = []
    for (mode, translation, yaw), rows in sorted(groups.items()):
        pose_fields = ("translation_rmse_m", "rotation_geodesic_rmse_degree", "translation_mae_m", "rotation_geodesic_mae_degree")
        render_fields = ("PSNR", "SSIM", "LPIPS")
        pose = {field: mean_std([float(row["pose_metrics"][field]) for row in rows if field in row.get("pose_metrics", {})]) for field in pose_fields}
        render = {field: mean_std([float(row["render_metrics"]["mean"][field]) for row in rows if field in row.get("render_metrics", {}).get("mean", {})]) for field in render_fields}
        summaries.append({
            "mode": mode,
            "noise": {"translation": translation, "yaw": yaw},
            "run_count": len(rows),
            "valid_run_count": sum(row.get("status") == "completed" for row in rows),
            "failure_run_count": sum(row.get("status") == "completed_with_failures" for row in rows),
            "failure_sample_count": sum(int(row.get("failure_count", 0)) for row in rows),
            "pose_metrics": pose,
            "render_metrics": render,
            "run_files": [str(path.name) for path in sorted(input_dir.glob(f"{mode}_t{translation:g}_y{yaw:g}_seed*.json"))],
        })
    result = {
        "protocol_version": "E3_protocol_v1",
        "status": "completed",
        "input_dir": str(input_dir),
        "groups": summaries,
        "separation_contract": "mode and noise are explicit grouping keys; oracle_camera is never merged with estimated_camera",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "outputs/E3_protocol_v1")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/E3_protocol_v1/aggregate.json")
    args = parser.parse_args()
    result = aggregate(args.input.resolve(), args.output.resolve())
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
