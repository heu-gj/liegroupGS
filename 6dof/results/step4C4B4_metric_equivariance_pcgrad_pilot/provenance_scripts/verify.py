"""Final independent checks for Step4C4B-4; no model update."""
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path("/shares2/zhangqun/LiePoseGS")
OUT = ROOT / "6dof/outputs/MS_SE3_DeepLie/step4C4B4_metric_equivariance_pcgrad_pilot"

REQUIRED = [
    "preflight_report.md", "method_definition.md", "protocol_lock.json", "source_hashes.json", "training_config.json",
    "training_log.csv", "checkpoint_manifest.json", "gradient_conflict.csv", "gradient_projection_statistics.csv",
    "pose_reconstruction_comparison.csv", "equivariance_comparison.csv", "rotation_bucket_comparison.csv",
    "jacobian_comparison.csv", "rank_spectrum_comparison.csv", "baseline_vs_pcgrad.csv", "summary.json", "diagnosis.md",
    "audit/preflight_report.json", "audit/smoke_tests.json", "audit/run_completion.json", "audit/protection_verification.json",
    "checkpoints/C0_PCGrad_seed401_step150.pt", "checkpoints/C0_PCGrad_seed401_step200.pt",
    "figures/metric_eq_projection.png", "figures/gradient_conflict_training.png", "figures/pose_reconstruction_comparison.png",
    "figures/equivariance_comparison.png", "figures/jacobian_condition_comparison.png", "figures/rank_spectrum_comparison.png",
]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def csv_rows(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


missing = [name for name in REQUIRED if not (OUT / name).is_file()]
assert not missing, missing
for name in ["protocol_lock.json", "source_hashes.json", "training_config.json", "checkpoint_manifest.json", "summary.json",
             "audit/preflight_report.json", "audit/smoke_tests.json", "audit/run_completion.json", "audit/protection_verification.json"]:
    json.loads((OUT / name).read_text())
source_hashes = json.loads((OUT / "source_hashes.json").read_text())["assets"]
source_changed = [path for path, expected in source_hashes.items() if sha(path) != expected]
protection = json.loads((OUT / "audit/protection_verification.json").read_text())
preflight = json.loads((OUT / "audit/preflight_report.json").read_text())
completion = json.loads((OUT / "audit/run_completion.json").read_text())
summary = json.loads((OUT / "summary.json").read_text())
manifest = json.loads((OUT / "checkpoint_manifest.json").read_text())
training = csv_rows(OUT / "training_log.csv")

assert len(training) == 100
assert [int(r["global_step"]) for r in training] == list(range(101, 201))
assert [int(r["source_schedule_row"]) for r in training] == list(range(100, 200))
assert [int(r["optimizer_step_calls"]) for r in training] == list(range(1, 101))
assert all(int(r["Adam_step"]) == int(r["global_step"]) for r in training)
assert all(r["finite"].lower() == "true" for r in training)
assert preflight["passed"] and preflight["formal_optimizer_updates"] == 0
assert completion["optimizer_updates"] == completion["optimizer_step_calls"] == 100
assert completion["global_step"] == 200 and completion["no_post200_updates"]
assert summary["decision"] == "C" and not summary["nondegradation_gate_pass"]
assert summary["failed_nondegradation_checks"] == ["office_0_translation_RMSE_m"]
assert not summary["test_used"] and not summary["GPU_used"] and not summary["3DGS_run"]
assert manifest["global_step"] == 200 and manifest["new_optimizer_updates"] == 100 and manifest["no_post200_updates"]
assert len(manifest["treatment"]) == 2 and [x["step"] for x in manifest["treatment"]] == [150, 200]
assert all(sha(item["path"]) == item["sha256"] for item in manifest["treatment"])
assert sha(OUT / "protocol_lock.json") == (OUT / "audit/protocol_lock.sha256").read_text().split()[0]
assert not source_changed
assert protection["passed"] and not protection["changed"] and not protection["missing"]

reload_checks = {}
for item in manifest["treatment"]:
    result = subprocess.run([sys.executable, "-B", str(OUT / "scripts/pilot.py"), "verify", item["path"]],
                            capture_output=True, text=True)
    reload_checks[str(item["step"])] = {"passed": result.returncode == 0, "stdout": result.stdout.strip(), "stderr": result.stderr.strip()}
    assert result.returncode == 0, result.stdout + result.stderr

csv_counts = {}
for name in [x for x in REQUIRED if x.endswith(".csv")]:
    csv_counts[name] = len(csv_rows(OUT / name))
assert csv_counts["training_log.csv"] == 100
assert csv_counts["gradient_conflict.csv"] == 36
assert csv_counts["gradient_projection_statistics.csv"] == 100
assert csv_counts["jacobian_comparison.csv"] == 90
assert csv_counts["rank_spectrum_comparison.csv"] == 64

payload = {
    "passed": True,
    "status": "completed_global_step200_stopped",
    "decision": summary["decision"],
    "required_files": len(REQUIRED),
    "missing": missing,
    "source_assets_verified": len(source_hashes),
    "source_assets_changed": source_changed,
    "historical_protection": protection,
    "formal_optimizer_updates": 100,
    "global_step": 200,
    "post200_updates": 0,
    "checkpoint_reload": reload_checks,
    "csv_row_counts": csv_counts,
    "test_used": False,
    "GPU_used": False,
    "3DGS_run": False,
    "Control_retrained": False,
    "large_checkpoints_for_GitHub": False,
    "deliverable_sha256": {name: sha(OUT / name) for name in REQUIRED},
}
with (OUT / "delivery_verification.json").open("x") as f:
    json.dump(payload, f, indent=2)
    f.write("\n")
print(json.dumps({k: v for k, v in payload.items() if k not in {"deliverable_sha256"}}, indent=2))
