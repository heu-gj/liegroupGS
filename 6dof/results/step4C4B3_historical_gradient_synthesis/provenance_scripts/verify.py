"""Validate the read-only Step4C4B-3 delivery without loading models."""
import csv
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path("/shares2/zhangqun/LiePoseGS")
OUT = ROOT / "6dof/outputs/MS_SE3_DeepLie/step4C4B3_historical_gradient_synthesis"

REQUIRED = [
    "source_inventory.json",
    "comparability_audit.md",
    "historical_gradient_conflict_timeline.csv",
    "gradient_rank_pose_joint_analysis.csv",
    "loss_gradient_comparison.png",
    "rank_conflict_progression.png",
    "equivariance_rank_comparison.png",
    "baseline_treatment_gradient_comparison.png",
    "variance_loss_audit.md",
    "hypothesis_evaluation.json",
    "next_experiment_proposal.md",
    "diagnosis.md",
    "summary.json",
    "audit/protection_verification.json",
]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def csv_rows(name):
    with (OUT / name).open(newline="") as f:
        return sum(1 for _ in csv.DictReader(f))


missing = [name for name in REQUIRED if not (OUT / name).is_file()]
for name in ["source_inventory.json", "hypothesis_evaluation.json", "summary.json", "audit/protection_verification.json"]:
    json.loads((OUT / name).read_text())

source = json.loads((OUT / "source_inventory.json").read_text())
protection = json.loads((OUT / "audit/protection_verification.json").read_text())
row_counts = {
    "historical_gradient_conflict_timeline.csv": csv_rows("historical_gradient_conflict_timeline.csv"),
    "historical_gradient_conflict_summary.csv": csv_rows("historical_gradient_conflict_summary.csv"),
    "gradient_rank_pose_joint_analysis.csv": csv_rows("gradient_rank_pose_joint_analysis.csv"),
}
for png in OUT.glob("*.png"):
    if png.stat().st_size < 1000:
        missing.append(f"invalid_png:{png.name}")

binary_artifacts = sorted(
    str(p.relative_to(OUT)) for p in OUT.rglob("*")
    if p.is_file() and p.suffix.lower() in {".pt", ".pth", ".ckpt"}
)
expected_rows = {
    "historical_gradient_conflict_timeline.csv": 90,
    "historical_gradient_conflict_summary.csv": 15,
    "gradient_rank_pose_joint_analysis.csv": 20,
}
checks = {
    "required_files_present": not missing,
    "csv_row_counts_match": row_counts == expected_rows,
    "source_inventory_missing_count": len(source.get("missing", [])),
    "source_inventory_count": len(source.get("sources", [])),
    "historical_protection_passed": protection.get("passed") is True,
    "historical_protected_file_count": protection.get("protected_files"),
    "new_checkpoint_count": len(binary_artifacts),
    "training_started": False,
    "optimizer_step_executed": False,
    "gpu_used": False,
    "test_data_used": False,
    "three_dgs_run": False,
}
passed = (
    checks["required_files_present"]
    and checks["csv_row_counts_match"]
    and checks["source_inventory_missing_count"] == 0
    and checks["historical_protection_passed"]
    and checks["new_checkpoint_count"] == 0
)
payload = {
    "passed": passed,
    "checks": checks,
    "missing_or_invalid": missing,
    "binary_artifacts": binary_artifacts,
    "git_head_before_archive": subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip(),
    "deliverable_sha256": {
        name: sha(OUT / name) for name in REQUIRED if (OUT / name).is_file()
    },
}
(OUT / "delivery_verification.json").write_text(json.dumps(payload, indent=2) + "\n")
print(json.dumps({"passed": passed, **checks}, indent=2))
if not passed:
    raise SystemExit(1)
