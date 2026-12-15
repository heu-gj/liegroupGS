"""Byte-level protection inventory for historical assets."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path("/shares2/zhangqun/LiePoseGS")
OUT = ROOT / "6dof/outputs/MS_SE3_DeepLie/step4C4B4_metric_equivariance_pcgrad_pilot"
EXCLUDED = [
    OUT.resolve(),
    (ROOT / "6dof/results/step4C4B4_metric_equivariance_pcgrad_pilot").resolve(),
    (ROOT / "6dof/figures/step4C4B4_metric_equivariance_pcgrad_pilot").resolve(),
]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def ignored(path):
    resolved = path.resolve()
    return any(resolved == root or root in resolved.parents for root in EXCLUDED)


def inventory():
    result = {}
    for top in [ROOT / "3dof", ROOT / "6dof", ROOT / "results"]:
        if not top.exists():
            continue
        for path in top.rglob("*"):
            if path.is_file() and not ignored(path):
                stat = path.stat()
                result[str(path.relative_to(ROOT))] = {
                    "sha256": sha(path),
                    "size": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                }
    return result


def write_exclusive(path, value):
    with path.open("x") as f:
        json.dump(value, f, indent=2)
        f.write("\n")


if sys.argv[1:] == ["before"]:
    write_exclusive(OUT / "audit/protected_before.json", inventory())
elif sys.argv[1:] == ["after"]:
    before = json.loads((OUT / "audit/protected_before.json").read_text())
    changed, missing = [], []
    for relative, expected in before.items():
        path = ROOT / relative
        if not path.exists():
            missing.append(relative)
            continue
        stat = path.stat()
        if sha(path) != expected["sha256"] or stat.st_size != expected["size"] or stat.st_mtime_ns != expected["mtime_ns"]:
            changed.append(relative)
    write_exclusive(OUT / "audit/protection_verification.json", {
        "passed": not changed and not missing,
        "protected_files": len(before),
        "changed": changed,
        "missing": missing,
    })
    if changed or missing:
        raise SystemExit(1)
else:
    raise SystemExit("usage: protect.py before|after")
