#!/usr/bin/env bash
# From the dedicated Step14E-2D-2 worktree, on the allocated A100.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/step14d/cuda.sh
branch=exp/step14e2d2-corrected-cloud-init
out=results/step14E2D2/gpu
work=outputs/step14E2D2
publish=false
if [[ $# -eq 1 && $1 == --publish ]]; then
  publish=true
  [[ "$(git branch --show-current)" == "$branch" ]]
  [[ "$(git remote get-url --push origin)" =~ (^|[:/])heu-gj/liegroupGS(\.git)?$ ]]
  git diff --cached --quiet
  git diff --quiet HEAD -- scripts src
  [[ "$(git ls-remote --exit-code origin "refs/heads/$branch" | cut -f1)" == "$(git rev-parse HEAD)" ]]
elif [[ $# -ne 0 ]]; then
  echo "Usage: bash scripts/step14e2d2/run.sh [--publish]" >&2
  exit 2
fi
python -m unittest -v step14e2d2.test_cloud step14e2d2.test_design
python - <<'PY'
import torch, gsplat, lpips
from pathlib import Path
from step14d.train import config
from step14e1.paths import split, sha, read, DR
assert __debug__ and torch.cuda.is_available() and "A100" in torch.cuda.get_device_name()
assert config()["gaussian_count"] == 24000
assert (Path(split()["root"])/"transforms.json").is_file()
assert sha(Path.home()/".cache/torch/hub/checkpoints/vgg16-397923af.pth") == read(DR/"score_audit.json")["metric"]["vgg_sha256"]
print(torch.cuda.get_device_name(), flush=True)
PY
if [[ ! -f "$out/preflight.json" ]]; then
  python -m step14e2d2.run prepare
fi
if [[ ! -f "$out/sealed.json" ]]; then
  python -m step14e2d2.run train
fi
if [[ ! -f "$out/complete.json" ]]; then
  python -m step14e2d2.run score
fi
python - <<'PY'
from step14e2d2.run import R, W, checked, read, check_preflight, endpoint, GROUPS
doc = read(R/"complete.json")
for filename, expected in doc["results"].items():
    checked(R/filename, expected)
checked(W/"preview.png", doc["preview_sha"])
check_preflight()
assert {g: endpoint(g) for g in GROUPS} == read(R/"sealed.json")["endpoints"]
print((R/"summary.csv").read_text())
PY
echo "Comparison image: $work/preview.png"
if $publish; then
  python - <<'PY'
from step14e2d2.run import R, read
import subprocess
files = list(read(R/"complete.json")["results"]) + ["complete.json"]
assert all("/" not in name and name.endswith((".csv",".json")) for name in files)
subprocess.run(["git","add","--",*[str(R/name) for name in files]], check=True)
PY
  if ! git diff --cached --quiet; then
    git commit -m "Report Step14E-2D-2 paired fixed-camera 3DGS results" -- "$out"
    git push origin "HEAD:refs/heads/$branch"
  fi
  [[ "$(git ls-remote --exit-code origin "refs/heads/$branch" | cut -f1)" == "$(git rev-parse HEAD)" ]]
  git rev-parse HEAD
fi
