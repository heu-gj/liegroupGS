#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export LIEPOSEGS_3DOF_ROOT="$ROOT"
PYTHON_BIN="${LIEPOSEGS_PYTHON:-/data1/users/zhangqun/conda-envs/py310/bin/python}"
cd "$ROOT"
if [[ "${1:-}" == "--check" ]]; then
  shift
  exec "$PYTHON_BIN" -B -c 'import sys; from pathlib import Path; from scripts.run_legacy_3dof import check; raise SystemExit(0 if check(Path.cwd()) else 1)' "$@"
fi
if [[ $# -lt 1 ]]; then echo "Usage: $0 [--check | script.py [args...]]" >&2; exit 2; fi
exec "$PYTHON_BIN" -B -c 'import runpy,sys; from pathlib import Path; from experiment_archive.tools.runtime_path_mapper import patch_json; patch_json(); p=Path(sys.argv[1]); sys.argv=sys.argv[1:]; runpy.run_path(str(p),run_name="__main__")' "$@"
