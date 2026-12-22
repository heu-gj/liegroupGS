#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd -P)"
export PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$ROOT/environment/cache"
export MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet
HABITAT_PYTHON="${LIEPOSEGS_HABITAT_PYTHON:-/data1/users/zhangqun/conda-envs/habitat39/bin/python}"
if [[ ! -x "$HABITAT_PYTHON" ]]; then
  printf 'Habitat Python is unavailable at %s. Set LIEPOSEGS_HABITAT_PYTHON to an installed Habitat-Sim environment.\n' "$HABITAT_PYTHON" >&2
  exit 1
fi
if [[ "${1:-}" == "--inspect" ]]; then
  exec "$HABITAT_PYTHON" -B "$ROOT/scripts/inspect_scene.py"
fi
exec "$HABITAT_PYTHON" -B "$ROOT/scripts/generate_replica_6dof.py" "$@"
