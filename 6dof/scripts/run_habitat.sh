#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd -P)"
export PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$ROOT/environment/cache"
export MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet
if [[ "${1:-}" == "--inspect" ]]; then
  exec /shares2/zhangqun/conda-envs/habitat39/bin/python -B "$ROOT/scripts/inspect_scene.py"
fi
exec /shares2/zhangqun/conda-envs/habitat39/bin/python -B "$ROOT/scripts/generate_replica_6dof.py" "$@"
