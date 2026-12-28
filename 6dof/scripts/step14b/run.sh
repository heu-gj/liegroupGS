#!/usr/bin/env bash
# From an isolated clone of the Step14B branch. Never force-push.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
cd "$here/../../.."
branch=exp/step14b-matched-pose-correction
name=step14B_matched_pose_correction_v1
sync=0
args=()
for flag in "$@"; do
    case "$flag" in
        --sync) sync=1 ;;
        *) args+=("$flag") ;;
    esac
done
python_bin=${PYTHON:-python}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/6dof:$PWD/6dof/scripts${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "6dof/outputs/$name"
exec 9>"6dof/outputs/$name/run.lock"
flock -n 9 || { echo "A Step14B run is active in this checkout" >&2; exit 1; }
list=$(mktemp "6dof/outputs/$name/published.XXXXXXXX")
trap 'rm -f -- "$list"' EXIT
export STEP14B_PATHS="$PWD/$list"
if ((sync)); then
    [[ "$(git branch --show-current)" == "$branch" ]] || { echo "Use branch $branch" >&2; exit 1; }
    case "$(git remote get-url --push origin)" in
        https://github.com/heu-gj/liegroupGS|https://github.com/heu-gj/liegroupGS.git|git@github.com:heu-gj/liegroupGS.git|ssh://git@github.com/heu-gj/liegroupGS.git) ;;
        *) echo "Expected heu-gj/liegroupGS as origin push destination" >&2; exit 1 ;;
    esac
    [[ -z "$(git status --porcelain --untracked-files=normal -- 6dof/scripts/step14a 6dof/scripts/step14as 6dof/scripts/step14b 6dof/src "6dof/results/$name" "6dof/figures/$name")" ]] || {
        echo 'Use a clean Step14B checkout to sync reproducible results' >&2; exit 1;
    }
    start=$(git rev-parse HEAD)
    [[ "$start" == "$(git ls-remote origin "refs/heads/$branch" | cut -f1)" ]] || {
        echo 'Local and remote Step14B commits differ' >&2; exit 1;
    }
fi
"$python_bin" -m step14b.run "${args[@]}"
# Publish only completed runs and only their explicit report allowlist.
if ((sync)) && [[ -s "$list" ]]; then
    mapfile -t files < "$list"
    for f in "${files[@]}"; do
        [[ "$f" =~ ^6dof/results/$name/pilot/([LR]/)?[a-zA-Z0-9_]+\.(csv|json|md)$ ||
           "$f" =~ ^6dof/figures/$name/pilot/[a-zA-Z0-9_]+\.(pdf|png)$ ]] || exit 1
        [[ -f "$f" && ! -L "$f" ]] || exit 1
    done
    [[ "$(git rev-parse HEAD)" == "$start" && "$(git branch --show-current)" == "$branch" ]] || exit 1
    git add -- "${files[@]}"
    if ! git diff --cached --quiet -- "${files[@]}"; then
        git commit --only -m "Step14B: publish office_2 seed401 matched Pilot from $start" -- "${files[@]}"
        git push origin "HEAD:refs/heads/$branch"
    fi
    remote=$(git ls-remote origin "refs/heads/$branch" | cut -f1)
    [[ "$remote" == "$(git rev-parse HEAD)" ]] || exit 1
    echo "Verified $branch $remote"
fi
