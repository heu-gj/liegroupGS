#!/usr/bin/env bash
# From an isolated clone of the Step14A branch. Never force-push.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
cd "$here/../../.."
branch=exp/step14a-vggt-deeplie-pose-refinement
name=step14A_vggt_deeplie_pose_refinement_v1
prepare=0
sync=0
args=()
for flag in "$@"; do
    case "$flag" in
        --prepare) prepare=1 ;;
        --sync) sync=1 ;;
        *) args+=("$flag") ;;
    esac
done
python_bin=${PYTHON:-python}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/6dof:$PWD/6dof/scripts${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "6dof/outputs/$name"
exec 9>"6dof/outputs/$name/run.lock"
flock -n 9 || { echo "A Step14A run is active in this checkout" >&2; exit 1; }
list=$(mktemp "6dof/outputs/$name/published.XXXXXXXX")
trap 'rm -f -- "$list"' EXIT
export STEP14A_PATHS="$PWD/$list"
if ((sync)); then
    [[ "$(git branch --show-current)" == "$branch" ]] || { echo "Use branch $branch" >&2; exit 1; }
    case "$(git remote get-url --push origin)" in
        https://github.com/heu-gj/liegroupGS|https://github.com/heu-gj/liegroupGS.git|git@github.com:heu-gj/liegroupGS.git|ssh://git@github.com/heu-gj/liegroupGS.git) ;;
        *) echo "Expected heu-gj/liegroupGS as origin push destination" >&2; exit 1 ;;
    esac
    [[ -z "$(git status --porcelain --untracked-files=normal -- 6dof/scripts/step14a 6dof/src "6dof/results/$name" "6dof/figures/$name")" ]] || {
        echo 'Use a clean Step14A checkout to sync reproducible results' >&2; exit 1;
    }
    start=$(git rev-parse HEAD)
    [[ "$start" == "$(git ls-remote origin "refs/heads/$branch" | cut -f1)" ]] || {
        echo 'Local and remote Step14A commits differ' >&2; exit 1;
    }
fi
if ((prepare)); then bash "$here/prepare_vggt.sh"; fi
status=0
"$python_bin" -m step14a.run "${args[@]}" || status=$?
# A scale stop is a scientific result. A local runtime failure is not.
if ((sync)) && [[ -s "$list" ]] && ((status == 0 || status == 3)); then
    mapfile -t files < "$list"
    for f in "${files[@]}"; do
        [[ "$f" =~ ^6dof/results/$name/(preflight/)?[a-zA-Z0-9_]+\.(csv|json|md)$ ||
           "$f" =~ ^6dof/figures/$name/[a-zA-Z0-9_]+\.(pdf|png)$ ]] || exit 1
        [[ -f "$f" && ! -L "$f" ]] || exit 1
    done
    [[ "$(git rev-parse HEAD)" == "$start" && "$(git branch --show-current)" == "$branch" ]] || exit 1
    git add -- "${files[@]}"
    if ! git diff --cached --quiet -- "${files[@]}"; then
        git commit --only -m "Step14A: publish office_2 seed401 audit and available results from $start" -- "${files[@]}"
        git push origin "HEAD:refs/heads/$branch"
    fi
    remote=$(git ls-remote origin "refs/heads/$branch" | cut -f1)
    [[ "$remote" == "$(git rev-parse HEAD)" ]] || exit 1
    echo "Verified $branch $remote"
fi
exit "$status"
