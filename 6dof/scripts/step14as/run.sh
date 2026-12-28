#!/usr/bin/env bash
# From an isolated clone of the Step14A-S branch. Never force-push.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
cd "$here/../../.."
branch=exp/step14as-vggt-scale-deeplie
name=step14AS_vggt_scale_deeplie_v1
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
flock -n 9 || { echo "A Step14A-S run is active in this checkout" >&2; exit 1; }
list=$(mktemp "6dof/outputs/$name/published.XXXXXXXX")
trap 'rm -f -- "$list"' EXIT
export STEP14AS_PATHS="$PWD/$list"
if ((sync)); then
    [[ "$(git branch --show-current)" == "$branch" ]] || { echo "Use branch $branch" >&2; exit 1; }
    case "$(git remote get-url --push origin)" in
        https://github.com/heu-gj/liegroupGS|https://github.com/heu-gj/liegroupGS.git|git@github.com:heu-gj/liegroupGS.git|ssh://git@github.com/heu-gj/liegroupGS.git) ;;
        *) echo "Expected heu-gj/liegroupGS as origin push destination" >&2; exit 1 ;;
    esac
    [[ -z "$(git status --porcelain --untracked-files=normal -- 6dof/scripts/step14a 6dof/scripts/step14as 6dof/src "6dof/results/$name" "6dof/figures/$name")" ]] || {
        echo 'Use a clean Step14A-S checkout to sync reproducible results' >&2; exit 1;
    }
    start=$(git rev-parse HEAD)
    [[ "$start" == "$(git ls-remote origin "refs/heads/$branch" | cut -f1)" ]] || {
        echo 'Local and remote Step14A-S commits differ' >&2; exit 1;
    }
fi
"$python_bin" -m step14as.run "${args[@]}"
# Publish only completed runs and only their explicit report allowlist.
if ((sync)) && [[ -s "$list" ]]; then
    mapfile -t files < "$list"
    for f in "${files[@]}"; do
        [[ "$f" =~ ^6dof/results/$name/(pilot|scale)/[a-zA-Z0-9_]+\.(csv|json|md)$ ||
           "$f" =~ ^6dof/figures/$name/(pilot|scale)/[a-zA-Z0-9_]+\.(pdf|png)$ ]] || exit 1
        [[ -f "$f" && ! -L "$f" ]] || exit 1
    done
    [[ "$(git rev-parse HEAD)" == "$start" && "$(git branch --show-current)" == "$branch" ]] || exit 1
    git add -- "${files[@]}"
    if ! git diff --cached --quiet -- "${files[@]}"; then
        git commit --only -m "Step14A-S: publish office_2 seed401 audit and available results from $start" -- "${files[@]}"
        git push origin "HEAD:refs/heads/$branch"
    fi
    remote=$(git ls-remote origin "refs/heads/$branch" | cut -f1)
    [[ "$remote" == "$(git rev-parse HEAD)" ]] || exit 1
    echo "Verified $branch $remote"
fi
