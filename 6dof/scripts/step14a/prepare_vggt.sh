#!/usr/bin/env bash
# Optional A100 setup. No pip installs, no changes to existing checkouts or weights.
set -euo pipefail

repo=${VGGT_REPO:-"$HOME/.cache/lieposegs/vggt"}
weights=${VGGT_WEIGHTS:-"$HOME/.cache/lieposegs/model.safetensors"}
revision=a288dd0f14786c93483e45524328726ab7b1b4ce
safe_sha=f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e
pt_sha=d15bf50a8615c8225ed48b51ea5cac673d82442ec0309036df555a053253afe0

fail() { printf '%s\n' "$*" >&2; exit 1; }
verify_repo() {
    local dir=$1 dirty
    [[ -e "$dir/.git" ]] || fail "Expected a git checkout at $dir"
    [[ "$(git -C "$dir" rev-parse HEAD)" == "$revision" ]] || fail "Unexpected VGGT revision at $dir"
    dirty=$(git -C "$dir" status --porcelain -- vggt training)
    [[ -z "$dirty" ]] || fail "Local VGGT code changes detected at $dir"
}
verify_weight() {
    local digest
    digest=$(sha256sum < "$1")
    digest=${digest%% *}
    [[ "$digest" == "$safe_sha" || "$digest" == "$pt_sha" ]] || fail "Unexpected VGGT-1B SHA-256 at $1"
    printf 'Verified VGGT-1B SHA-256 %s\n' "$digest"
}

if [[ -e "$weights" || -L "$weights" ]]; then
    [[ -f "$weights" ]] || fail "Expected a regular weights file at $weights"
    verify_weight "$weights"
    download=false
else
    download=true
fi

if [[ -e "$repo" || -L "$repo" ]]; then
    verify_repo "$repo"
else
    mkdir -p -- "$(dirname -- "$repo")"
    (
        tmp=$(mktemp -d -- "${repo}.tmp.XXXXXXXX")
        trap 'rm -rf -- "$tmp"' EXIT
        git clone --no-checkout https://github.com/facebookresearch/vggt.git "$tmp"
        git -C "$tmp" checkout --detach "$revision"
        verify_repo "$tmp"
        mv -T -n -- "$tmp" "$repo"
    )
    verify_repo "$repo"
fi
printf 'Verified VGGT commit %s\n' "$revision"

if [[ "$download" == true ]]; then
    mkdir -p -- "$(dirname -- "$weights")"
    (
        tmp=$(mktemp -- "${weights}.tmp.XXXXXXXX")
        trap 'rm -f -- "$tmp"' EXIT
        file=model.safetensors
        if [[ "$weights" == *.pt ]]; then file=model.pt; fi
        curl --fail --location --retry 3 --proto '=https' --proto-redir '=https' \
            --output "$tmp" "https://huggingface.co/facebook/VGGT-1B/resolve/main/$file"
        verify_weight "$tmp"
        # Publish atomically on the same filesystem. Refuse to replace a concurrent download.
        ln -T -- "$tmp" "$weights"
    )
fi
printf 'VGGT_REPO=%q\nVGGT_WEIGHTS=%q\n' "$repo" "$weights"
