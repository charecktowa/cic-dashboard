#!/usr/bin/env bash
# Copies to the VPS what does not go through GitHub. CI deploys the code; you run this.
#
#   deploy/sync.sh             data/; the app rereads the tables without restarting
#   deploy/sync.sh --config    compose.yaml and deploy.sh, when they change on main
#   deploy/sync.sh --dry-run   checks and shows what it would copy, changing nothing
#
# Before copying anything it requires being on main, up to date with GitHub and with no
# uncommitted changes: what reaches the server comes from a reviewed commit on main.
#
# DEPLOY_HOST (vps) and DEPLOY_DIR (cic-dashboard, inside home) choose the destination.
set -euo pipefail

HOST="${DEPLOY_HOST:-vps}"
DIR="${DEPLOY_DIR:-cic-dashboard}"

mode="data"
dry_run=""
for arg in "$@"; do
    case "$arg" in
        --config) mode="config" ;;
        --dry-run) dry_run="--dry-run" ;;
        -h | --help)
            sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            echo "Unknown option: $arg (use --help)" >&2
            exit 2
            ;;
    esac
done

fail() {
    echo "✗ $*" >&2
    exit 1
}

# Everything runs from the repository root, wherever the caller is.
cd "$(git rev-parse --show-toplevel)"

[[ "$(git branch --show-current)" == "main" ]] ||
    fail "You are on '$(git branch --show-current)'. Sync from main: git switch main"
# In a separate assignment: inside [[ ]], a failing git status would pass as clean.
changes="$(git status --porcelain --untracked-files=no)"
[[ -z "$changes" ]] ||
    fail "There are uncommitted changes. Commit them (and open a PR) or discard them."
git fetch --quiet origin main
[[ "$(git rev-parse HEAD)" == "$(git rev-parse origin/main)" ]] ||
    fail "Your main differs from origin/main. Run: git pull --ff-only"

case "$mode" in
    data)
        echo "→ Data: all of data/; each file is swapped in at once at the end."
        # Hidden files only matter on your machine: the lock of the steps that write data/,
        # their staging folders and cic-title-index's checkpoint.
        rsync -av --delay-updates --exclude '.*' $dry_run data/ "$HOST:$DIR/data/"
        ;;
    config)
        echo "→ Server configuration, from commit $(git rev-parse --short HEAD)."
        # -a keeps the mode: deploy.sh arrives executable, as git stores it, because
        # authorized_keys runs it directly.
        rsync -av $dry_run compose.yaml "$HOST:$DIR/compose.yaml"
        rsync -av $dry_run deploy/deploy.sh "$HOST:$DIR/deploy.sh"
        ;;
    *) fail "Unknown mode: $mode" ;;
esac

[[ -n "$dry_run" ]] && echo "✓ Dry run: nothing changed on $HOST." || true
