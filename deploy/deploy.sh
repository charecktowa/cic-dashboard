#!/bin/sh
# Deploys on the VPS an image that CI published from main. It lives next to compose.yaml.
#
# The GitHub Actions key is forced to run this script (command= in authorized_keys), so
# the only thing GitHub can send is the image digest, which arrives in
# SSH_ORIGINAL_COMMAND. You can also run it with your own key to go back to an earlier
# version:   ~/cic-dashboard/deploy.sh sha256:<64 hex digits>
#
# After recreating the container it waits for it to be healthy; if it never is, it goes
# back to the image that ran before and exits with an error, so the GitHub job fails visibly.
set -eu

REPO="${DEPLOY_IMAGE_REPO:-ghcr.io/charecktowa/cic-dashboard}"
CONTAINER="cic-dashboard"
HEALTH_TIMEOUT="${DEPLOY_HEALTH_TIMEOUT:-150}"
HEALTH_INTERVAL="${DEPLOY_HEALTH_INTERVAL:-5}"

digest="${1:-${SSH_ORIGINAL_COMMAND:-}}"
hex="${digest#sha256:}"
# Exactly "sha256:" and 64 lowercase hex digits. With case, not grep: grep checks line by
# line and would accept a valid digest followed by another line.
case "$digest" in
    sha256:*) ;;
    *) echo "Expected sha256:<64 hex digits>." >&2; exit 2 ;;
esac
case "$hex" in
    "" | *[!0-9a-f]*) echo "The digest holds lowercase hex digits only." >&2; exit 2 ;;
    *) ;;
esac
if [ "${#hex}" -ne 64 ]; then
    echo "The digest holds 64 hex digits." >&2
    exit 2
fi

cd "$(dirname "$0")"

# One deploy at a time, also when you run it by hand while GitHub's is running.
if command -v flock >/dev/null 2>&1; then
    exec 9>.deploy.lock
    flock -n 9 || { echo "A deploy is already running." >&2; exit 3; }
fi

# A container that was created but never started has no health: then, its state (created).
health() {
    docker inspect -f '{{if .State.Health}}{{.State.Health.Status}}{{else}}{{.State.Status}}{{end}}' \
        "$CONTAINER" 2>/dev/null || echo "no container"
}

wait_healthy() {
    waited=0
    while [ "$waited" -lt "$HEALTH_TIMEOUT" ]; do
        sleep "$HEALTH_INTERVAL"
        waited=$((waited + HEALTH_INTERVAL))
        [ "$(health)" = "healthy" ] && return 0
    done
    return 1
}

# up -d pulls the image only if it is missing: so it can also go back to one that only
# exists here, like the one built on the server before images were published to GHCR.
run() {
    IMAGE="$1"
    export IMAGE
    docker compose up -d --quiet-pull
}

# The image running now, to go back to it if the new one does not start.
previous="$(docker inspect -f '{{.Config.Image}}' "$CONTAINER" 2>/dev/null || true)"
target="$REPO@$digest"

echo "→ Deploying $target"
# Inside the if, a compose error does not stop the script (set -e does not apply in
# conditions): compose can fail after removing the old container, and we still go back.
if run "$target" && wait_healthy; then
    echo "✓ Healthy: $target"
    # Only images without a tag or container; GHCR ones can be pulled again.
    docker image prune --force >/dev/null
    exit 0
fi

echo "✗ Not healthy ($(health)). Last log lines:" >&2
docker logs --tail 30 "$CONTAINER" >&2 2>&1 || true
if [ -n "$previous" ] && [ "$previous" != "$target" ]; then
    echo "→ Going back to $previous" >&2
    if run "$previous" && wait_healthy; then
        echo "✓ Back on the previous version." >&2
    else
        echo "✗ The previous version is not healthy either: check the server." >&2
    fi
fi
exit 1
