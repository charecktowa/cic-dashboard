"""The deploy/ scripts deploy nothing they should not, and deploy.sh recovers on its own.

Nothing here touches the VPS or the real docker: sync.sh runs in a temporary repository
(its guards fail before any rsync), and deploy.sh with a fake `docker` that records each
call and decides whether the container is healthy.
"""

import os
import shutil
import subprocess  # nosec B404 - runs git and the deploy/ scripts, nothing external.
import time
from pathlib import Path

import pytest

DEPLOY = Path(__file__).parent.parent / "deploy"
DIGEST = "sha256:" + "ab" * 32
REPO = "ghcr.io/charecktowa/cic-dashboard"
PREVIOUS = f"{REPO}@sha256:" + "01" * 32
PATH = "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin"


def git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)  # nosec B603 B607


# --- sync.sh: what you copy, always from a commit on main --------------------------------


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A clone on main, up to date with its origin, with the script and an app file."""
    origin, work = tmp_path / "origin.git", tmp_path / "work"
    git(tmp_path, "init", "--bare", "-b", "main", str(origin))
    git(tmp_path, "clone", str(origin), str(work))
    git(work, "config", "user.email", "prueba@example.com")
    git(work, "config", "user.name", "Prueba")
    (work / "deploy").mkdir()
    shutil.copy(DEPLOY / "sync.sh", work / "deploy" / "sync.sh")
    (work / "app.py").write_text("print('hola')\n")
    git(work, "add", ".")
    git(work, "commit", "-m", "inicio")
    git(work, "push", "origin", "main")
    return work


def sync(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # nosec B603
        ["bash", str(repo / "deploy" / "sync.sh"), *args],
        cwd=repo,
        capture_output=True,
        text=True,
        # A destination that does not exist: if a guard failed, rsync would not get anywhere either.
        env={"PATH": PATH, "DEPLOY_HOST": "sin-host"},
    )


def test_sync_refuses_a_branch_other_than_main(repo: Path) -> None:
    git(repo, "switch", "-c", "feature/algo")
    result = sync(repo)
    assert result.returncode == 1
    assert "Sync from main" in result.stderr


def test_sync_refuses_uncommitted_changes(repo: Path) -> None:
    (repo / "app.py").write_text("print('uncommitted change')\n")
    result = sync(repo, "--config")
    assert result.returncode == 1
    assert "uncommitted changes" in result.stderr


def test_sync_refuses_a_main_that_differs_from_origin(repo: Path) -> None:
    (repo / "nuevo.txt").write_text("not on GitHub yet\n")
    git(repo, "add", "nuevo.txt")
    git(repo, "commit", "-m", "local")
    result = sync(repo)
    assert result.returncode == 1
    assert "origin/main" in result.stderr


def test_sync_stops_on_unknown_options(repo: Path) -> None:
    result = sync(repo, "--todo")
    assert result.returncode == 2
    assert "Unknown option" in result.stderr


# --- deploy.sh: what GitHub's key runs on the server -------------------------------------

FAKE_DOCKER = """#!/bin/sh
# Un docker falso: anota cada llamada y guarda qué imagen corre el contenedor.
state="$STUB_DIR"
case "$*" in
    "inspect -f {{.Config.Image}} cic-dashboard") cat "$state/current" 2>/dev/null || exit 1 ;;
    "inspect -f {{if .State.Health}}"*" cic-dashboard")
        [ "$(cat "$state/current")" = "${STUB_UNHEALTHY:-}" ] && echo unhealthy || echo healthy ;;
    "compose up -d --quiet-pull")
        echo "up $IMAGE" >> "$state/calls"
        # Como compose cuando falla a medias: ya quitó el contenedor viejo y no creó el nuevo.
        if [ "$IMAGE" = "${STUB_BROKEN:-}" ]; then rm -f "$state/current"; exit 1; fi
        echo "$IMAGE" > "$state/current" ;;
    "image prune --force") echo "prune" >> "$state/calls" ;;
    logs*) echo "log lines" ;;
    *) echo "llamada inesperada: $*" >> "$state/calls"; exit 9 ;;
esac
"""


@pytest.fixture
def server(tmp_path: Path) -> Path:
    """A fake ~/cic-dashboard with deploy.sh and a fake docker on the PATH."""
    home = tmp_path / "cic-dashboard"
    home.mkdir()
    shutil.copy(DEPLOY / "deploy.sh", home / "deploy.sh")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "docker").write_text(FAKE_DOCKER)
    (bin_dir / "docker").chmod(0o755)
    return home


def deploy(
    server: Path,
    *args: str,
    running: str | None = PREVIOUS,
    unhealthy: str = "",
    broken: str = "",
    forced: str | None = None,
) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    """Runs deploy.sh; returns the result and the docker calls that change something."""
    if running:
        (server / "current").write_text(running + "\n")
    env = {
        "PATH": f"{server.parent / 'bin'}:{PATH}",
        "STUB_DIR": str(server),
        "STUB_UNHEALTHY": unhealthy,
        "STUB_BROKEN": broken,
        # Fast in tests: a single health check, one second in.
        "DEPLOY_HEALTH_TIMEOUT": "1",
        "DEPLOY_HEALTH_INTERVAL": "1",
    }
    if forced is not None:
        env["SSH_ORIGINAL_COMMAND"] = forced
    result = subprocess.run(  # nosec B603 B607
        ["sh", str(server / "deploy.sh"), *args], capture_output=True, text=True, env=env
    )
    calls = server / "calls"
    return result, calls.read_text().splitlines() if calls.exists() else []


@pytest.mark.parametrize(
    "digest",
    [
        "",
        "latest",
        "sha256:",
        "sha256:" + "AB" * 32,  # mayúsculas
        "sha256:" + "ab" * 31 + "a",  # 63 digits
        "sha256:" + "ab" * 32 + "a",  # 65 digits
        "sha256:" + "ab" * 32 + "\nrm -rf /",  # a valid digest followed by another line
        "sha256:" + "ab" * 32 + "; rm -rf /",
    ],
)
def test_deploy_accepts_nothing_but_a_digest(server: Path, digest: str) -> None:
    result, calls = deploy(server, forced=digest)
    assert result.returncode == 2
    # Rejected before touching docker.
    assert calls == []


def test_deploy_runs_the_digest_github_sends(server: Path) -> None:
    # With the forced key, the digest arrives in SSH_ORIGINAL_COMMAND.
    result, calls = deploy(server, forced=DIGEST)
    assert result.returncode == 0, result.stderr
    assert calls == [f"up {REPO}@{DIGEST}", "prune"]


def test_deploy_takes_the_digest_as_an_argument_too(server: Path) -> None:
    # To go back to an earlier version by hand, with your own key.
    result, calls = deploy(server, DIGEST)
    assert result.returncode == 0, result.stderr
    assert calls == [f"up {REPO}@{DIGEST}", "prune"]


def test_an_unhealthy_image_rolls_back_to_the_previous_one(server: Path) -> None:
    result, calls = deploy(server, DIGEST, unhealthy=f"{REPO}@{DIGEST}")
    assert result.returncode == 1
    assert calls == [f"up {REPO}@{DIGEST}", f"up {PREVIOUS}"]
    assert "Going back to" in result.stderr
    assert "previous version" in result.stderr
    # The container is left with the previous image.
    assert (server / "current").read_text().strip() == PREVIOUS


def test_a_compose_failure_rolls_back_too(server: Path) -> None:
    # compose can fail after removing the old container: without going back, the site
    # would stay down.
    result, calls = deploy(server, DIGEST, broken=f"{REPO}@{DIGEST}")
    assert result.returncode == 1
    assert calls == [f"up {REPO}@{DIGEST}", f"up {PREVIOUS}"]
    assert (server / "current").read_text().strip() == PREVIOUS


def test_rolls_back_to_an_image_built_on_the_server(server: Path) -> None:
    # The first deploy from GHCR replaces the image that used to be built on the VPS.
    result, calls = deploy(
        server, DIGEST, running="cic-dashboard:latest", unhealthy=f"{REPO}@{DIGEST}"
    )
    assert result.returncode == 1
    assert calls == [f"up {REPO}@{DIGEST}", "up cic-dashboard:latest"]


def test_without_a_previous_container_a_failure_just_fails(server: Path) -> None:
    result, calls = deploy(server, DIGEST, running=None, unhealthy=f"{REPO}@{DIGEST}")
    assert result.returncode == 1
    assert calls == [f"up {REPO}@{DIGEST}"]


@pytest.mark.skipif(shutil.which("flock") is None, reason="flock is Linux-only")
def test_a_second_deploy_waits_for_no_one(server: Path) -> None:
    # With the lock taken, a second deploy refuses instead of trampling the first.
    lock, ready = server / ".deploy.lock", server / "ready"
    holder = subprocess.Popen(  # nosec B603 B607
        ["flock", str(lock), "sh", "-c", 'touch "$0"; sleep 30', str(ready)],
        env={"PATH": os.environ["PATH"]},
    )
    try:
        # Until the other process says it holds the lock, however slow the runner is.
        deadline = time.monotonic() + 10
        while not ready.exists():
            assert time.monotonic() < deadline, "the other process never took the lock"
            time.sleep(0.05)
        result, calls = deploy(server, DIGEST)
    finally:
        holder.kill()
    assert result.returncode == 3
    assert calls == []
