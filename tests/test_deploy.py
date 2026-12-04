"""Los scripts de deploy/ no despliegan nada que no deban, y deploy.sh se recupera solo.

Nada aquí toca el VPS ni a docker de verdad: sync.sh se corre en un repositorio temporal
(sus candados fallan antes de cualquier rsync), y deploy.sh con un `docker` falso que anota
cada llamada y decide si el contenedor queda sano.
"""

import os
import shutil
import subprocess  # nosec B404 - corre git y los scripts de deploy/, nada externo.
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


# --- sync.sh: lo que copias tú, siempre desde un commit de main ---------------------------


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """Un clon en main, al día con su origin, con el script y un archivo de la app."""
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
        # Un destino que no existe: si un candado fallara, rsync tampoco llegaría a ningún lado.
        env={"PATH": PATH, "DEPLOY_HOST": "sin-host"},
    )


def test_sync_refuses_a_branch_other_than_main(repo: Path) -> None:
    git(repo, "switch", "-c", "feature/algo")
    result = sync(repo)
    assert result.returncode == 1
    assert "Sincroniza desde main" in result.stderr


def test_sync_refuses_uncommitted_changes(repo: Path) -> None:
    (repo / "app.py").write_text("print('cambio sin commit')\n")
    result = sync(repo, "--config")
    assert result.returncode == 1
    assert "cambios sin commit" in result.stderr


def test_sync_refuses_a_main_that_differs_from_origin(repo: Path) -> None:
    (repo / "nuevo.txt").write_text("todavía no está en GitHub\n")
    git(repo, "add", "nuevo.txt")
    git(repo, "commit", "-m", "local")
    result = sync(repo)
    assert result.returncode == 1
    assert "origin/main" in result.stderr


def test_sync_stops_on_unknown_options(repo: Path) -> None:
    result = sync(repo, "--todo")
    assert result.returncode == 2
    assert "Opción desconocida" in result.stderr


# --- deploy.sh: lo que corre la llave de GitHub en el servidor ----------------------------

FAKE_DOCKER = """#!/bin/sh
# Un docker falso: anota cada llamada y guarda qué imagen corre el contenedor.
state="$STUB_DIR"
case "$*" in
    "inspect -f {{.Config.Image}} cic-dashboard") cat "$state/current" 2>/dev/null || exit 1 ;;
    "inspect -f {{.State.Health.Status}} cic-dashboard")
        [ "$(cat "$state/current")" = "${STUB_UNHEALTHY:-}" ] && echo unhealthy || echo healthy ;;
    "compose up -d --quiet-pull")
        echo "up $IMAGE" >> "$state/calls"
        # Como compose cuando falla a medias: ya quitó el contenedor viejo y no creó el nuevo.
        if [ "$IMAGE" = "${STUB_BROKEN:-}" ]; then rm -f "$state/current"; exit 1; fi
        echo "$IMAGE" > "$state/current" ;;
    "image prune --force") echo "prune" >> "$state/calls" ;;
    logs*) echo "líneas del log" ;;
    *) echo "llamada inesperada: $*" >> "$state/calls"; exit 9 ;;
esac
"""


@pytest.fixture
def server(tmp_path: Path) -> Path:
    """Un ~/cic-dashboard falso con deploy.sh y un docker falso en el PATH."""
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
    """Corre deploy.sh; devuelve el resultado y las llamadas a docker que cambian algo."""
    if running:
        (server / "current").write_text(running + "\n")
    env = {
        "PATH": f"{server.parent / 'bin'}:{PATH}",
        "STUB_DIR": str(server),
        "STUB_UNHEALTHY": unhealthy,
        "STUB_BROKEN": broken,
        # Rápido en las pruebas: una sola revisión de salud, a un segundo.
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
        "sha256:" + "ab" * 31 + "a",  # 63 dígitos
        "sha256:" + "ab" * 32 + "a",  # 65 dígitos
        "sha256:" + "ab" * 32 + "\nrm -rf /",  # un digest válido seguido de otra línea
        "sha256:" + "ab" * 32 + "; rm -rf /",
    ],
)
def test_deploy_accepts_nothing_but_a_digest(server: Path, digest: str) -> None:
    result, calls = deploy(server, forced=digest)
    assert result.returncode == 2
    # Rechazado antes de tocar docker.
    assert calls == []


def test_deploy_runs_the_digest_github_sends(server: Path) -> None:
    # Con la llave forzada, el digest llega en SSH_ORIGINAL_COMMAND.
    result, calls = deploy(server, forced=DIGEST)
    assert result.returncode == 0, result.stderr
    assert calls == [f"up {REPO}@{DIGEST}", "prune"]


def test_deploy_takes_the_digest_as_an_argument_too(server: Path) -> None:
    # Para volver a mano a una versión anterior, con tu propia llave.
    result, calls = deploy(server, DIGEST)
    assert result.returncode == 0, result.stderr
    assert calls == [f"up {REPO}@{DIGEST}", "prune"]


def test_an_unhealthy_image_rolls_back_to_the_previous_one(server: Path) -> None:
    result, calls = deploy(server, DIGEST, unhealthy=f"{REPO}@{DIGEST}")
    assert result.returncode == 1
    assert calls == [f"up {REPO}@{DIGEST}", f"up {PREVIOUS}"]
    assert "Volviendo a" in result.stderr and "versión anterior" in result.stderr
    # El contenedor queda con la imagen de antes.
    assert (server / "current").read_text().strip() == PREVIOUS


def test_a_compose_failure_rolls_back_too(server: Path) -> None:
    # compose puede fallar después de quitar el contenedor viejo: sin vuelta atrás, el
    # sitio quedaría caído.
    result, calls = deploy(server, DIGEST, broken=f"{REPO}@{DIGEST}")
    assert result.returncode == 1
    assert calls == [f"up {REPO}@{DIGEST}", f"up {PREVIOUS}"]
    assert (server / "current").read_text().strip() == PREVIOUS


def test_rolls_back_to_an_image_built_on_the_server(server: Path) -> None:
    # El primer despliegue desde GHCR reemplaza la imagen que se construía en el VPS.
    result, calls = deploy(
        server, DIGEST, running="cic-dashboard:latest", unhealthy=f"{REPO}@{DIGEST}"
    )
    assert result.returncode == 1
    assert calls == [f"up {REPO}@{DIGEST}", "up cic-dashboard:latest"]


def test_without_a_previous_container_a_failure_just_fails(server: Path) -> None:
    result, calls = deploy(server, DIGEST, running=None, unhealthy=f"{REPO}@{DIGEST}")
    assert result.returncode == 1
    assert calls == [f"up {REPO}@{DIGEST}"]


@pytest.mark.skipif(shutil.which("flock") is None, reason="flock solo está en Linux")
def test_a_second_deploy_waits_for_no_one(server: Path) -> None:
    # Con el candado tomado, un segundo despliegue se niega en lugar de pisar al primero.
    lock, ready = server / ".deploy.lock", server / "ready"
    holder = subprocess.Popen(  # nosec B603 B607
        ["flock", str(lock), "sh", "-c", 'touch "$0"; sleep 30', str(ready)],
        env={"PATH": os.environ["PATH"]},
    )
    try:
        # Hasta que el otro proceso avise que ya tiene el candado, por lento que sea el runner.
        deadline = time.monotonic() + 10
        while not ready.exists():
            assert time.monotonic() < deadline, "el otro proceso nunca tomó el candado"
            time.sleep(0.05)
        result, calls = deploy(server, DIGEST)
    finally:
        holder.kill()
    assert result.returncode == 3
    assert calls == []
