"""scripts/deploy.sh se niega a desplegar algo que no sea un commit de main al día.

Cada prueba corre el script en un repositorio temporal con su propio "origin", así que
nunca toca el VPS: los candados fallan antes de cualquier rsync o ssh.
"""

import shutil
import subprocess  # nosec B404 - corre git y el script de despliegue, nada externo.
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parent.parent / "scripts" / "deploy.sh"


def git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)  # nosec B603 B607


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """Un clon en main, al día con su origin, con el script y un archivo de la app."""
    origin, work = tmp_path / "origin.git", tmp_path / "work"
    git(tmp_path, "init", "--bare", "-b", "main", str(origin))
    git(tmp_path, "clone", str(origin), str(work))
    git(work, "config", "user.email", "prueba@example.com")
    git(work, "config", "user.name", "Prueba")
    (work / "scripts").mkdir()
    shutil.copy(SCRIPT, work / "scripts" / "deploy.sh")
    (work / "app.py").write_text("print('hola')\n")
    git(work, "add", ".")
    git(work, "commit", "-m", "inicio")
    git(work, "push", "origin", "main")
    return work


def deploy(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # nosec B603
        ["bash", str(repo / "scripts" / "deploy.sh"), *args],
        cwd=repo,
        capture_output=True,
        text=True,
        # Un destino que no existe: si un candado fallara, ssh tampoco llegaría a ningún lado.
        env={"PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin", "DEPLOY_HOST": "sin-host"},
    )


def test_refuses_a_branch_other_than_main(repo: Path) -> None:
    git(repo, "switch", "-c", "feature/algo")
    result = deploy(repo)
    assert result.returncode == 1
    assert "Despliega desde main" in result.stderr


def test_refuses_uncommitted_changes(repo: Path) -> None:
    (repo / "app.py").write_text("print('cambio sin commit')\n")
    result = deploy(repo, "--data")
    assert result.returncode == 1
    assert "cambios sin commit" in result.stderr


def test_refuses_a_main_that_differs_from_origin(repo: Path) -> None:
    (repo / "nuevo.txt").write_text("todavía no está en GitHub\n")
    git(repo, "add", "nuevo.txt")
    git(repo, "commit", "-m", "local")
    result = deploy(repo)
    assert result.returncode == 1
    assert "origin/main" in result.stderr


def test_rollback_needs_no_checks_and_changes_nothing_in_dry_run(repo: Path) -> None:
    git(repo, "switch", "-c", "feature/algo")
    result = deploy(repo, "--rollback", "--dry-run")
    assert result.returncode == 0, result.stderr
    assert "docker tag cic-dashboard:prev cic-dashboard:latest" in result.stdout
    assert "no se cambió nada" in result.stdout


def test_unknown_options_stop_the_script(repo: Path) -> None:
    result = deploy(repo, "--todo")
    assert result.returncode == 2
    assert "Opción desconocida" in result.stderr
