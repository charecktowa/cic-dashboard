#!/usr/bin/env bash
# Copia al VPS lo que no pasa por GitHub. El código lo despliega CI; esto lo corres tú.
#
#   deploy/sync.sh             data/; la app relee las tablas sin reiniciar
#   deploy/sync.sh --config    compose.yaml y deploy.sh, cuando cambian en main
#   deploy/sync.sh --dry-run   revisa y muestra qué copiaría, sin cambiar nada
#
# Antes de copiar nada exige estar en main, al día con GitHub y sin cambios sin commit:
# lo que llega al servidor sale de un commit revisado de main.
#
# DEPLOY_HOST (vps) y DEPLOY_DIR (cic-dashboard, dentro del home) eligen el destino.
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
            echo "Opción desconocida: $arg (usa --help)" >&2
            exit 2
            ;;
    esac
done

fail() {
    echo "✗ $*" >&2
    exit 1
}

# Todo se hace desde la raíz del repositorio, venga de donde venga quien lo llama.
cd "$(git rev-parse --show-toplevel)"

[[ "$(git branch --show-current)" == "main" ]] ||
    fail "Estás en '$(git branch --show-current)'. Sincroniza desde main: git switch main"
# En una asignación aparte: dentro de [[ ]], un git status que falla pasaría por limpio.
changes="$(git status --porcelain --untracked-files=no)"
[[ -z "$changes" ]] ||
    fail "Hay cambios sin commit. Guárdalos en un commit (y un PR) o descártalos."
git fetch --quiet origin main
[[ "$(git rev-parse HEAD)" == "$(git rev-parse origin/main)" ]] ||
    fail "Tu main no es igual a origin/main. Corre: git pull --ff-only"

case "$mode" in
    data)
        echo "→ Datos: data/ completo; cada archivo se coloca de golpe al final."
        # Los archivos ocultos solo sirven en tu máquina: el candado de los pasos que
        # escriben data/, sus carpetas de staging y el punto de control de cic-title-index.
        rsync -av --delay-updates --exclude '.*' $dry_run data/ "$HOST:$DIR/data/"
        ;;
    config)
        echo "→ Configuración del servidor, del commit $(git rev-parse --short HEAD)."
        # -a conserva el modo: deploy.sh llega ejecutable, como lo guarda git, porque
        # authorized_keys lo corre directamente.
        rsync -av $dry_run compose.yaml "$HOST:$DIR/compose.yaml"
        rsync -av $dry_run deploy/deploy.sh "$HOST:$DIR/deploy.sh"
        ;;
esac

[[ -n "$dry_run" ]] && echo "✓ En seco: no se cambió nada en $HOST." || true
