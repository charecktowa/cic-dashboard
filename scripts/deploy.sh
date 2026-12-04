#!/usr/bin/env bash
# Despliega el tablero en el VPS desde tu máquina. Sigue siendo manual: lo corres tú.
#
#   scripts/deploy.sh             código y datos; reconstruye la imagen
#   scripts/deploy.sh --data      solo data/; la app relee las tablas sin reiniciar
#   scripts/deploy.sh --rollback  vuelve a la imagen anterior (cic-dashboard:prev)
#   scripts/deploy.sh --dry-run   revisa y muestra qué copiaría, sin cambiar nada
#
# Antes de copiar nada exige estar en main, al día con GitHub y sin cambios sin commit:
# lo que llega al servidor es exactamente un commit de main.
#
# DEPLOY_HOST (vps) y DEPLOY_DIR (cic-dashboard, dentro del home) eligen el destino.
set -euo pipefail

HOST="${DEPLOY_HOST:-vps}"
DIR="${DEPLOY_DIR:-cic-dashboard}"
CONTAINER="cic-dashboard"
# Lo que tarda en arrancar y pasar el health check, con margen.
HEALTH_TIMEOUT=120

mode="full"
dry_run=""
for arg in "$@"; do
    case "$arg" in
        --data) mode="data" ;;
        --rollback) mode="rollback" ;;
        --dry-run) dry_run="--dry-run" ;;
        -h | --help)
            sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'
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

check_main() {
    [[ "$(git branch --show-current)" == "main" ]] ||
        fail "Estás en '$(git branch --show-current)'. Despliega desde main: git switch main"
    [[ -z "$(git status --porcelain --untracked-files=no)" ]] ||
        fail "Hay cambios sin commit. Guárdalos en un commit (y un PR) o descártalos."
    git fetch --quiet origin main
    [[ "$(git rev-parse HEAD)" == "$(git rev-parse origin/main)" ]] ||
        fail "Tu main no es igual a origin/main. Corre: git pull --ff-only"
}

remote() {
    if [[ -n "$dry_run" ]]; then
        echo "  (en seco) ssh $HOST \"$*\""
    else
        ssh "$HOST" "$@"
    fi
}

wait_healthy() {
    [[ -n "$dry_run" ]] && return 0
    echo "→ Esperando a que el contenedor esté sano (hasta ${HEALTH_TIMEOUT} s)…"
    local status=""
    for ((waited = 0; waited < HEALTH_TIMEOUT; waited += 5)); do
        sleep 5
        status="$(ssh "$HOST" "docker inspect -f '{{.State.Health.Status}}' $CONTAINER" || true)"
        if [[ "$status" == "healthy" ]]; then
            echo "✓ Sano."
            return 0
        fi
    done
    fail "El contenedor sigue '$status'. Revisa: ssh $HOST \"docker logs --tail 50 $CONTAINER\"
  Para volver a la versión anterior: scripts/deploy.sh --rollback"
}

copy_code() {
    echo "→ Código: solo los archivos que git conoce, del commit $(git rev-parse --short HEAD)."
    git ls-files -z | rsync -av --from0 --files-from=- $dry_run ./ "$HOST:$DIR/"
}

copy_data() {
    echo "→ Datos: data/ completo; cada archivo se coloca de golpe al final."
    # .export.lock solo sirve en tu máquina, mientras export.py escribe.
    rsync -av --delay-updates --exclude .export.lock $dry_run data/ "$HOST:$DIR/data/"
}

case "$mode" in
    rollback)
        echo "→ Volviendo a cic-dashboard:prev en $HOST."
        remote "docker tag cic-dashboard:prev cic-dashboard:latest && cd $DIR && docker compose up -d --no-build"
        wait_healthy
        ;;
    data)
        check_main
        copy_data
        ;;
    full)
        check_main
        copy_code
        copy_data
        echo "→ Guardando la imagen actual como :prev y reconstruyendo."
        remote "docker tag cic-dashboard:latest cic-dashboard:prev; cd $DIR && docker compose up -d --build"
        wait_healthy
        ;;
esac

[[ -n "$dry_run" ]] && echo "✓ En seco: no se cambió nada en $HOST." || true
