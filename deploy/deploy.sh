#!/bin/sh
# Despliega en el VPS una imagen que CI publicó desde main. Vive junto a compose.yaml.
#
# La llave de GitHub Actions está forzada a correr este script (command= en
# authorized_keys), así que lo único que GitHub puede mandar es el digest de la imagen, que
# llega en SSH_ORIGINAL_COMMAND. Tú también puedes correrlo con tu llave para volver a una
# versión anterior:   ~/cic-dashboard/deploy.sh sha256:<64 dígitos hexadecimales>
#
# Tras recrear el contenedor espera a que esté sano; si no lo logra, vuelve solo a la
# imagen que corría antes y termina con error, para que el job de GitHub falle a la vista.
set -eu

REPO="${DEPLOY_IMAGE_REPO:-ghcr.io/charecktowa/cic-dashboard}"
CONTAINER="cic-dashboard"
HEALTH_TIMEOUT="${DEPLOY_HEALTH_TIMEOUT:-150}"
HEALTH_INTERVAL="${DEPLOY_HEALTH_INTERVAL:-5}"

digest="${1:-${SSH_ORIGINAL_COMMAND:-}}"
hex="${digest#sha256:}"
# Exactamente "sha256:" y 64 dígitos hexadecimales en minúscula. Con case y no con grep:
# grep revisa línea por línea y aceptaría un digest válido seguido de otra línea.
case "$digest" in
    sha256:*) ;;
    *) echo "Se esperaba sha256:<64 dígitos hexadecimales>." >&2; exit 2 ;;
esac
case "$hex" in
    "" | *[!0-9a-f]*) echo "El digest solo lleva dígitos hexadecimales en minúscula." >&2; exit 2 ;;
esac
if [ "${#hex}" -ne 64 ]; then
    echo "El digest lleva 64 dígitos hexadecimales." >&2
    exit 2
fi

cd "$(dirname "$0")"

# Un despliegue a la vez, también si lo corres a mano mientras corre el de GitHub.
if command -v flock >/dev/null 2>&1; then
    exec 9>.deploy.lock
    flock -n 9 || { echo "Ya hay un despliegue en curso." >&2; exit 3; }
fi

# Un contenedor que se creó pero nunca arrancó no tiene salud: entonces, su estado (created).
health() {
    docker inspect -f '{{if .State.Health}}{{.State.Health.Status}}{{else}}{{.State.Status}}{{end}}' \
        "$CONTAINER" 2>/dev/null || echo "sin contenedor"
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

# up -d baja la imagen solo si no está: así también vuelve a una que solo existe aquí, como
# la que se construyó en el servidor antes de publicar en GHCR.
run() {
    IMAGE="$1"
    export IMAGE
    docker compose up -d --quiet-pull
}

# La imagen que corre ahora, para volver a ella si la nueva no arranca.
previous="$(docker inspect -f '{{.Config.Image}}' "$CONTAINER" 2>/dev/null || true)"
target="$REPO@$digest"

echo "→ Desplegando $target"
# Dentro del if, un error de compose no corta el script (set -e no aplica en condiciones):
# compose puede fallar después de quitar el contenedor viejo, y aun así hay que volver.
if run "$target" && wait_healthy; then
    echo "✓ Sano: $target"
    # Solo las imágenes sin etiqueta ni contenedor; las de GHCR se pueden volver a bajar.
    docker image prune --force >/dev/null
    exit 0
fi

echo "✗ No quedó sano ($(health)). Últimas líneas del log:" >&2
docker logs --tail 30 "$CONTAINER" >&2 2>&1 || true
if [ -n "$previous" ] && [ "$previous" != "$target" ]; then
    echo "→ Volviendo a $previous" >&2
    if run "$previous" && wait_healthy; then
        echo "✓ De vuelta en la versión anterior." >&2
    else
        echo "✗ La versión anterior tampoco quedó sana: revisa el servidor." >&2
    fi
fi
exit 1
