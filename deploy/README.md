# Despliegue continuo

Cada merge a `main` que pasa CI se publica solo y se despliega **cuando tú lo apruebas**:

1. CI corre `quality` y `docker`, como en cualquier PR.
2. `publish` construye la imagen y la sube a `ghcr.io/charecktowa/cic-dashboard`, etiquetada
   con el commit. El VPS ya no construye nada.
3. `deploy` espera tu aprobación en el environment `production`. Al aprobarlo, entra al VPS
   por SSH con una llave que **solo puede ejecutar `deploy.sh`** y le manda el digest de la
   imagen. `deploy.sh` rechaza cualquier otra cosa, recrea el contenedor con esa imagen
   exacta y espera a que esté sano. Si no lo logra, vuelve solo a la imagen anterior y el job
   falla a la vista.

Ningún PR publica ni despliega, y los secretos del VPS solo existen para ese job en `main`.
**Los datos nunca pasan por GitHub**: van de tu máquina al VPS con `deploy/sync.sh`.

## Por qué es seguro

- **La llave no abre una terminal.** `authorized_keys` le fuerza `deploy.sh` (`command=`) y le
  quita terminal, túneles y reenvíos (`restrict`). Pida lo que pida, solo corre ese script, y
  el script solo acepta `sha256:` seguido de 64 dígitos hexadecimales.
- **Es una llave solo para esto.** Si se filtrara, la revocas borrando una línea, sin tocar tu
  acceso. Su parte privada vive solo en GitHub: la borras de tu máquina al terminar.
- **GitHub no puede hablar con otro servidor.** La huella del VPS va en un secreto y la
  conexión exige que coincida (`StrictHostKeyChecking=yes`).
- **Nada llega sin tu clic.** El environment pide tu aprobación y solo acepta `main`, que ya
  exige PR, CI verde y commits firmados.
- **Se despliega un digest, no una etiqueta.** Lo que corre es exactamente lo que construyó
  CI desde ese commit; una etiqueta como `latest` podría moverse.
- **Sin acciones de terceros con permisos.** `publish` usa la CLI de docker del runner, y es el
  único job que puede escribir en GHCR; `deploy` no tiene ningún permiso del repositorio.

## Configuración, una sola vez

Todo se corre en tu máquina, desde la raíz del repositorio, salvo donde dice VPS. Los pasos 1
a 5 se hacen **antes de fusionar** el PR que agrega esto; el 6, justo después.

### 1. Datos del servidor

Se toman de tu `~/.ssh/config` (el host `vps`) y quedan en variables de esta terminal. Usa la
misma terminal para los pasos siguientes.

```bash
eval "$(ssh -G vps | awk '/^hostname /{print "HOST="$2} /^port /{print "PORT="$2} /^user /{print "DEPLOY_USER="$2}')"
echo "$DEPLOY_USER@$HOST:$PORT"
```

### 2. Una llave solo para desplegar

Sin contraseña, porque GitHub Actions no puede escribirla; lo que la protege es el comando
forzado del paso 3.

```bash
ssh-keygen -t ed25519 -a 100 -N "" -C "github-actions-deploy@cic-dashboard" -f ~/.ssh/cic_deploy
```

### 3. Autorizarla en el VPS, restringida a `deploy.sh`

Agrega la llave pública a `authorized_keys` con `restrict` y el comando forzado. La ruta es
absoluta porque `command=` no pasa por tu `cd`:

```bash
REMOTE_HOME=$(ssh vps 'printf %s "$HOME"')
line="restrict,command=\"$REMOTE_HOME/cic-dashboard/deploy.sh\" $(cat ~/.ssh/cic_deploy.pub)"
ssh vps "umask 077; printf '%s\n' '$line' >> ~/.ssh/authorized_keys"
```

Comprueba que **no** abre una terminal: en lugar de listar `/`, corre el comando forzado. Como
`deploy.sh` llega al VPS hasta el paso 6, por ahora responde `deploy.sh: No such file or
directory`; después, `Expected sha256:<64 hex digits>.`. Si ves la lista de archivos, detente.

```bash
ssh -i ~/.ssh/cic_deploy -o IdentitiesOnly=yes -p "$PORT" "$DEPLOY_USER@$HOST" 'ls -la /'
```

### 4. La huella del VPS, verificada

Pide la huella al servidor por la red y compárala con la que el propio servidor reporta por
tu conexión de siempre. **Deben ser iguales**; si no, detente.

```bash
ssh-keyscan -p "$PORT" -t ed25519 "$HOST" 2>/dev/null > /tmp/cic_known_hosts
ssh-keygen -lf /tmp/cic_known_hosts
ssh vps 'ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub'
```

### 5. El environment `production` y sus secretos

Crea el environment con tu aprobación obligatoria y solo para `main`:

```bash
REPO=charecktowa/cic-dashboard
ME=$(gh api user --jq .id)
gh api -X PUT "repos/$REPO/environments/production" --input - <<EOF
{"reviewers": [{"type": "User", "id": $ME}],
 "deployment_branch_policy": {"protected_branches": true, "custom_branch_policies": false}}
EOF
```

Guarda los secretos **en el environment**, no en el repositorio, leyéndolos de archivos o
variables para que nunca pasen por el portapapeles ni por la pantalla:

```bash
gh secret set DEPLOY_HOST --env production --body "$HOST"
gh secret set DEPLOY_PORT --env production --body "$PORT"
gh secret set DEPLOY_USER --env production --body "$DEPLOY_USER"
gh secret set DEPLOY_SSH_KEY --env production < ~/.ssh/cic_deploy
gh secret set DEPLOY_KNOWN_HOSTS --env production < /tmp/cic_known_hosts
```

Y borra la parte privada de tu máquina: ya vive en GitHub, y si algún día hiciera falta otra,
se genera una nueva.

```bash
rm ~/.ssh/cic_deploy /tmp/cic_known_hosts
```

### 6. Después de fusionar: el primer despliegue

Al fusionar, `publish` sube la primera imagen y `deploy` se queda esperando tu aprobación.
Antes de aprobarlo:

1. **Haz pública la imagen.** En GitHub, tu perfil → *Packages* → `cic-dashboard` →
   *Package settings* → *Change visibility* → *Public*. Solo lleva el código público del
   repositorio: `.dockerignore` deja fuera `data/` y `.env`. Así el VPS la baja sin
   credenciales.
2. **Copia al VPS la configuración nueva** (`compose.yaml` ya no construye, y `deploy.sh` es
   el script que corre la llave):

   ```bash
   git switch main && git pull --ff-only
   deploy/sync.sh --config
   ```

3. **Aprueba el despliegue** en la pestaña *Actions* del repositorio (o en la app de GitHub).

## Día a día

- **Código:** fusionas el PR y apruebas el despliegue en *Actions*. Nada más.
- **Datos:** `cic-export`, `cic-openalex` o `cic-snii` en tu máquina, y luego `deploy/sync.sh`.
  La app relee las tablas sin reiniciar.
- **Si cambia `compose.yaml` o `deploy/deploy.sh`:** después de fusionar y **antes de aprobar
  el despliegue**, `deploy/sync.sh --config`. Si ya lo aprobaste, el contenedor corre con la
  configuración vieja (sin el volumen `chat-var`, el chat se cierra): sincroniza y vuelve a
  desplegar la misma imagen con `ssh vps '~/cic-dashboard/deploy.sh sha256:<digest>'`
  (el digest sale en el log del despliegue).
- **Chat:** su telemetría, los reportes y el gasto del mes viven en el volumen `chat-var`
  (`/app/var/chat.sqlite`), que sobrevive a los despliegues. Los totales, sin texto de nadie:

  ```bash
  ssh vps 'docker exec cic-dashboard python -m cic_dashboard.chat.stats --days 7'
  ```
- **Volver a una versión anterior:** con tu llave, no desde *Actions*. GitHub solo despliega
  la punta de `main`, aunque vuelvas a correr una ejecución vieja; regresar es una decisión
  tuya. Toma el digest del log de aquel despliegue (`→ Deploying …@sha256:…`) y córrelo:

  ```bash
  ssh vps '~/cic-dashboard/deploy.sh sha256:<digest>'
  ```

  Si solo sabes el commit: cada imagen lleva en GHCR su commit completo como etiqueta, así
  que `docker buildx imagetools inspect ghcr.io/charecktowa/cic-dashboard:$(git rev-parse
  <commit>)` te da su digest.
- **Revocar la llave:** borra su línea (`github-actions-deploy@cic-dashboard`) de
  `~/.ssh/authorized_keys` en el VPS y el secreto `DEPLOY_SSH_KEY` en GitHub.

## Revisa también en el VPS

- **SSH debe aceptar conexiones de GitHub.** Los runners salen de muchas IPs, así que el puerto
  de SSH no puede estar limitado a la tuya (`sudo ufw status`). Con solo llaves, sin root y con
  `fail2ban`, exponerlo es razonable; si prefieres no hacerlo, la alternativa es Tailscale.
- **`sshd_config` dice `PasswordAuthentication` dos veces** (`no` en la línea 66 y `yes` en la
  132). Hoy manda la primera, así que las contraseñas están apagadas, pero borra la de la 132
  para que no se encienda por accidente, y confírmalo con
  `sudo sshd -T | grep -i passwordauthentication`.
