# El CIC en datos

Tablero interactivo y público sobre la investigación del Centro de Investigación en
Computación (CIC) del IPN, pensado para estudiantes que buscan tema de tesis, laboratorio o
asesor. Hecho con Streamlit y Plotly.

| Página | Qué ofrece |
| --- | --- |
| Inicio | Cifras generales, "¿Sabías que…?" calculados con los datos y accesos a cada sección. |
| Encuentra tu lab | Escribes tu idea de tesis y te sugiere laboratorios y personas afines, con acceso a su perfil. |
| Laboratorios | Ranking, perfil de cada laboratorio, comparación en radar y mapa de temas. |
| Asesores | Panorama de todas las personas: quién participa en más tesis y con qué rol, y "publicar vs. dirigir". |
| Perfiles | Buscador y perfil de una persona: tesis, producción por año, temas, colaboración y OpenAlex. Se comparte con `?persona=`. |
| Temas | Seguir términos en el tiempo, temas que crecen o van a la baja, español vs. inglés. |
| Colaboración | Mapa de calor entre laboratorios, flujo de codirección y duplas frecuentes. |
| Producción | Productos por año, crecimiento animado por laboratorio, proyectos y revistas. |
| Acerca de | Fuente, qué no se publica, cómo leer las cifras y limitaciones. |

## Qué se publica y qué no

- `cic-export` lee la base `cic_scrape` y escribe en `data/` archivos Parquet **agregados**:
  conteos por año, laboratorio, rol, revista, término o persona investigadora. Las únicas
  excepciones son los títulos de artículos, congresos y proyectos del personal investigador,
  y los de tesis con sus directores y comité. No escribe ids ni datos de estudiantes: el
  catálogo ni siquiera guarda al alumno de cada tesis.
- La app solo lee `data/` y no tiene conexión a la base de datos. «Encuentra tu lab» puede
  enviar la idea de búsqueda a DashScope para calcular un embedding; el resto de la app no
  hace llamadas a servicios externos. No se ofrecen tablas de títulos ni botones de descarga.
- Los términos que aparecen en menos de tres títulos se descartan.
- Los títulos visibles son del personal investigador: sus artículos y congresos del catálogo
  del CIC, con año y tipo; los de [OpenAlex](https://openalex.org) (CC0), con enlace a su DOI
  cuando lo tienen; y sus proyectos de investigación, con años y rol. Todos sus integrantes
  son personal del CIC.
- Las tesis muestran título, nivel, directores y comité, **nunca al alumno**. Solo se nombra
  a quien ya aparece en el tablero; el resto se cuenta ("y 2 personas más"). Las tesis que
  indexa OpenAlex siguen ocultas, porque ahí el autor suele ser el alumno.

Lo que una gráfica muestra llega al navegador: los valores del tooltip se pueden leer y la
barra de Plotly guarda un PNG. Que todo esté agregado antes es lo que lo vuelve inofensivo.

## Estructura

Dos paquetes en `src/`: la app, que es lo único que entra en la imagen de Docker, y el
pipeline, que corre en tu máquina. La app nunca importa el pipeline.

```
src/cic_dashboard/            la app (Streamlit)
  app.py                      navegación; las URL públicas siguen en español (/perfil, /encuentra…)
  config.py                   dónde está data/ (o CIC_DATA_DIR), el año en curso y la llave de DashScope
  domain.py                   vocabulario del catálogo que comparten la app y el pipeline
  text.py                     cómo se parte un texto en términos; lo usan la app y el export
  http_json.py                POST JSON con reintentos, sin datos de la petición en los errores
  snapshot/                   la instantánea, sin Streamlit
    store.py                  lee cada tabla una vez y la relee si cambia su archivo
    analytics.py              términos afines, tendencias y términos característicos
  search/                     Encuentra tu lab, sin Streamlit
    corpus.py index.py        BM25 con índice invertido; el índice de vectores validado
    ranking.py recommend.py   coseno, fusión con BM25 y reranker; evidencia por asesor/laboratorio
    service.py                qué búsqueda corre y por qué (semántica o por términos)
    limits.py billing.py      topes de búsquedas pagadas y su cobro, una vez por acción
  llm/dashscope.py            DashScopeClient: embeddings, reranker y chat, validados
  llm/assistant.py            áreas vecinas y resúmenes con Qwen3.7 Flash, verificados
  ui/                         theme, charts, widgets, markdown y format, que usan las páginas
  ui/profile/                 el perfil de una persona (página y diálogo), por secciones
  ui/pages/                   una página por archivo
src/cic_pipeline/             solo en tu máquina
  export/                     base de datos → data/*.parquet        (cic-export)
    db.py                     el catálogo, leído en una sola transacción de solo lectura
    people.py stats.py        personas, perfiles, totales y pares de laboratorios
    venues.py terms.py        revistas y congresos; términos e idioma de cada título
    titles.py                 los únicos títulos que se publican
  storage.py                  candado y publicación atómica de data/, para todos los pasos
  title_index.py              títulos públicos → vectores Qwen        (cic-title-index)
  openalex.py                 métricas y trabajos de OpenAlex         (cic-openalex)
  snii.py                     nivel en el padrón del SNII             (cic-snii)
  compare_snapshots.py        qué cambió entre dos instantáneas       (cic-compare-snapshots)
  chat_eval/                  preguntas de prueba al chat real        (cic-chat-eval)
tests/                        pruebas con un catálogo inventado (sin base de datos)
.streamlit/                   configuración: sin menú de desarrollador ni trazas de error
Dockerfile                    imagen solo con src/cic_dashboard (sin pipeline, psycopg ni Lingua)
compose.yaml                  servicio para el VPS, detrás de Nginx Proxy Manager
```

## 1. Construir la instantánea (en tu máquina)

Necesitas la base `cic_scrape` corriendo (en `theiss-match-cic`: `docker compose up -d db` y
`db/setup.sh`). La conexión se lee de `POSTGRES_HOST`, `POSTGRES_PORT`, `POSTGRES_USER`,
`POSTGRES_PASSWORD` y `POSTGRES_DB`; todas salvo la contraseña tienen valores por defecto para
el entorno local. Copia `.env.example` a `.env` (está en `.gitignore`) y pon ahí la contraseña.

```bash
uv run --env-file .env --group export cic-export
```

El grupo `export` añade `psycopg` y [Lingua](https://github.com/pemistahl/lingua-py), que
decide si cada título está en español o en inglés. La app no los necesita y la imagen no
los instala.
`data/` está en `.gitignore`: se copia al servidor aparte.

## 1a. Índice semántico de «Encuentra tu lab» (opcional)

Después de `cic-export`, genera el índice de títulos con tu llave de DashScope:

```bash
uv run --env-file .env cic-title-index
```

La API recibe los títulos públicos únicos del catálogo; el índice local contiene el vector y
los vínculos a asesores, laboratorios y fuentes. Las tesis se vinculan solo con Director 1 y
Director 2; no se envían nombres del comité ni datos de estudiantes. Se excluyen los trabajos
de OpenAlex en esta primera versión porque el Parquet conserva una selección por citas.
`cic-export` no borra `data/title_embeddings.parquet`. Después de cada exportación vuelve a
correr `cic-title-index`: reutiliza los vectores ya calculados, solo paga los títulos
nuevos y actualiza los vínculos con asesores y laboratorios. Si una corrida se corta, los
vectores ya pagados quedan en `data/.title-embeddings-checkpoint.parquet` y la siguiente los
reutiliza. Si olvidas reconstruirlo, la página lo nota: el índice guarda la fecha y la
generación de su exportación y, si no coinciden con las de `data/`, usa la búsqueda por
términos hasta que lo reconstruyas. El archivo se copia al VPS con
los demás datos y no se versiona.

Al presionar **Buscar afinidades**, la idea escrita por el visitante se envía a Alibaba Cloud
para obtener su vector. BM25 también busca coincidencias literales en el catálogo y Reciprocal
Rank Fusion combina ambos rankings. La página limita la entrada a 500 caracteres y conserva
los resultados en caché temporal para evitar llamadas repetidas durante los reruns de Streamlit.
Si falta la llave o el índice, o si falla el servicio, «Encuentra tu lab» usa la búsqueda local
por términos. No se deben introducir datos personales o confidenciales en la idea.

Cada búsqueda semántica se cobra a la llave: unos $0.0007 con una idea corta y hasta $0.0017
con una de 500 caracteres, casi todo del reranker. `search/limits.py` pone tres topes: 300
búsquedas por hora por visitante (la IP que reporta Cloudflare, que un salón o el campus
pueden compartir), 600 por hora y 3,000 por día en todo el sitio; abrir el resumen con IA de
un perfil, pedir áreas cercanas o que el chat busque un tema cuenta como una búsqueda. Con
ellos el gasto máximo ronda $5.10 al día; pasado un tope, la página usa la búsqueda por
términos. El chat tiene además los suyos (`chat/limits.py`): 30 mensajes por hora por pestaña,
300 por hora y 750 por día por IP, 1,500 por día en todo el sitio y $8 al mes. Los contadores
viven en memoria, salvo el gasto mensual del chat: bastan porque la app corre en un solo
proceso, y se reinician con el contenedor. La cuenta de Alibaba Cloud tiene además su propio
límite de $20 al mes, que comparten el buscador, el chat y las pruebas locales; las búsquedas
que hace el chat no entran en sus $8. Configura también una alerta de gasto en su consola.

Dos ayudas usan además Qwen3.7 Flash (~$0.03 por millón de tokens de entrada y $0.13 de
salida), por la ruta compatible con OpenAI del mismo servidor y con la misma llave, y solo
cuando el visitante las pide: sugerir áreas cercanas cuando una palabra no tiene trabajos en
el catálogo, y resumir por qué una persona encaja al abrir el desplegable de su perfil desde
«Encuentra tu lab» (apoyándose en los resúmenes de `openalex_abstracts.parquet` cuando están
disponibles).
Cada una cuesta unos $0.0001, cuenta en los mismos topes y se verifica contra el catálogo
(`llm/assistant.py`): una sugerencia necesita un par de palabras con títulos, y el resumen
solo puede citar, por número, las obras que recibió.

Cada búsqueda, cada ayuda con IA y cada tope alcanzado deja una línea en el log, sin la idea
ni la IP del visitante; las fallas de DashScope dejan su código. Como el código, los logs y la
salida de los scripts están en inglés. Para ver cómo va el día:

```bash
docker logs --since 24h cic-dashboard 2>&1 | grep " cic\."
```

Si aparece seguido `limit reached: hour` o `day`, los topes se quedan cortos. `compose.yaml`
rota los logs (3 archivos de 10 MB como máximo) y los fecha en la hora del centro de México
(UTC−6).

## 1b. Métricas y publicaciones de OpenAlex (opcional)

`openalex.py` vincula a cada persona investigadora con su perfil de
[OpenAlex](https://openalex.org) y trae citas, índice h, citas por año, en qué revistas y
congresos publica, sus trabajos más citados y los resúmenes y temas de sus publicaciones
(`data/openalex_abstracts.parquet`). También cuenta las revistas de todo el CIC y
de cada laboratorio con una sola consulta por grupo, para que un trabajo con varios autores
del CIC cuente una vez. Los resúmenes de OpenAlex no cambian el orden de la búsqueda semántica
(ver `evals/abstracts-2026-12/`): se usan después de recuperar las obras, tanto en los resúmenes
con IA de «Encuentra tu lab» como en el chat para explicar de qué trata una publicación concreta
cuando el visitante lo pide. Los datos de OpenAlex son de dominio público (CC0). Corre en tu
máquina, después de `cic-export`; el VPS nunca llama a OpenAlex.

Si tienes una [llave gratuita de OpenAlex](https://openalex.org/settings/api-key), ponla en
`OPENALEX_API_KEY` dentro de `.env`: es opcional y multiplica el presupuesto diario. Se manda
en la cabecera `Authorization`, nunca en la URL.

```bash
uv run --env-file .env cic-openalex match  # propone un autor de OpenAlex por persona
uv run --env-file .env cic-openalex fetch  # trae métricas y trabajos de los revisados
```

`match` escribe `openalex_authors.csv` con una columna `status`:

- `auto`: nombre parecido y afiliación al IPN. Suele estar bien, pero revísalo.
- `revisar`: dudoso, o dos personas apuntan al mismo autor. Corrige el id a mano.
- `corregido`: corregido a mano.
- `sin coincidencia`: sin candidato; busca a la persona en openalex.org si quieres agregarla.

Una persona partida en varios perfiles de OpenAlex lleva sus ids separados por `|`; `fetch`
los suma. El CSV está versionado para que las correcciones no se pierdan. Sin los archivos
`openalex_*`, la pestaña **Publicaciones** del perfil simplemente lo indica.

## 1c. Nivel en el SNII (opcional)

`snii.py` vincula a cada persona investigadora con el
[padrón del SNII](https://www.datos.gob.mx/dataset/sistema_nacional_investigadoras_investigadores_snii_s191)
que publica SECIHTI en datos.gob.mx (CC BY 4.0) y escribe `data/snii.parquet` con su nivel y
su vigencia. El servidor de datos.gob.mx rechaza las descargas que no vienen de un navegador,
así que el CSV se descarga a mano; el nombre del archivo dice el corte (`2s_2025`):

```bash
uv run cic-snii ~/Downloads/s191_snii_2s_2025.csv
```

El padrón no distingue al CIC de otros centros del IPN, así que el vínculo es por nombre
completo, sin acentos y dentro del IPN. No se asigna nada si el padrón solo tiene un nombre
más largo, si hay varios registros con el mismo nombre o si dos personas reclaman el mismo;
el script lista esos casos para revisarlos a mano. Quien no aparece no queda en la tabla: el tablero
muestra el nivel de quien está y nunca dice que alguien no está. Tampoco publica los montos
del estímulo. Sin `snii.parquet`, el perfil y los laboratorios simplemente no muestran el
nivel.

## 2. Probar en local

```bash
uv run --env-file .env streamlit run src/cic_dashboard/app.py
```

Sin `DASHSCOPE_API_KEY` o sin `data/title_embeddings.parquet`, la búsqueda usa el modo local
por términos.

## 3. Desplegar en el VPS

### Despliegue continuo

Cada merge a `main` publica la imagen en GHCR y la despliega **cuando tú lo apruebas** en
GitHub; el VPS no construye nada. Si la imagen nueva no queda sana, el servidor vuelve solo a
la anterior. La configuración inicial (una llave restringida, la huella del servidor y el
environment `production`) y el día a día están en [`deploy/README.md`](deploy/README.md).

Lo que no pasa por GitHub lo copias tú con `deploy/sync.sh`, que se niega a correr fuera de
un `main` limpio y al día:

```bash
deploy/sync.sh             # data/; la app relee las tablas sin reiniciar
deploy/sync.sh --config    # compose.yaml y deploy.sh, cuando cambian
deploy/sync.sh --dry-run   # muestra qué copiaría, sin cambiar nada
```

Para habilitar la búsqueda semántica, crea en el VPS un `.env` con `DASHSCOPE_API_KEY` y
`PROXY_NETWORK`; Compose entrega la clave solo al proceso servidor. Tu `.env` local, con la
contraseña de Postgres y la llave de OpenAlex, nunca se copia.

### Conectar con Nginx Proxy Manager

El contenedor no publica puertos: se une a la red de Docker de Nginx Proxy Manager y NPM le
llega por nombre. Busca cómo se llama esa red en el VPS:

```bash
docker network ls
```

Si no es `npm_default`, añade `PROXY_NETWORK` al `.env` del VPS. Conserva ahí también
`DASHSCOPE_API_KEY`; no copies las credenciales de Postgres ni OpenAlex desde tu máquina.
Después, el despliegue continuo levanta el servicio (ver `deploy/README.md`).

En Nginx Proxy Manager, crea un **Proxy Host**:

- **Domain Names**: el subdominio que elijas, por ejemplo `cic.tudominio.com`.
- **Scheme** `http`, **Forward Hostname** `cic-dashboard`, **Forward Port** `8501`.
- Activa **Websockets Support** (Streamlit no funciona sin él) y **Block Common Exploits**.
- En **SSL**: tu certificado (Let's Encrypt con reto DNS de Cloudflare, o un Origin
  Certificate de Cloudflare), con **Force SSL** y **HTTP/2**.

### Cloudflare

- Registro DNS del subdominio **con proxy** (nube naranja).
- **SSL/TLS** en modo **Full (strict)**.
- **WebSockets** activado (viene activado por defecto en *Network*).
- Opcional: una regla de *rate limiting* o *Bot Fight Mode* si ves tráfico abusivo.

## Seguridad

### Lo que ya trae el proyecto

- **Sin base de datos ni datos de estudiantes.** Los títulos de tesis son públicos y el
  catálogo no guarda al alumno. La clave de DashScope se configura como variable de entorno
  del contenedor y solo se usa en el servidor Python.
- **Los Parquet no se sirven por la web.** `enableStaticServing = false` y `data/` no está en
  ninguna ruta pública; tampoco va dentro de la imagen, se monta aparte.
- **Contenedor endurecido**: usuario sin privilegios (uid 1000), disco de solo lectura,
  `cap_drop: ALL`, `no-new-privileges`, sin puertos publicados y 512 MB de memoria máxima.
- **Gasto acotado en DashScope**: la búsqueda semántica tiene topes por visitante, por hora y
  por día (`search/limits.py`). El límite por visitante usa `CF-Connecting-IP`, que solo es
  confiable si al servidor únicamente llega Cloudflare (punto 1 de la lista siguiente).
- **Lo que escriben los visitantes no ejecuta nada**: no hay SQL, `eval` ni
  `unsafe_allow_html`; el campo se limita a 500 caracteres y solo se envía al proveedor al
  presionar Buscar.
- **Sin detalles internos para visitantes**: ni trazas de error ni menú de desarrollador.
  La protección XSRF de Streamlit viene activada.

### Lo que depende del VPS

1. **Que solo Cloudflare llegue al servidor.** Si alguien conoce la IP del VPS puede saltarse
   Cloudflare. Abre los puertos 80 y 443 solo a los
   [rangos de Cloudflare](https://www.cloudflare.com/ips/), por ejemplo con `ufw`:

   ```bash
   for ip in $(curl -s https://www.cloudflare.com/ips-v4) $(curl -s https://www.cloudflare.com/ips-v6); do
       sudo ufw allow proto tcp from "$ip" to any port 80,443
   done
   ```

   Ojo: Docker publica puertos saltándose `ufw`, así que revisa que el `compose` de Nginx
   Proxy Manager no exponga 80/443 a todo internet, o usa un **Cloudflare Tunnel**, que no
   abre ningún puerto.
2. **El panel de Nginx Proxy Manager (puerto 81) no debe ser público.** Publícalo solo en
   `127.0.0.1:81` y entra con un túnel SSH (`ssh -L 8181:127.0.0.1:81 vps`).
3. **SSH solo con llave**, sin contraseña ni acceso directo de root
   (`PasswordAuthentication no`, `PermitRootLogin no`), y actualizaciones automáticas del
   sistema (`unattended-upgrades` en Debian/Ubuntu).
4. **Límite de visitas en Cloudflare.** El riesgo realista es la saturación: cada visitante
   abre un websocket. Una regla de *rate limiting* (por ejemplo, 60 peticiones por minuto por
   IP) y *Bot Fight Mode* lo cubren casi todo; el límite de memoria evita que tumbe el VPS.
5. **Permisos de los datos.** Que solo el usuario del contenedor los lea:

   ```bash
   sudo chown -R 1000:1000 ~/cic-dashboard/data && sudo chmod 700 ~/cic-dashboard/data && sudo chmod 600 ~/cic-dashboard/data/*
   ```

   Si tu usuario del VPS no es el uid 1000 (`id -u`), después necesitarás `sudo` para
   actualizar `data/`.

6. **Parches.** De vez en cuando, en *Actions* → *CI* → *Run workflow* sobre `main`:
   reconstruye la imagen con la base más reciente de Python y Debian y la despliega con tu
   aprobación. Las de Streamlit y demás paquetes llegan al actualizar `uv.lock` en un PR.

### ¿Por qué los datos no están cifrados?

La app necesita descifrarlos para dibujar las gráficas, así que la llave tendría que vivir en
el mismo servidor: quien saque el archivo del VPS también puede sacar la llave. Además, cada
gráfica le envía sus números al navegador. Cifrar solo tiene sentido para las copias que salen
del servidor, como los respaldos.

## 4. Actualizar los datos

Todo corre en tu máquina; al VPS solo llega `data/` al final. Antes de empezar, respalda la
instantánea publicada: es contra la que se compara la nueva. Primero confirma que tu `data/`
es la que está en el VPS: si exportaste antes sin publicar, la comparación no mostraría esos
cambios.

```bash
deploy/sync.sh --dry-run
```

Respalda en una carpeta nueva; `mkdir` sin `-p` se niega a reusar una que ya existe y a
mezclar dos respaldos. Si `--dry-run` no listó ningún archivo de `data/`, copia la tuya:

```bash
backup=~/Documents/cic-dashboard-backups/$(date +%F-%H%M)
mkdir -p ~/Documents/cic-dashboard-backups && mkdir "$backup" && cp -Rp data "$backup/cic-dashboard-data"
```

Si listó alguno, tu copia local no es la publicada: en lugar del `cp`, trae la del VPS
(`rsync -av vps:cic-dashboard/data/ "$backup/cic-dashboard-data/"`).

1. **Captura.** Recaptura el sitio del CIC y carga la base `cic_scrape` en
   `theiss-match-cic` (ver su README).
2. **Exportación.** `uv run --env-file .env --group export cic-export` (sección 1).
3. **SNII.** Si SECIHTI publicó un corte nuevo, descárgalo a mano y corre
   `uv run cic-snii ~/Downloads/s191_snii_01s_2026.csv` (sección 1c). Si no, vuelve a
   correr el último corte: `cic-export` deja `snii.parquet` como estaba, y solo `cic-snii`
   vincula a quien entró o cambió de nombre en esta exportación.
4. **OpenAlex.** `uv run --env-file .env cic-openalex match` si entró gente nueva (las
   filas marcadas `corregido` se conservan) y después
   `uv run --env-file .env cic-openalex fetch` (sección 1b).
5. **Índice semántico.** `uv run --env-file .env cic-title-index` (sección 1a);
   solo paga los títulos nuevos.
6. **Comparación.** Revisa qué cambió antes de publicar:

   ```bash
   uv run --env-file .env cic-compare-snapshots "$backup/cic-dashboard-data" data --openalex
   ```

   Lista las filas de cada tabla, las cifras generales, qué personas, laboratorios, tesis,
   productos y proyectos entran o salen, y quién cambió de conteos (una tesis que cambia de
   director, por ejemplo) o de laboratorio. Avisa si un vínculo del SNII u OpenAlex se quedó con
   un nombre que ya no está en el tablero y si falta reconstruir el índice. Con `--openalex`
   mide qué fracción de los títulos del CIC de cada persona está en su perfil: debajo del
   30 % lo marca para revisar y propone otros perfiles del IPN con el mismo nombre (así se
   encontró un vínculo equivocado en diciembre de 2026). Sin `--openalex` no llama a ninguna
   API. Corrige lo que haga falta en `openalex_authors.csv` (en un PR), con `status` en
   `corregido` en cada fila que toques: `match` regenera las demás y desharía tu corrección.
   Después repite desde el paso 4.
7. **Publicación.** Desde un `main` limpio y al día:

   ```bash
   deploy/sync.sh --dry-run
   deploy/sync.sh
   ```

   `sync.sh` excluye los archivos ocultos de `data/` (el candado, las carpetas de staging y
   el punto de control del índice), que solo sirven en tu máquina; si alguna vez copias
   `data/` a mano, exclúyelos también
   (`rsync -av --delay-updates --exclude '.*' data/ vps:cic-dashboard/data/`).
   Revisa además que el `.env` del VPS siga teniendo `DASHSCOPE_API_KEY` y `PROXY_NETWORK`,
   sin las credenciales de Postgres ni de OpenAlex. Para ver solo los nombres, sin valores:
   `ssh vps "cut -d= -f1 cic-dashboard/.env"`.

No hace falta reiniciar ni reconstruir nada: la app vuelve a leer cada tabla en cuanto
cambia la fecha de modificación de su archivo. `rsync` reemplaza cada archivo de golpe, así
que nunca se lee uno a medio copiar, y con `--delay-updates` deja listos todos los archivos
nuevos y los coloca juntos al final: una página no mezcla tablas viejas y nuevas mientras
dura la copia.

## Desarrollo

```bash
uv sync --all-groups          # app, export y herramientas
uv run pre-commit install     # los mismos chequeos que CI, en cada commit
uv run pytest                 # pruebas
```

Los comandos `cic-*` y los imports de `cic_dashboard`/`cic_pipeline` dependen de un
archivo `.pth` dentro de `.venv`. Si el repositorio vive en una carpeta de iCloud
(`~/Documents`, `~/Desktop`), macOS lo marca como oculto y Python 3.13 lo ignora: verás
`ModuleNotFoundError`. Pon el entorno fuera de iCloud, por ejemplo con
`export UV_PROJECT_ENVIRONMENT=~/.venvs/cic-dashboard`, y vuelve a correr `uv sync`.

Las pruebas no usan la base de datos ni `data/`: `tests/conftest.py` inventa un catálogo
pequeño y lo pasa por `export.build()`, el mismo camino que siguen los datos reales. Así
se prueban las páginas y, además, que **ningún título ni id llegue a la instantánea**.

### Evaluar el chat

`cic-chat-eval` le hace al chat real las preguntas de `tests/eval/` y escribe un informe en
`var/chat-eval/<fecha>/` (fuera de git). Usa la API de pago, así que CI no lo corre:

```bash
uv run --env-file .env cic-chat-eval --dry-run   # solo cuenta turnos y costo
uv run --env-file .env cic-chat-eval             # unos 10 minutos; se detiene en 2 USD
```

El límite no cuenta las búsquedas. Otro modelo marca las respuestas dudosas: léelas antes de
creer su cuenta. Las reglas para agregar preguntas están en `tests/eval/README.md`.

### Integración continua

CI (`.github/workflows/ci.yml`) corre ruff, mypy, bandit y pytest, y construye la imagen
de Docker. Dependabot propone actualizaciones mensuales de uv, GitHub Actions, pre-commit y
las imágenes base, con una semana de espera.

## Licencia y fuente

El código se distribuye bajo la [Licencia Apache 2.0](LICENSE); ver también
[NOTICE](NOTICE).

Los datos **no** forman parte del repositorio. Se calculan a partir del sitio del Centro de
Investigación en Computación del Instituto Politécnico Nacional,
[www.cic.ipn.mx](https://www.cic.ipn.mx), cuyo contenido puede reproducirse con fines no
lucrativos, sin mutilarlo y citando la fuente completa y su dirección electrónica. El
tablero cita esa fuente en cada página. Es un proyecto independiente y sin fines de lucro,
sin relación oficial con el IPN ni el CIC.
