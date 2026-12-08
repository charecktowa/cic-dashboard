FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.1 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1

RUN useradd --create-home --uid 1000 app
WORKDIR /app

# Solo las dependencias de la app: el grupo export (psycopg) se queda fuera.
# --no-build: solo wheels, ningún sdist corre su script de build en la imagen.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project --no-build

COPY .streamlit ./.streamlit
# Solo el paquete de la app: src/cic_pipeline (export, OpenAlex, SNII) corre en tu máquina.
COPY src/cic_dashboard ./src/cic_dashboard

USER app
# Sin instalar el proyecto: el paquete se importa desde src/.
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH=/app/src
EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8501/_stcore/health')"

CMD ["streamlit", "run", "src/cic_dashboard/app.py", "--server.address", "0.0.0.0", "--server.port", "8501"]
