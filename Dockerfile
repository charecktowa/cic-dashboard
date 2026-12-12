FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.1 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1

RUN useradd --create-home --uid 1000 app
# The chat's SQLite file lives in /app/var, a named volume (the rest of the container is
# read-only). A new volume takes this folder's owner, so the app user can write to it.
RUN mkdir -p /app/var && chown app:app /app/var
WORKDIR /app

# Only the app's dependencies: the export group (psycopg) stays out.
# --no-build: wheels only, so no sdist runs its build script in the image.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project --no-build

COPY .streamlit ./.streamlit
# Only the app package: src/cic_pipeline (export, OpenAlex, SNII) runs on your machine.
COPY src/cic_dashboard ./src/cic_dashboard

USER app
# The project is not installed: the package is imported from src/.
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH=/app/src
EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8501/_stcore/health')"

CMD ["streamlit", "run", "src/cic_dashboard/app.py", "--server.address", "0.0.0.0", "--server.port", "8501"]
