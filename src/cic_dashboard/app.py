"""El CIC en datos: a public dashboard for CIC students.

It only reads data/*.parquet, written by cic-export. It connects to no database,
and every chart is built from aggregated counts.

    uv run streamlit run src/cic_dashboard/app.py
"""

import logging

import streamlit as st


@st.cache_resource
def configure_logging() -> None:
    """What the app logs (searches, limits, DashScope failures) goes to `docker logs`.

    It uses the "cic" logger, with timestamp and level. Once per process: the cache keeps two
    sessions starting at the same time from adding the handler twice. The visitor's idea
    and IP are never logged.
    """
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    app_log = logging.getLogger("cic")
    app_log.addHandler(handler)
    app_log.setLevel(logging.INFO)


configure_logging()
st.set_page_config(page_title="El CIC en datos", page_icon="🔭", layout="wide")

# (file in ui/pages/, title, Material icon, public URL path). Files are named in English;
# the URL paths keep the Spanish addresses, and every shared ?persona= link, as they were.
PAGES = [
    ("home", "Inicio", "home", None),
    ("finder", "Encuentra tu lab", "explore", "encuentra"),
    ("labs", "Laboratorios", "science", "laboratorios"),
    ("advisors", "Asesores", "school", "asesores"),
    ("profile", "Perfil de asesor", "person_search", "perfil"),
    ("topics", "Temas", "trending_up", "temas"),
    ("collaboration", "Colaboración", "hub", "colaboracion"),
    ("production", "Producción", "article", "produccion"),
    ("about", "Acerca de", "info", "acerca"),
]
pages = [
    # The page without a URL path is the default one, served at "/".
    st.Page(
        f"ui/pages/{file}.py",
        title=title,
        icon=f":material/{icon}:",
        url_path=url_path,
        default=url_path is None,
    )
    for file, title, icon, url_path in PAGES
]
st.navigation(pages, position="top").run()
