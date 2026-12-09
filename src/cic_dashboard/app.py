"""El CIC en datos: un tablero público para estudiantes del CIC.

Solo lee data/*.parquet, escrito por cic-export. No se conecta a ninguna base de
datos y todas las gráficas se construyen con conteos agregados.

    uv run streamlit run src/cic_dashboard/app.py
"""

import logging

import streamlit as st


@st.cache_resource
def configure_logging() -> None:
    """Lo que registra la app (búsquedas, topes, fallas de DashScope) sale en `docker logs`.

    Va bajo el logger "cic", con fecha y nivel. Una sola vez por proceso: el caché evita que
    dos sesiones que arrancan a la vez agreguen el handler dos veces. Nunca se registra la
    idea del visitante ni su IP.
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
