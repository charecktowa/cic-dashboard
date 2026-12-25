"""El CIC en datos: a public dashboard for CIC students.

It reads data/*.parquet, written by cic-export, and every chart is built from aggregated
counts. The only thing it writes is the chat's SQLite file (var/chat.sqlite, CIC_CHAT_DB):
usage metrics without text, the monthly spend, and the answers visitors report.

    uv run streamlit run src/cic_dashboard/app.py
"""

import logging

import streamlit as st

from cic_dashboard.ui.styles import apply as apply_styles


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
apply_styles()

# Menu section -> (file in ui/pages/, title, Material icon, public URL path, shown in the menu).
# Files are named in English; the URL paths keep the Spanish addresses, and every shared
# ?persona= link, as they were. The pages under "" sit on the bar itself; the other sections
# are dropdowns, which keeps the bar short.
PAGES: dict[str, list[tuple[str, str, str, str | None, bool]]] = {
    "": [
        ("home", "Inicio", "home", None, True),
        ("finder", "Encuentra tu lab", "explore", "encuentra", True),
        ("chat", "Pregúntale al CIC", "forum", "pregunta", True),
    ],
    "Explorar": [
        ("labs", "Laboratorios", "science", "laboratorios", True),
        ("advisors", "Asesores", "school", "asesores", True),
        ("profile", "Perfiles", "person_search", "perfil", True),
    ],
    "Análisis": [
        ("topics", "Temas", "trending_up", "temas", True),
        ("collaboration", "Colaboración", "hub", "colaboracion", True),
        ("production", "Producción", "article", "produccion", True),
        ("about", "Acerca de", "info", "acerca", True),
    ],
}
sections = {
    section: [
        # The page without a URL path is the default one, served at "/".
        st.Page(
            f"ui/pages/{file}.py",
            title=title,
            icon=f":material/{icon}:",
            url_path=url_path,
            default=url_path is None,
            visibility="visible" if listed else "hidden",
        )
        for file, title, icon, url_path, listed in pages
    ]
    for section, pages in PAGES.items()
}
st.navigation(sections, position="top").run()
