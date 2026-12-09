"""Small Streamlit pieces shared by the pages: explanations, footer, year slider."""

import polars as pl
import streamlit as st

from cic_dashboard.snapshot.store import snapshot_date
from cic_dashboard.ui.charts import YEAR_TICKS
from cic_dashboard.ui.format import number
from cic_dashboard.ui.theme import lab_code

ALL_LABS = "Todos los laboratorios"
AUTHOR = "Andrea Gutiérrez"
AUTHOR_URL = "https://github.com/charecktowa"
REPO_URL = "https://github.com/charecktowa/cic-dashboard"
# El aviso del sitio del CIC pide citar la fuente completa y su dirección electrónica.
SOURCE = "Centro de Investigación en Computación (CIC) del Instituto Politécnico Nacional"
SOURCE_URL = "https://www.cic.ipn.mx"
OPENALEX_URL = "https://openalex.org"


def lab_codes(labs: list[str]) -> None:
    """Desplegable con las siglas de estos laboratorios, para las gráficas que las usan."""
    with st.expander("Siglas de los laboratorios", icon=":material/abc:"):
        st.markdown("\n".join(f"- **{lab_code(lab)}**: {lab}" for lab in sorted(labs)))


def year_range(years: pl.Series, key: str) -> tuple[int, int]:
    """Deslizador de años sobre `years`, de inicio en los últimos YEAR_TICKS años.

    Con un solo año no hay nada que elegir y no se dibuja.
    """
    first, last = int(number(years.min())), int(number(years.max()))
    if first < last:
        control, _ = st.columns([3, 2])
        first, last = control.slider(
            "Años", first, last, (max(first, last - YEAR_TICKS + 1), last), key=key
        )
    return first, last


def explain(markdown: str, label: str = "¿Cómo se calcula?") -> None:
    with st.expander(label, icon=":material/help:"):
        st.markdown(markdown)


def footer() -> None:
    st.divider()
    st.markdown(f"Hecho con ❤️ por **{AUTHOR}** · [@charecktowa]({AUTHOR_URL})")
    st.caption(
        f"Fuente: {SOURCE}, [{SOURCE_URL.removeprefix('https://')}]({SOURCE_URL}), "
        f"consultado el {snapshot_date():%d/%m/%Y}. Proyecto independiente y sin fines de lucro, "
        "sin relación oficial con el IPN ni el CIC."
    )
