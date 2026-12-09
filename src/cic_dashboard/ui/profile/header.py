"""The top of a profile: the SNII badge and the cards with the totals."""

import polars as pl
import streamlit as st

from cic_dashboard.config import current_year
from cic_dashboard.snapshot.store import load_optional
from cic_dashboard.ui.charts import every_year, sparkline_help


def render_snii(person: str) -> None:
    """Su nivel en el SNII y su vigencia, con el corte del padrón. Nada si no aparece.

    Que alguien no esté en la tabla no quiere decir que no esté en el SNII (su nombre pudo no
    coincidir), así que la ausencia nunca se muestra.
    """
    snii = load_optional("snii")
    found = snii.filter(pl.col("person") == person) if snii is not None else None
    if found is None or found.is_empty():
        return
    row = found.row(0, named=True)
    with st.container(horizontal=True, gap="small", vertical_alignment="center"):
        st.badge(f"SNII · {row['level']}", icon=":material/workspace_premium:", color="primary")
        st.caption(f"{snii_term(row)} · según el padrón del SNII del {row['cut']} (SECIHTI)")


def snii_term(row: dict) -> str:
    """La vigencia, sin dar por vencido a nadie: el padrón puede ser de hace meses.

    Si ya pasó el año en que vencía, lo más probable es que haya renovado y el padrón no lo
    diga todavía; por eso "por actualizar" y no la fecha.
    """
    if row["end"] is None:
        return f"Desde {row['start']}"
    if row["end"] < current_year():
        return "Vigencia por actualizar"
    return f"Vigente {row['start']}–{row['end']}"


def render_cards(profile: dict, per_year: pl.DataFrame) -> None:
    """Las tarjetas con los totales de tesis, productos y proyectos."""
    sparkline = every_year(per_year.group_by("year").agg(pl.sum("outputs")), "outputs")
    with st.container(horizontal=True, gap="small"):
        st.metric("Tesis como Director 1", profile["director_1"], border=True)
        st.metric("Tesis como Director 2", profile["director_2"], border=True)
        st.metric("Comités tutoriales", profile["committee"], border=True)
        st.metric(
            "Productos",
            profile["outputs"],
            f"{profile['first_year']}–{profile['last_year']}" if profile["first_year"] else None,
            delta_color="off",
            delta_arrow="off",
            border=True,
            chart_data=sparkline["outputs"].to_list() or None,
            chart_type="bar",
            help=sparkline_help(sparkline),
        )
        st.metric(
            "Proyectos",
            profile["projects"],
            f"{profile['projects_led']} como responsable",
            delta_color="off",
            delta_arrow="off",
            border=True,
        )
