import streamlit as st

from cic_dashboard.snapshot.store import load
from cic_dashboard.ui.markdown import md_escape
from cic_dashboard.ui.profile import render_profile
from cic_dashboard.ui.widgets import footer

st.title("Perfil de una persona")
st.markdown(
    "Busca a una persona investigadora del CIC o a alguien que haya participado en sus tesis. "
    "Consulta sus tesis, temas, proyectos, publicaciones y colaboraciones."
)

# Bound to the URL (?persona=...): a profile can be shared or opened from another page.
person = st.selectbox(
    "Nombre",
    load("people").sort("person")["person"].to_list(),
    index=None,
    placeholder="Escribe un nombre o apellido",
    key="persona",
    bind="query-params",
)
if person is None:
    st.info(
        "¿No sabes a quién buscar? **Asesores** compara quién participa en más tesis; "
        "**Encuentra tu lab** busca personas a partir de tu idea.",
        icon=":material/person_search:",
    )
    with st.container(horizontal=True, gap="small"):
        st.page_link(
            "ui/pages/advisors.py",
            label="Comparar participación en tesis",
            icon=":material/school:",
        )
        st.page_link("ui/pages/finder.py", label="Buscar por tema", icon=":material/explore:")
else:
    st.markdown(f"### {md_escape(person)}")
    st.caption("Este perfil queda en el enlace, para que puedas compartirlo.")
    render_profile(person)
footer()
