import streamlit as st

from cic_dashboard.snapshot.store import load
from cic_dashboard.ui.advisor_profile import render_profile
from cic_dashboard.ui.markdown import md_escape
from cic_dashboard.ui.widgets import footer

st.title("Perfil de asesor")
st.markdown(
    "Busca a una persona investigadora o asesora del CIC para ver las tesis en que participa, "
    "dónde y cuánto publica, sus temas, con quién colabora y su perfil de OpenAlex."
)

# Ligado a la URL (?persona=...): un perfil se puede compartir o abrir desde otra página.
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
        "¿No sabes a quién buscar? La página **Asesores** compara a todas las personas del CIC, "
        "y **Encuentra tu lab** sugiere nombres a partir de tu idea de tesis.",
        icon=":material/person_search:",
    )
    with st.container(horizontal=True, gap="small"):
        st.page_link("ui/pages/advisors.py", label="Ir a Asesores", icon=":material/school:")
        st.page_link("ui/pages/finder.py", label="Ir a Encuentra tu lab", icon=":material/explore:")
else:
    st.markdown(f"### {md_escape(person)}")
    render_profile(person)
footer()
