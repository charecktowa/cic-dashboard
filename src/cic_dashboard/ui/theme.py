"""Colors, labels and chart settings shared by every page."""

from cic_dashboard.snapshot.store import load

# Shared chart colors echo the CIC's red, yellow, charcoal and white visual palette.
RED, GOLD, INK, CORAL = "#C54B53", "#B08C1E", "#6A625F", "#D56A70"
PURPLE = "#A06E82"
# Beside the red, ink is the same shade for a reader with protanopia; this blue-gray is not.
SLATE = "#6E8CA8"
# Unnamed series, like the terms compared in Temas. The brand reds are too close to tell two
# lines apart, so after red and gold come cool tones. Neither neutral is here: a color-blind
# reader confuses INK with the red, and SLATE with the teal.
CHART_COLORS = [RED, GOLD, "#4A90D9", "#2A9D8F", "#6159A6"]
ROLE_COLORS = {"Director 1": RED, "Director 2": SLATE, "Comité tutorial": GOLD}
KIND_COLORS = {"Artículo": RED, "Congreso": GOLD}
LANGUAGE_COLORS = {"Español": RED, "Inglés": SLATE}
# Warm ramps stay visible against both the light and dark Streamlit themes.
RED_SCALE = ["#F0BFC1", "#C54B53"]
GOLD_SCALE = ["#E8D889", "#B08C1E"]
# "Times the average" runs from ×2 to ×30 and beyond, with half the terms under ×10: the
# color follows its logarithm, from ×1 to ×LIFT_MAX, so ×2, ×5 and ×20 look different. The
# range is fixed so a given value has the same shade in every lab.
LIFT_SCALE = ["#F1CBCD", "#D46A71", "#7D1D27"]
LIFT_MAX = 30
# Eight shades to tell people apart, ordered so each neighboring pair stays distinct for
# color-blind readers too, on the light and dark background. A lab has up to 12 people:
# from the ninth on they repeat, eight rows further down and with the name beside them,
# so nobody depends on color alone.
PERSON_COLORS = [
    RED,
    GOLD,
    INK,
    CORAL,
    PURPLE,
    "#8F3038",
    "#806611",
    "#927D75",
]
# A fixed color per CIC lab. Mid tones, well apart from each other (ΔE ≥ 21), so they stay
# distinct on the light and dark background and across uncalibrated screens. They go by
# name, not position: if the catalog adds or renames a lab, the others keep theirs.
LAB_COLORS = {
    "Ciberseguridad": "#2a9d8f",
    "Ciencia de Datos y Tecnología de Software": "#4a90d9",
    "Ciencias Cognitivas Computacionales": "#e76f51",
    "Ciencias Matemáticas y Computacionales": "#9b7fd9",
    "Ciencias de la Información Cuántica": "#f4a261",
    "Cómputo Inteligente": "#e15f99",
    "Inteligencia Artificial": "#8cd17d",
    "Microtecnología y Sistemas Embebidos": "#9c755f",
    "Procesamiento Digital de Señales": "#edc948",
    "Procesamiento Inteligente de Información Geoespacial": "#6e899c",
    "Procesamiento de Lenguaje Natural": "#ff9da7",
    "Redes y Ciencia de Datos": "#b07aa1",
    "Robótica y Mecatrónica": "#b68100",
    "Simulación y Modelado": "#c77dff",
    "Sistemas Inteligentes para la Automatización": "#c46a1b",
}
# The PNG button is harmless; box or lasso selection adds nothing here.
# The charts keep dragmode off so a swipe scrolls the page, which leaves the box zoom and
# pan tools doing nothing. Only +, −, the reset "home" (the ones the home page explains)
# and the camera to save a picture stay; the toolbar appears on hover or tap.
PLOT_CONFIG = {
    "displaylogo": False,
    "displayModeBar": "hover",
    "modeBarButtonsToRemove": ["select2d", "lasso2d", "zoom2d", "pan2d", "autoScale2d"],
    "toImageButtonOptions": {"filename": "cic-en-datos", "scale": 2},
}

LABELS = {
    "lab": "Laboratorio",
    "year": "Año",
    "outputs": "Productos",
    "kind": "Tipo",
    "theses": "Tesis",
    "researchers": "Personas investigadoras",
    "doctorate": "Tesis de doctorado",
    "doctorate_share": "Proporción de doctorado",
    "recent_outputs": "Productos, últimos 5 años",
    "projects": "Proyectos",
    "projects_led": "Proyectos que lidera",
    "outputs_per_researcher": "Productos por persona investigadora",
    "term": "Término",
    "titles": "Títulos",
    "person": "Persona",
    "other": "Colega",
    "role": "Rol",
    "level": "Nivel",
    "venue": "Revista o congreso",
    "source": "Fuente",
    "scope": "Alcance",
    "members": "Personas en el proyecto",
    "here": "Títulos en este laboratorio",
    "everywhere": "Títulos en todo el catálogo",
    "lift": "Veces más que el promedio",
    "first": "Primer año",
    "last": "Último año",
    "total": "Total de tesis",
    "items": "Elementos compartidos",
    "affinity": "Afinidad (%)",
    "matched": "Términos en común",
    "director_1": "Tesis como Director 1",
    "score": "Puntaje",
}
# Category axes explain themselves; their label is only used in tooltips.
UNTITLED_AXES = {"Laboratorio", "Término", "Persona", "Colega", "Revista o congreso", "Año"}
# Acronyms for narrow axes, such as the heatmap on a phone.
LAB_CODE_OVERRIDES = {"Ciberseguridad": "Ciber", "Ciencias de la Información Cuántica": "CIQ"}
LAB_CODE_SKIP = {"de", "del", "la", "las", "el", "los", "en", "para", "a"}


def assign_lab_colors(labs: list[str]) -> dict[str, str]:
    """The LAB_COLORS color for each known lab.

    A new lab takes, in alphabetical order, a color no other present lab uses; colors
    only repeat when there are more labs than colors.
    """
    colors = {lab: LAB_COLORS[lab] for lab in labs if lab in LAB_COLORS}
    palette = list(LAB_COLORS.values())
    free = [c for c in palette if c not in colors.values()] or palette
    for i, lab in enumerate(sorted(set(labs) - set(colors))):
        colors[lab] = free[i % len(free)]
    return colors


def lab_colors() -> dict[str, str]:
    """A stable color per lab: the same in every chart of the app."""
    return assign_lab_colors(load("lab_stats")["lab"].to_list())


def person_colors(people: list[str]) -> dict[str, str]:
    """One color per person, in the given order: neighbors on the list get distinct colors."""
    return {person: PERSON_COLORS[i % len(PERSON_COLORS)] for i, person in enumerate(people)}


def translucent(color: str, alpha: float) -> str:
    """A "#rrggbb" color as rgba, for example for a Sankey's bands."""
    red, green, blue = (int(color[i : i + 2], 16) for i in (1, 3, 5))
    return f"rgba({red}, {green}, {blue}, {alpha})"


def lab_code(lab: str) -> str:
    """A lab's acronym: "Robótica y Mecatrónica" → "RyM"."""
    if lab in LAB_CODE_OVERRIDES:
        return LAB_CODE_OVERRIDES[lab]
    words = [w for w in lab.split() if w.lower() not in LAB_CODE_SKIP]
    return "".join(w if w.lower() in {"y", "e"} else w[0].upper() for w in words)
