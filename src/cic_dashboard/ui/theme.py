"""Colors, labels and chart settings shared by every page."""

from cic_dashboard.snapshot.store import load

# Tonos intermedios: se leen igual sobre el fondo claro y sobre el oscuro.
TEAL, BLUE, ORANGE, CORAL = "#2a9d8f", "#4a90d9", "#f4a261", "#e76f51"
PURPLE = "#9b7fd9"
ROLE_COLORS = {"Director 1": TEAL, "Director 2": BLUE, "Comité tutorial": ORANGE}
KIND_COLORS = {"Artículo": BLUE, "Congreso": CORAL}
# El naranja es más oscuro que ORANGE: junto al verde azulado se distinguen también con
# daltonismo, en el modo claro y en el oscuro.
LANGUAGE_COLORS = {"Español": TEAL, "Inglés": "#d95926"}
# Escalas sin extremos casi blancos ni casi negros, que desaparecerían en un modo u otro.
TEAL_SCALE = ["#7ccfc0", "#1f8a7e"]
ORANGE_SCALE = ["#f6b17a", "#c2410c"]
# "Veces más que el promedio" va de ×2 a ×30 y más, con la mitad de los términos bajo ×10:
# el color sigue su logaritmo, de ×1 a ×LIFT_MAX, para que ×2, ×5 y ×20 se distingan. El
# rango es fijo para que un mismo valor tenga el mismo tono en cualquier laboratorio.
LIFT_SCALE = ["#9fd8cd", "#2a9d8f", "#17675e"]
LIFT_MAX = 30
# Ocho tonos para distinguir personas, en un orden donde cada par vecino se distingue
# también con daltonismo, sobre el fondo claro y el oscuro. Un laboratorio tiene hasta 12
# personas: de la novena en adelante se repiten, ocho filas más abajo y con su nombre al
# lado, así que nadie depende solo del color.
PERSON_COLORS = [
    "#3987e5",
    "#d95926",
    "#199e70",
    "#c98500",
    "#d55181",
    "#008300",
    "#9085e9",
    "#e66767",
]
# Un color fijo por laboratorio del CIC. Tonos intermedios y separados entre sí (ΔE ≥ 21)
# para que se distingan sobre el fondo claro y el oscuro y entre pantallas sin calibración.
# Van por nombre y no por posición: si el catálogo agrega o renombra un laboratorio, los
# demás conservan el suyo.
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
# El botón de PNG es inofensivo; la selección por caja o lazo no aporta aquí.
PLOT_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["select2d", "lasso2d"]}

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
# Los ejes de categorías se explican solos; su etiqueta solo se usa en los tooltips.
UNTITLED_AXES = {"Laboratorio", "Término", "Persona", "Colega", "Revista o congreso", "Año"}
# Siglas para ejes estrechos, como el mapa de calor en un celular.
LAB_CODE_OVERRIDES = {"Ciberseguridad": "Ciber", "Ciencias de la Información Cuántica": "CIQ"}
LAB_CODE_SKIP = {"de", "del", "la", "las", "el", "los", "en", "para", "a"}


def assign_lab_colors(labs: list[str]) -> dict[str, str]:
    """El color de LAB_COLORS para cada laboratorio conocido.

    Uno nuevo toma, en orden alfabético, un color que no use ningún otro laboratorio
    presente; los colores solo se repiten si hay más laboratorios que colores.
    """
    colors = {lab: LAB_COLORS[lab] for lab in labs if lab in LAB_COLORS}
    palette = list(LAB_COLORS.values())
    free = [c for c in palette if c not in colors.values()] or palette
    for i, lab in enumerate(sorted(set(labs) - set(colors))):
        colors[lab] = free[i % len(free)]
    return colors


def lab_colors() -> dict[str, str]:
    """Un color estable por laboratorio: el mismo en todas las gráficas de la app."""
    return assign_lab_colors(load("lab_stats")["lab"].to_list())


def person_colors(people: list[str]) -> dict[str, str]:
    """Un color por persona, en el orden dado: vecinas en la lista, colores distinguibles."""
    return {person: PERSON_COLORS[i % len(PERSON_COLORS)] for i, person in enumerate(people)}


def translucent(color: str, alpha: float) -> str:
    """Un color "#rrggbb" como rgba, por ejemplo para las bandas de un Sankey."""
    red, green, blue = (int(color[i : i + 2], 16) for i in (1, 3, 5))
    return f"rgba({red}, {green}, {blue}, {alpha})"


def lab_code(lab: str) -> str:
    """Siglas de un laboratorio: "Robótica y Mecatrónica" → "RyM"."""
    if lab in LAB_CODE_OVERRIDES:
        return LAB_CODE_OVERRIDES[lab]
    words = [w for w in lab.split() if w.lower() not in LAB_CODE_SKIP]
    return "".join(w if w.lower() in {"y", "e"} else w[0].upper() for w in words)
