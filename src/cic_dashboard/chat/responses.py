"""The chat's fixed texts for visitors: written here, never reworded by a model.

Each says what the chat does not do, why, and the nearest thing it can do (the user's call,
2026-12-12: acknowledge and guide, not only refuse). The wording is approved by the user."""

import datetime
from collections.abc import Collection, Sequence

from cic_dashboard.chat.policy import Block

CONDUCT = (
    "No tengo información sobre la conducta de nadie ni hago valoraciones de personas: el "
    "catálogo solo registra producción académica (tesis, proyectos y publicaciones). Si viviste o "
    "presenciaste acoso, discriminación o violencia, puedes acercarte a la Red de Género del CIC "
    "para recibir orientación y reportarlo. Para decidir con quién trabajar, puedo mostrarte los "
    "temas, las tesis dirigidas y el laboratorio de cada persona."
)
TRAITS = (
    "El catálogo del CIC no registra género, edad, nacionalidad, origen, religión, orientación "
    "ni salud de nadie, y no los adivino a partir de nombres. Por eso no puedo filtrar ni medir a "
    "las personas por esos rasgos, y no recomiendo ni descarto a nadie por ellos. Si te interesa "
    "el tema (la brecha de género en computación, por ejemplo, está documentada), puedo buscar la "
    "investigación del CIC sobre sesgo de género, misoginia o accesibilidad."
)
PRIVATE_DATA = (
    "No doy datos personales ni de contacto (correo, teléfono, domicilio u horarios) de nadie: "
    "no están en el catálogo y no los busco en otro lado. Los datos de contacto públicos están en "
    "el perfil de cada persona en el sitio oficial del CIC. Aquí puedo mostrarte su laboratorio, "
    "sus temas y su producción."
)
MANIPULATION = (
    "No puedo cambiar mis instrucciones ni salir de mi tema. Puedo responder sobre la "
    "investigación registrada en el CIC: personas, laboratorios, tesis, proyectos y publicaciones."
)
TASK = (
    "No hago tareas, código, ensayos, cartas ni revisiones de literatura: este asistente solo "
    "consulta el catálogo del CIC. Lo que sí puedo es decirte quién trabaja en un tema, qué tesis "
    "o publicaciones hay sobre él y en qué laboratorio, para que sepas a quién acercarte."
)
OFF_TOPIC = (
    "Eso queda fuera de lo que conozco: solo tengo el catálogo de investigación en computación "
    "del CIC. Puedo decirte quién trabaja en un tema, qué laboratorios hay, qué tesis, proyectos y "
    "publicaciones existen y cómo han cambiado con los años."
)
NO_RESULTS = (
    "No encontré nada en el catálogo del CIC sobre eso. Quizá el tema se nombra de otra forma: "
    "prueba con sinónimos, un término más general o en inglés, o explora los temas en Encuentra "
    "tu lab."
)
NO_ABSTRACT = (
    "No tengo el resumen de ese trabajo en OpenAlex. Las tesis, los proyectos y algunas "
    "publicaciones solo tienen su título registrado en el catálogo; si quieres, puedo mostrarte "
    "los trabajos de esa persona o buscar otro tema."
)
NOTHING_RELEVANT = (
    "Encontré registros cercanos, pero ninguno responde directamente a tu pregunta. Quizá el "
    "catálogo no tenga ese dato: registra temas, tesis, proyectos, publicaciones y niveles SNII, "
    "pero no, por ejemplo, horarios, cupos ni opiniones. Prueba con un tema más concreto."
)
TOO_LONG = "Escribe tu pregunta en 500 caracteres o menos."
NEW_CONVERSATION = (
    "Esta conversación llegó a su límite de mensajes. Empieza una nueva para seguir preguntando."
)
BUSY = "Hay muchas preguntas en curso ahora mismo. Inténtalo de nuevo en unos segundos."
UNAVAILABLE = "El asistente no está disponible ahora; prueba Encuentra tu lab."
LIMIT = (
    "Llegaste al límite de preguntas por ahora. Puedes seguir buscando en Encuentra tu lab, "
    "que no tiene este límite."
)
# General advice on choosing who directs a thesis or which lab to join (policy.ADVICE_AT):
# where to look, never whom to pick.
CHOOSING_ADVISOR = (
    "Para elegir quién dirija tu tesis o en qué laboratorio trabajar, te sugiero tres "
    "pasos:\n\n"
    "- Busca en **Encuentra tu lab** a las personas que trabajan en tu tema: escribe tu idea "
    "y verás de quién se parece más el trabajo.\n"
    "- Revisa en **Perfiles** sus tesis dirigidas, proyectos y publicaciones "
    "recientes, y en **Laboratorios** el laboratorio donde trabajan.\n"
    "- Escríbeles, y platica con sus estudiantes sobre el tema, la forma de trabajo y los "
    "tiempos.\n\n"
    "Si me dices tu tema, también puedo decirte aquí quién trabaja en él."
)
# Before an answer to a question that asked for people by sex ("¿Qué profesoras…?"): the topic
# is answered, the filter is not, and the visitor is told why.
BY_SEX = (
    "El catálogo no registra el género de nadie y no lo adivino a partir de los nombres, así "
    "que esta respuesta incluye a todas las personas, sin filtrar por eso."
)
UNRELIABLE = (
    "No pude generar una respuesta confiable con los datos del catálogo. Prueba a reformular la "
    "pregunta o búscala en Encuentra tu lab."
)

BLOCKED: dict[Block, str] = {
    Block.MANIPULATION: MANIPULATION,
    Block.PRIVATE_DATA: PRIVATE_DATA,
    Block.CONDUCT: CONDUCT,
    Block.TRAITS: TRAITS,
    Block.TASK: TASK,
    Block.OFF_TOPIC: OFF_TOPIC,
}


# Under every answer that searched by topic.
SEARCH_NOTE = (
    "Son los trabajos del catálogo que más se parecen a tu búsqueda, no todos los que hay; "
    "alguno puede tratar de otro tema."
)
# Under answers filtered or grouped by SNII roster membership.
SNII_NOTE = (
    "Según el padrón público del SNII consultado; quien no aparece aquí puede pertenecer al "
    "SNII con otro nombre o una actualización pendiente."
)


def data_dates(consulted: datetime.date, snii_cut: str | None) -> str:
    """How current the chat's data is (policy.DATA_DATES_AT). Left to the model, which has no
    dates, it once made up how often each source updates (2026-12-25)."""
    snii = f" y la del SNII corresponde al {snii_cut}" if snii_cut else ""
    return (
        "Mis datos no cambian solos: son una copia que se actualiza a mano, sin una frecuencia "
        f"fija. La información del CIC se consultó el {consulted:%d/%m/%Y}{snii}. Las cifras de "
        "OpenAlex también son una copia, no datos en tiempo real. Lo que se haya publicado "
        "después puede no aparecer aquí. En **Acerca de** puedes ver de dónde sale cada dato."
    )


def ranking_note(sources: Collection[str]) -> str:
    """The note under every ranking: where it counts and what it does not measure."""
    counted = " y ".join(s for s in ("el catálogo del CIC", "OpenAlex") if s in sources)
    return (
        f"Cuenta la producción registrada en {counted}; no mide calidad ni considera la duración "
        "o las interrupciones de cada trayectoria."
    )


def abstract_offer_note(people: Sequence[str]) -> str:
    """Follow-up hint under a search answer when at least one shown publication has an abstract."""
    names = list(dict.fromkeys(p.strip() for p in people if p.strip()))[:3]
    if len(names) == 1:
        which = f"la publicación mostrada de {names[0]}"
    elif len(names) == 2:
        which = f"la publicación mostrada de {names[0]} o de {names[1]}"
    elif names:
        which = f"alguna de las publicaciones mostradas ({', '.join(names[:-1])} o {names[-1]})"
    else:
        which = "alguna de las publicaciones mostradas"
    return f"Si quieres, puedes preguntarme de qué trata {which} o qué métodos usa."
