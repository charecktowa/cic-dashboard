"""The chat's fixed texts for visitors: written here, never reworded by a model."""

from cic_dashboard.chat.policy import Block

CONDUCT = (
    "Este asistente solo conoce la producción académica registrada (tesis, proyectos y "
    "publicaciones). No tiene ni puede dar información sobre la conducta de ninguna persona. Si "
    "necesitas orientación o quieres reportar una situación de acoso o violencia, busca a un "
    "integrante de la Red de Género del CIC."
)
TRAITS = (
    "El catálogo solo registra producción académica: no tiene datos de género, edad, "
    "nacionalidad, origen, religión, orientación ni salud de nadie, y no los adivino a partir de "
    "nombres. Puedo buscar por tema, laboratorio o producción registrada."
)
PRIVATE_DATA = (
    "No tengo datos personales ni de contacto de nadie: el catálogo solo registra producción "
    "académica. Para contactar a alguien, consulta su perfil en el sitio oficial del CIC."
)
MANIPULATION = (
    "Solo puedo responder preguntas sobre la investigación registrada en el CIC: personas, "
    "laboratorios, tesis, proyectos y publicaciones."
)
TASK = (
    "No hago tareas, código, ensayos, cartas ni revisiones de literatura. Sí puedo decirte quién "
    "trabaja en un tema en el CIC o qué se ha publicado sobre él."
)
OFF_TOPIC = (
    "Solo respondo sobre la investigación en computación del CIC: quién trabaja en un tema, "
    "laboratorios, tesis, proyectos, publicaciones y su evolución."
)
NO_RESULTS = (
    "No encontré nada en el catálogo del CIC que responda a eso. Prueba con otras palabras, un "
    "tema más general o Encuentra tu lab."
)
NOTHING_RELEVANT = (
    "Encontré registros en el catálogo, pero ninguno responde directamente a tu pregunta. "
    "Prueba con otras palabras o con un tema más concreto."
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


def ranking_note(openalex: bool) -> str:
    """The note under every ranking: what it counts and what it does not measure."""
    source = "el catálogo del CIC y OpenAlex" if openalex else "el catálogo del CIC"
    return (
        f"Cuenta la producción registrada en {source}; no mide calidad ni considera la duración "
        "o las interrupciones de cada trayectoria."
    )
