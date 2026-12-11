"""The exact meaning of every field a chat tool returns, in Spanish.

The same text goes to the tool model and the answer model, so both read a number the same
way. It was found in testing: a column named "doctorate" counted 109 theses for one person,
40 as director and 69 on committees, and labeled as "tesis dirigidas" both models repeated
the wrong figure. Each field says what it counts and, where a model could misread it, what
it does not mean.

A tool may only return fields listed here: glossary() refuses unknown ones, so a new field
cannot reach a model without its meaning.
"""

from collections.abc import Iterable

FIELDS: dict[str, str] = {
    # Rows and works
    "n": "número de la fila; cítalo como [n] al usar ese dato",
    "nombre": "nombre de la persona como aparece en el catálogo del CIC",
    "laboratorio": "laboratorio del CIC al que está adscrita la persona o el trabajo",
    "titulo": "título del trabajo tal como fue registrado",
    "tipo": "tipo de trabajo: tesis de maestría, tesis de doctorado, artículo, congreso o proyecto",
    "anio": "año registrado del trabajo; en proyectos, el primer año de vigencia",
    "personas": "investigadores del CIC ligados al trabajo, con su papel en él",
    "rol": (
        "papel de la persona en el trabajo: Director 1, Director 2, Comité tutorial, autor, "
        "Responsable técnico o Colaborador"
    ),
    # Theses: directing and sitting on a committee are counted apart
    "tesis_dirigidas_maestria": "tesis de maestría en las que es Director 1 o Director 2",
    "tesis_dirigidas_doctorado": "tesis de doctorado en las que es Director 1 o Director 2",
    "comite_maestria": "tesis de maestría en las que solo forma parte del comité tutorial",
    "comite_doctorado": "tesis de doctorado en las que solo forma parte del comité tutorial",
    "participaciones_maestria": (
        "tesis de maestría en las que participa como Director 1, Director 2 o comité tutorial; "
        "es una suma de papeles, no el número de tesis dirigidas"
    ),
    "participaciones_doctorado": (
        "tesis de doctorado en las que participa como Director 1, Director 2 o comité tutorial; "
        "es una suma de papeles, no el número de tesis dirigidas"
    ),
    # Publications and projects in the CIC catalog
    "articulos": "artículos en revista registrados en el catálogo del CIC",
    "congresos": "trabajos en congreso registrados en el catálogo del CIC",
    "publicaciones": "artículos más trabajos en congreso registrados en el catálogo del CIC",
    "proyectos": "proyectos de investigación del CIC en los que participa, con cualquier papel",
    "proyectos_responsable": "proyectos de investigación del CIC de los que es responsable técnico",
    "primer_anio_publicacion": (
        "año de su primera publicación registrada en el catálogo del CIC; no es su edad ni el "
        "año en que llegó al CIC"
    ),
    "ultimo_anio_publicacion": (
        "año de su publicación más reciente registrada en el catálogo del CIC"
    ),
    # SNII (Sistema Nacional de Investigadoras e Investigadores)
    "snii_vinculado": (
        "true si la persona aparece en el padrón del SNII consultado; false si no se encontró, "
        "lo que no significa que no pertenezca al SNII"
    ),
    "snii_nivel": "nivel en el SNII: Candidato, Nivel I, Nivel II, Nivel III o Emérito",
    "snii_vigencia": "años de inicio y fin del nombramiento en el SNII",
    "snii_corte": "corte del padrón del SNII consultado, por ejemplo «1.º semestre de 2026»",
    # OpenAlex (public bibliographic index)
    "openalex_vinculado": (
        "true si la persona tiene un perfil de OpenAlex enlazado; false si no, lo que no "
        "significa que no publique"
    ),
    "openalex_trabajos": (
        "trabajos indexados en OpenAlex en toda su trayectoria, también los hechos fuera del CIC"
    ),
    "openalex_citas": "citas que esos trabajos reciben según OpenAlex",
    "openalex_h_index": ("índice h según OpenAlex: h trabajos con al menos h citas cada uno"),
    # Rankings
    "metrica": "lo que mide el ranking",
    "posicion": "lugar en el ranking; 1 es el valor más alto",
    "valor": "valor de la métrica para esa persona o laboratorio",
    "con_dato": "personas o laboratorios con dato para la métrica, los únicos que se ordenan",
    "sin_dato": (
        "personas sin perfil vinculado para la métrica, que quedan fuera del ranking; menciónalo "
        "al dar el ranking"
    ),
    # Labs
    "investigadores": "investigadores adscritos al laboratorio en el catálogo del CIC",
    "tesis": "tesis registradas en el laboratorio, de maestría y doctorado",
    "tesis_doctorado": "tesis de doctorado registradas en el laboratorio",
    "proporcion_doctorado": "tesis de doctorado entre el total de tesis del laboratorio, de 0 a 1",
    "publicaciones_recientes": "publicaciones del laboratorio en los últimos cinco años",
    "publicaciones_por_investigador": "publicaciones del laboratorio entre sus investigadores",
}


class UndocumentedFieldError(KeyError):
    """A tool returned a field the dictionary does not explain."""


def glossary(fields: Iterable[str]) -> str:
    """The meaning of `fields`, one per line, in the order given and without repeats."""
    unique = list(dict.fromkeys(fields))
    missing = [field for field in unique if field not in FIELDS]
    if missing:
        raise UndocumentedFieldError(f"Fields without a meaning: {', '.join(missing)}")
    return "\n".join(f"- {field}: {FIELDS[field]}" for field in unique)
