"""The chat's read-only tools over the snapshot: what the model sees and what runs.

Every tool reads the snapshot and nothing else (search_works goes through the finder's own
SearchService, with its limits and billing). None takes or returns a personal trait, and
private columns do not exist in the snapshot (tests/test_sensitive_data.py).

run() is the only way in. It checks the model's arguments against the tool's schema, turns
anything the tool cannot do into a plain answer for the model ({"error": ...},
{"encontrado": false}, {"candidatos": [...]}) instead of an exception, numbers every row as
[n] so the answer can cite it, and returns the meaning of every field it sends: a field the
dictionary does not explain raises instead of reaching a model.
"""

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

import polars as pl

from cic_dashboard import text
from cic_dashboard.chat import dictionary, names
from cic_dashboard.config import current_year
from cic_dashboard.domain import HIDDEN_WORK_TYPES, ROLES
from cic_dashboard.llm.dashscope import MAX_QUERY_CHARS
from cic_dashboard.search.service import Results
from cic_dashboard.snapshot import abstracts, views
from cic_dashboard.snapshot.analytics import distinctive, rising_terms, unique_duos
from cic_dashboard.snapshot.store import (
    last_complete_year,
    load,
    load_optional,
    snapshot_year,
)

log = logging.getLogger("cic.chat")

Payload = dict[str, Any]
Search = Callable[[str], Results]

DIRECTOR_ROLES = ROLES[:2]
COMMITTEE = ROLES[2]
LEVELS = {"maestria": "Maestría", "doctorado": "Doctorado"}
CO_DIRECTION = "Codirección de tesis"
SHARED_OUTPUTS = "Artículos y congresos"
SHARED_PROJECTS = "Proyectos"

# How much each tool shows: enough to answer, short enough to read.
SHOWN_PEOPLE = 5
SHOWN_LABS = 3
SHOWN_OTHER_WORKS = 3
SHOWN_TOPICS = 5
RECENT_WORKS = 5
SHOWN_TERMS = 5
SHOWN_PAIRS = 8
SHOWN_LAB_LINKS = 10
SHOWN_ABSTRACTS = 3
SHOWN_SIGNATURE_TERMS = 8
SHOWN_VENUES = 10
DEFAULT_SERIES_YEARS = 20
MAX_SERIES_YEARS = 35
MAX_SEARCH_SNIPPET_CHARS = 280
MAX_CHAT_ABSTRACT_CHARS = 1200
MAX_TITLE_QUERY_CHARS = 200
# compare_labs says which lab leads each of these, in the words an answer can use: left to
# read 15 labs, the model named one with 82 projects as first when another had 166 (2026-12-23).
LAB_MEASURES = {
    "investigadores": "personas adscritas",
    "tesis": "tesis registradas",
    "tesis_doctorado": "tesis de doctorado",
    "publicaciones": "publicaciones en el catálogo del CIC",
    "publicaciones_recientes": "publicaciones de los últimos cinco años",
    "publicaciones_por_persona": "publicaciones por persona",
    "proyectos": "proyectos",
    "snii_registrados": "personas con nivel registrado en el SNII",
    "openalex_citas_suma": "citas en OpenAlex",
}
DEFAULT_LIMIT = 5
MAX_LIMIT = 10
# A tie at the cut is shown whole, up to this many rows: who is left out must not depend on
# alphabetical order.
MAX_RANKED = 15
MAX_COMPARED_LABS = 4
DEFAULT_TREND_YEARS = 4
TREND_YEARS = (2, 8)
# Like the Temas page: a term needs this many titles in the two periods to count as a trend.
TREND_MIN_TITLES = 8
FIRST_YEAR = 1950

# rank_people's metrics, by where each one is counted.
THESIS_METRICS = {
    "tesis_dirigidas": None,
    "tesis_dirigidas_maestria": "Maestría",
    "tesis_dirigidas_doctorado": "Doctorado",
}
PUBLICATION_METRICS = {"publicaciones": None, "articulos": "Artículo", "congresos": "Congreso"}
PROJECT_METRICS = {"proyectos": "projects", "proyectos_responsable": "projects_led"}
OPENALEX_METRICS = {
    "openalex_trabajos": "works_count",
    "openalex_citas": "cited_by_count",
    "openalex_h_index": "h_index",
}
METRICS = [*THESIS_METRICS, *PUBLICATION_METRICS, *PROJECT_METRICS, *OPENALEX_METRICS]

# query_catalog: curated views, filterable metrics, SNII levels, sources, and grouping axes.
CATALOG_VIEWS = ("personas", "resumen_cic", "produccion_anual", "revistas")
CATALOG_SOURCES = ("catalogo", "openalex")
SNII_FILTER_LEVELS = ("cualquiera", *views.SNII_LEVEL_ORDER)
# Accent- and case-insensitive lookup so "Emerito" or "nivel iii" map cleanly to canonical values.
SNII_LEVEL_CANONICAL = {
    **{" ".join(text.words(level)): level for level in SNII_FILTER_LEVELS},
    "nivel 1": "Nivel I",
    "nivel 2": "Nivel II",
    "nivel 3": "Nivel III",
}
GROUP_BY_FIELDS = ("laboratorio", "snii_nivel")
VIEW_METRIC_COLUMNS = {
    "tesis_dirigidas": "theses_directed",
    "tesis_dirigidas_maestria": "theses_directed_masters",
    "tesis_dirigidas_doctorado": "theses_directed_doctorate",
    "publicaciones": "outputs",
    "articulos": "articles",
    "congresos": "conferences",
    "proyectos": "projects",
    "proyectos_responsable": "projects_led",
    "openalex_trabajos": "openalex_works",
    "openalex_citas": "openalex_citations",
    "openalex_h_index": "openalex_h_index",
}
METRIC_LABELS = {
    "tesis_dirigidas": "tesis dirigidas",
    "tesis_dirigidas_maestria": "tesis dirigidas de maestría",
    "tesis_dirigidas_doctorado": "tesis dirigidas de doctorado",
    "publicaciones": "publicaciones en el catálogo del CIC",
    "articulos": "artículos en el catálogo del CIC",
    "congresos": "trabajos de congreso en el catálogo del CIC",
    "proyectos": "proyectos registrados",
    "proyectos_responsable": "proyectos como responsable técnico",
    "openalex_trabajos": "trabajos en OpenAlex",
    "openalex_citas": "citas en OpenAlex",
    "openalex_h_index": "índice h en OpenAlex",
}
# Gender-neutral labels for totals.parquet ("Personas investigadoras" fails `genero`).
CIC_TOTAL_LABELS = {
    "Personas investigadoras": "personas adscritas al CIC",
    "Laboratorios": "laboratorios del CIC",
    "Tesis": "tesis registradas",
    "Proyectos": "proyectos de investigación",
    "Artículos y congresos": "artículos y trabajos en congreso",
}
CATALOG_SOURCE = "catálogo del CIC"
PERSON_OR_LAB_ERROR = "Usa person o lab, no los dos."
SCOPE_ALL_CIC = "todo el CIC"
SCOPE_THAT_LAB = "ese laboratorio"
SCOPE_THAT_PERSON = "esa persona"

# list_works: what it lists, and the order each kind allows.
WORK_KINDS = [
    "publicaciones",
    "articulos",
    "congresos",
    "proyectos",
    "tesis",
    "tesis_maestria",
    "tesis_doctorado",
    "openalex",
]
THESIS_KINDS = {"tesis": None, "tesis_maestria": "Maestría", "tesis_doctorado": "Doctorado"}
# Each role as what the person does, not as a gendered noun: given "Director 1", the answer
# wrote "aparece como Director 1" next to a woman's name and failed `genero`.
ROLE_LABELS = {
    "Director 1": "dirección",
    "Director 2": "codirección",
    "Comité tutorial": "comité tutorial",
    "Responsable técnico": "responsabilidad técnica",
    "Colaborador": "colaboración",
    "Indefinido": "papel no registrado",
}
DIRECTING = [ROLE_LABELS[role] for role in DIRECTOR_ROLES]
WORK_ORDERS = ["recientes", "citas"]
# list_works(role="dirige"): only the works the person leads, by kind.
LEADS = "dirige"
LEADING = {"proyectos": [ROLE_LABELS["Responsable técnico"]]} | dict.fromkeys(
    THESIS_KINDS, DIRECTING
)
BETWEEN = ["personas", "laboratorios"]
# OpenAlex types, as a visitor reads them; any other is shown as OpenAlex writes it.
CONFERENCE_WORK = "Trabajo de congreso"
OPENALEX_TYPES = {
    "article": "artículo",
    "book-chapter": "capítulo de libro",
    "book": "libro",
    "dataset": "conjunto de datos",
    "preprint": "preprint",
    "review": "revisión",
    "proceedings-article": "artículo en congreso",
    "conference-paper": "artículo en congreso",
}
THESIS_KIND = {"Maestría": "Tesis de maestría", "Doctorado": "Tesis de doctorado"}


class ToolInputError(ValueError):
    """Arguments the tool cannot use; the message (Spanish) goes back to the model."""


class Reply(Exception):  # noqa: N818 (not an error: an early answer)
    """An answer before the tool's work: no such person or lab, or several candidates."""

    def __init__(self, payload: Payload) -> None:
        super().__init__("early reply")
        self.payload = payload


@dataclass(frozen=True)
class ToolOutput:
    """A tool's answer, the meaning of each field in it, and the next free row number."""

    payload: Payload
    glossary: str
    next_row: int


def function(name: str, description: str, properties: Payload, required: list[str]) -> Payload:
    """An OpenAI-style function definition."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


# What the model may call; the checks refuse these names in any text a visitor reads.
TOOL_NAMES = frozenset(
    [
        "search_works",
        "person_profile",
        "rank_people",
        "compare_labs",
        "topic_trends",
        "collaborations",
        "list_works",
        "work_abstract",
        "query_catalog",
    ]
)


def telemetry_catalog_values() -> frozenset[str]:
    """Closed enum values safe to record verbatim in telemetry argument logs."""
    return frozenset(
        [
            *METRICS,
            *CATALOG_VIEWS,
            *CATALOG_SOURCES,
            *SNII_FILTER_LEVELS,
            *GROUP_BY_FIELDS,
            *WORK_KINDS,
            *BETWEEN,
        ]
    )


def definitions() -> list[Payload]:
    """The tools as the model sees them (a function: the latest year changes)."""
    text = {"type": "string", "minLength": 1, "maxLength": 120}
    # Named, or «el h-index más alto en Ciberseguridad» reads as a topic to search.
    a_lab = text | {"description": f"Un laboratorio del CIC: {'; '.join(lab_names())}."}
    data_year = last_data_year()
    return [
        function(
            "search_works",
            "Busca tesis, artículos, congresos y proyectos del CIC por tema y devuelve los "
            "asesores y laboratorios con trabajos más parecidos, con esos trabajos como "
            "evidencia. Es la única que busca por tema: úsala para «quién trabaja en…», «a quién "
            "le escribo para…», «qué tesis (o publicaciones, o proyectos) hay sobre…» y «¿se ha "
            "investigado…?».",
            {
                "query": {"type": "string", "minLength": 1, "maxLength": MAX_QUERY_CHARS},
                # A title, not a list of related terms: asked for those, the model added methods
                # («visión por computadora» for weapons) and the search drifted to them. With
                # this and SHARPNESS, on 45 topics (2026-12-24), the people shown who do work on
                # the topic went from 77% to 87% of those who could be.
                "english": text
                | {
                    "description": "Una frase o título breve en inglés sobre el tema exacto, "
                    "porque la mitad de los títulos está en inglés. No agregues métodos ni "
                    "palabras genéricas que la pregunta no mencione (como analytics, science o "
                    "deep learning). Por ejemplo, para «adultos mayores»: "
                    "«Assistive technology for older adults». Escríbelo siempre."
                },
            },
            ["query"],
        ),
        function(
            "person_profile",
            "Perfil de una persona del CIC: laboratorio, tesis dirigidas y de comité por "
            "nivel, publicaciones, proyectos, SNII, OpenAlex, temas y trabajos recientes. Si "
            "el nombre coincide con varias personas devuelve candidatos. Para comparar a dos "
            "personas, llámala una vez por cada una, con el nombre más completo que tengas.",
            {"name": text},
            ["name"],
        ),
        function(
            "rank_people",
            "Ordena a las personas del CIC, o de un laboratorio, de mayor a menor según una "
            "métrica: tesis dirigidas, publicaciones, proyectos o, en OpenAlex, trabajos, citas "
            "e índice h. "
            "since_year solo aplica a publicaciones, artículos y congresos. No filtra por tema: "
            "para «quién publica más sobre…» usa search_works. Si la pregunta nombra un "
            "laboratorio, pásalo en lab.",
            {
                "metric": {"type": "string", "enum": METRICS},
                "since_year": {"type": "integer", "minimum": FIRST_YEAR, "maximum": data_year},
                "lab": a_lab,
                "limit": {"type": "integer", "minimum": 1, "maximum": MAX_LIMIT},
            },
            ["metric"],
        ),
        function(
            "compare_labs",
            "Compara laboratorios del CIC: investigadores, tesis, publicaciones, proyectos, "
            "SNII y OpenAlex, y dice cuál tiene el valor más alto de cada medida (incluido cuál "
            "es el laboratorio más grande). Sin labs, compara todos.",
            {
                "labs": {
                    "type": "array",
                    "items": a_lab,
                    "minItems": 1,
                    "maxItems": MAX_COMPARED_LABS,
                }
            },
            [],
        ),
        function(
            "topic_trends",
            "Términos de los títulos del CIC: los más frecuentes, los que más crecen y los que "
            "más bajan, en los últimos años completos y en el periodo anterior de la misma "
            "duración.",
            {"years": {"type": "integer", "minimum": TREND_YEARS[0], "maximum": TREND_YEARS[1]}},
            [],
        ),
        function(
            "list_works",
            "Lista trabajos concretos del CIC (títulos) de una persona, de un laboratorio o de "
            "todo el CIC: publicaciones, artículos o congresos del catálogo, proyectos con el "
            "papel de cada persona, tesis con quién las dirige o está en el comité, o los "
            "trabajos más citados en OpenAlex con su revista y DOI. Úsala para «muéstrame los "
            "artículos de…», «qué proyectos dirige…», «qué tesis ha dirigido…»; para los que "
            "encabeza, con role=dirige. No busca por tema: para eso está search_works.",
            {
                "kind": {"type": "string", "enum": WORK_KINDS},
                "person": text,
                "lab": a_lab,
                "since_year": {"type": "integer", "minimum": FIRST_YEAR, "maximum": data_year},
                "order": {"type": "string", "enum": WORK_ORDERS},
                "role": {"type": "string", "enum": [LEADS]},
                "limit": {"type": "integer", "minimum": 1, "maximum": MAX_LIMIT},
            },
            ["kind"],
        ),
        function(
            "collaborations",
            "Con quién comparte más tesis una persona, o con qué laboratorios comparte "
            "trabajo un laboratorio. Sin person ni lab, las parejas de personas que más tesis "
            "comparten o, con between=laboratorios, qué laboratorios comparten más trabajo con "
            "otros.",
            {"person": text, "lab": a_lab, "between": {"type": "string", "enum": BETWEEN}},
            [],
        ),
        function(
            "work_abstract",
            "Devuelve el resumen (abstract) y temas en OpenAlex de un artículo o trabajo de "
            "congreso concreto del CIC. Úsala cuando pregunten de qué trata un artículo "
            "mencionado, qué métodos o datos usa, o pidan más detalle sobre una publicación. "
            "No busca por tema general (para eso está search_works); las tesis y proyectos del "
            "CIC no tienen resumen en OpenAlex.",
            {
                "title": {
                    "type": "string",
                    "minLength": 2,
                    "maxLength": MAX_TITLE_QUERY_CHARS,
                    "description": "Título o fragmento distintivo del artículo o trabajo.",
                },
                "person": text,
            },
            ["title"],
        ),
        function(
            "query_catalog",
            "Consulta vistas curadas del catálogo del CIC. "
            "(1) vista=personas: lista completa (sin recortar) de quienes integran un laboratorio "
            "o están en el SNII (usa snii_nivel=cualquiera cuando no pidan un nivel específico), "
            "conteos agrupados por laboratorio o por nivel SNII, o filtro por umbral mínimo "
            "(metrica_min + valor_min). "
            "(2) vista=resumen_cic: totales generales deduplicados del CIC y proporción de "
            "títulos en inglés, o temas distintivos y resumen de un laboratorio si se pasa lab. "
            "(3) vista=produccion_anual: publicaciones por año de todo el CIC, de un laboratorio "
            "(lab) o de una persona (person); admite anio_desde, anio_hasta y fuente=openalex "
            "(solo con person). "
            "(4) vista=revistas: revistas y congresos donde más publica todo el CIC, un "
            "laboratorio (lab) o una persona (person), en fuente=catalogo u openalex. "
            "Úsala para «quiénes conforman / integran el laboratorio X», «quiénes están en el "
            "SNII» (snii_nivel=cualquiera), «cuántas personas hay en cada nivel del SNII», "
            "«cuántas tesis/proyectos/laboratorios tiene el CIC en total», «qué porcentaje se "
            "publica en inglés», «qué temas caracterizan al laboratorio X», «cómo ha evolucionado "
            "la producción por año» o «en qué revistas o congresos publica más…». "
            "Pasa lab en vista=personas solo cuando nombren explícitamente un laboratorio («del "
            "laboratorio…»): para «quién trabaja en IA / NLP / robótica / ciberseguridad» como "
            "tema usa search_works; para un ranking top-N usa rank_people; para comparar "
            "laboratorios o ver cuál es el más grande usa compare_labs.",
            {
                "vista": {"type": "string", "enum": list(CATALOG_VIEWS)},
                "lab": a_lab,
                "person": text
                | {"description": "Solo para vista=produccion_anual o vista=revistas."},
                "fuente": {
                    "type": "string",
                    "enum": list(CATALOG_SOURCES),
                    "description": "Solo para vista=produccion_anual (openalex solo con person) o "
                    "vista=revistas. Por defecto catalogo.",
                },
                "anio_desde": {
                    "type": "integer",
                    "minimum": FIRST_YEAR,
                    "maximum": data_year,
                    "description": "Solo para vista=produccion_anual.",
                },
                "anio_hasta": {
                    "type": "integer",
                    "minimum": FIRST_YEAR,
                    "maximum": data_year,
                    "description": "Solo para vista=produccion_anual.",
                },
                "snii_nivel": {
                    "type": "string",
                    "enum": list(SNII_FILTER_LEVELS),
                    "description": "Solo para vista=personas. Usa «cualquiera» cuando pregunten "
                    "quiénes están o pertenecen al SNII sin pedir un nivel concreto.",
                },
                "metrica_min": {
                    "type": "string",
                    "enum": list(VIEW_METRIC_COLUMNS),
                    "description": "Solo para vista=personas; requiere valor_min.",
                },
                "valor_min": {"type": "integer", "minimum": 1, "maximum": 1_000_000},
                "agrupar_por": {
                    "type": "string",
                    "enum": list(GROUP_BY_FIELDS),
                    "description": "Solo para vista=personas. Usa snii_nivel para contar cuántas "
                    "personas hay en cada nivel del SNII.",
                },
            },
            ["vista"],
        ),
    ]


def argument_names() -> dict[str, frozenset[str]]:
    """Each tool's argument names, as its schema defines them."""
    return {
        tool["function"]["name"]: frozenset(tool["function"]["parameters"]["properties"])
        for tool in definitions()
    }


def check_arguments(schema: Payload, arguments: Mapping[str, Any]) -> Payload:
    """The arguments, if they fit the tool's schema; ToolInputError otherwise."""
    properties = schema["properties"]
    unknown = sorted(set(arguments) - set(properties))
    if unknown:
        raise ToolInputError(f"Argumentos desconocidos: {', '.join(unknown)}.")
    missing = [name for name in schema["required"] if arguments.get(name) is None]
    if missing:
        raise ToolInputError(f"Faltan argumentos: {', '.join(missing)}.")
    return {
        name: check_value(name, value, properties[name])
        for name, value in arguments.items()
        if value is not None
    }


def check_value(name: str, value: Any, rule: Payload) -> Any:
    """One argument against its rule: type, length, range, allowed values."""
    checks: dict[str, Callable[[str, Any, Payload], Any]] = {
        "string": check_text,
        "integer": check_integer,
        "array": check_list,
    }
    return checks[rule["type"]](name, value, rule)


def check_text(name: str, value: Any, rule: Payload) -> str:
    """A non-empty text within its length and, if it has one, its list of allowed values."""
    if not isinstance(value, str) or not value.strip():
        raise ToolInputError(f"{name} debe ser un texto no vacío.")
    value = value.strip()
    longest = rule.get("maxLength")
    if longest is not None and len(value) > longest:
        raise ToolInputError(f"{name} admite hasta {longest} caracteres.")
    if "enum" in rule and value not in rule["enum"]:
        raise ToolInputError(f"{name} debe ser uno de: {', '.join(rule['enum'])}.")
    return value


def check_integer(name: str, value: Any, rule: Payload) -> int:
    """An int (not a bool) within its range."""
    if type(value) is not int or not rule["minimum"] <= value <= rule["maximum"]:
        raise ToolInputError(
            f"{name} debe ser un entero entre {rule['minimum']} y {rule['maximum']}."
        )
    return value


def check_list(name: str, value: Any, rule: Payload) -> list[Any]:
    """A list of the allowed size whose items each pass their own rule."""
    if not isinstance(value, list) or not rule["minItems"] <= len(value) <= rule["maxItems"]:
        raise ToolInputError(f"{name} debe ser una lista de 1 a {rule['maxItems']} textos.")
    return [check_value(name, item, rule["items"]) for item in value]


def number_rows(payload: Payload, first: int) -> int:
    """Gives each row of the payload's lists its number [n], from `first`; the next one."""
    row = first
    for key, value in payload.items():
        if isinstance(value, list) and value and all(isinstance(item, dict) for item in value):
            payload[key] = [{"n": row + i, **item} for i, item in enumerate(value)]
            row += len(value)
    return row


def fields(value: Any) -> list[str]:
    """Every key in the payload, at any depth, in order of appearance."""
    found: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            found += [key, *fields(item)]
    elif isinstance(value, list):
        for item in value:
            found += fields(item)
    return found


def person_or_reply(query: str) -> str:
    """The one person `query` names; Reply when there is none or several."""
    match = names.person(query)
    if match.found is not None:
        return match.found
    raise Reply(
        {"candidatos": [{"nombre": name} for name in match.candidates]}
        if match.candidates
        else {"encontrado": False}
    )


def lab_or_reply(query: str) -> str:
    """The one lab `query` names; Reply when there is none or several."""
    match = names.lab(query)
    if match.found is not None:
        return match.found
    raise Reply(
        {"candidatos": [{"laboratorio": lab} for lab in match.candidates]}
        if match.candidates
        else {"encontrado": False}
    )


def lab_names() -> list[str]:
    """The labs, for the tools' descriptions; none if the snapshot cannot be read (the tool
    that is called says so)."""
    try:
        return load("lab_stats")["lab"].sort().to_list()
    except (OSError, pl.exceptions.PolarsError):
        return []


def last_data_year() -> int:
    """The snapshot's year, for the tools' descriptions; the clock's if the snapshot cannot
    be read (the tool that is called says so)."""
    try:
        return snapshot_year()
    except (OSError, pl.exceptions.PolarsError):
        return current_year()


def labs_by_person() -> dict[str, str | None]:
    return dict(load("people").select("person", "lab").iter_rows())


class ChatTools:
    """The tools of one chat. `search` is the finder's search (semantic, else by terms)."""

    def __init__(self, search: Search) -> None:
        self.search = search
        self.runners: dict[str, Callable[..., Payload]] = {
            "search_works": self.search_works,
            "person_profile": self.person_profile,
            "rank_people": self.rank_people,
            "compare_labs": self.compare_labs,
            "topic_trends": self.topic_trends,
            "collaborations": self.collaborations,
            "list_works": self.list_works,
            "work_abstract": self.work_abstract,
            "query_catalog": self.query_catalog,
        }

    def run(self, name: str, arguments: Mapping[str, Any], *, first_row: int = 1) -> ToolOutput:
        """Runs one tool call; rows are numbered from `first_row`."""
        schemas = {
            tool["function"]["name"]: tool["function"]["parameters"] for tool in definitions()
        }
        try:
            if name not in schemas:
                raise ToolInputError(f"No existe la herramienta {name}.")
            normalized = _normalize_arguments(name, arguments)
            payload = self.runners[name](**check_arguments(schemas[name], normalized))
        except ToolInputError as error:
            payload = {"error": str(error)}
        except Reply as reply:
            payload = reply.payload
        except (OSError, pl.exceptions.PolarsError):
            log.exception("La herramienta %s no pudo leer la foto de datos", name)
            payload = {"error": "Los datos no están disponibles en este momento."}
        next_row = number_rows(payload, first_row)
        return ToolOutput(payload, dictionary.glossary(fields(payload)), next_row)

    def search_works(self, query: str, english: str | None = None) -> Payload:
        # «personas sordas» alone misses «…Dynamic Signs in Mexican Sign Language». The finder
        # rejects a search over MAX_QUERY_CHARS: a long one goes without the English title.
        both = f"{query}, {english}" if english else query
        results = self.search(both if len(both) <= MAX_QUERY_CHARS else query)
        # As in the finder page: a result has the lab of its closest work, which in a
        # co-directed thesis can be another person's.
        homes = labs_by_person()
        return {
            "busqueda": "semántica" if results.semantic else "por términos",
            "terminos_reconocidos": list(results.recognized),
            "asesores_afines": [
                _search_hit(row, "nombre", semantic=results.semantic, homes=homes)
                for row in results.people.head(SHOWN_PEOPLE).iter_rows(named=True)
            ],
            "laboratorios_afines": [
                _search_hit(row, "laboratorio", semantic=results.semantic, homes=homes)
                for row in results.labs.head(SHOWN_LABS).iter_rows(named=True)
            ],
        }

    def person_profile(self, name: str) -> Payload:
        person = person_or_reply(name)
        row = load("people").filter(pl.col("person") == person).row(0, named=True)
        roles = load("advisor_roles").filter(pl.col("person") == person)

        def theses(level: str, role: list[str]) -> int:
            mine = roles.filter((pl.col("level") == level) & pl.col("role").is_in(role))
            return int(mine["theses"].sum())

        profile: Payload = {"nombre": person, "laboratorio": row["lab"]}
        for key, level in LEVELS.items():
            profile[f"tesis_dirigidas_{key}"] = theses(level, DIRECTOR_ROLES)
            profile[f"comite_{key}"] = theses(level, [COMMITTEE])
        profile |= {
            "articulos": row["articles"],
            "congresos": row["conferences"],
            "publicaciones": row["outputs"],
            "proyectos": row["projects"],
            "proyectos_responsable": row["projects_led"],
            "primer_anio_publicacion": row["first_year"],
            "ultimo_anio_publicacion": row["last_year"],
            **snii_fields(person),
            **openalex_fields(person),
            "temas": topics(person),
        }
        return {"perfil": [profile], "trabajos_recientes": recent_works(person)}

    def rank_people(
        self,
        metric: str,
        since_year: int | None = None,
        lab: str | None = None,
        limit: int = DEFAULT_LIMIT,
    ) -> Payload:
        if since_year is not None and metric not in PUBLICATION_METRICS:
            raise ToolInputError(
                "since_year solo aplica a publicaciones, articulos y congresos: las tesis y los "
                "proyectos del catálogo no tienen un año comparable."
            )
        scope = load("people").select("person", "lab")
        if lab is not None:
            lab = lab_or_reply(lab)
            scope = scope.filter(pl.col("lab") == lab)
        values = scope.join(metric_values(metric, since_year), on="person")
        # A linked OpenAlex author with 0 citations is data; elsewhere 0 means "none".
        shown = values if metric in OPENALEX_METRICS else values.filter(pl.col("valor") > 0)
        ranked = shown.sort(["valor", "person"], descending=[True, False]).with_columns(
            posicion=pl.col("valor").rank("min", descending=True).cast(pl.Int64)
        )
        if ranked.height > limit:
            ranked = ranked.filter(pl.col("posicion") <= ranked["posicion"][limit - 1])
        payload: Payload = {
            "metrica": metric,
            "fuente": "OpenAlex" if metric in OPENALEX_METRICS else CATALOG_SOURCE,
            "alcance": "todo el CIC, todos los temas"
            if lab is None
            else "ese laboratorio, todos los temas",
        }
        if since_year is not None:
            payload["desde_anio"] = since_year
        if lab is not None:
            payload["laboratorio"] = lab
        if metric in OPENALEX_METRICS:
            # Not linked is not zero: say how many are left out instead of ranking them last.
            payload |= {
                "personas_consideradas": scope.height,
                "con_dato": values.height,
                "sin_dato": scope.height - values.height,
            }
        payload["ranking"] = [
            {
                "posicion": r["posicion"],
                "nombre": r["person"],
                "laboratorio": r["lab"],
                "valor": r["valor"],
            }
            for r in ranked.head(MAX_RANKED).iter_rows(named=True)
        ]
        if ranked.height > MAX_RANKED:
            payload["empatados_sin_mostrar"] = ranked.height - MAX_RANKED
        return payload

    def list_works(
        self,
        kind: str,
        person: str | None = None,
        lab: str | None = None,
        since_year: int | None = None,
        order: str | None = None,
        role: str | None = None,
        limit: int = DEFAULT_LIMIT,
    ) -> Payload:
        if role is not None and (person is None or kind not in LEADING):
            raise ToolInputError("role solo aplica a los proyectos o las tesis de una persona.")
        if person is not None and lab is not None:
            raise ToolInputError(PERSON_OR_LAB_ERROR)
        if order == "citas" and kind != "openalex":
            raise ToolInputError(
                "order=citas solo aplica a kind=openalex: el catálogo no tiene citas."
            )
        if since_year is not None and kind in THESIS_KINDS:
            raise ToolInputError("since_year no aplica a tesis: el catálogo no registra su año.")
        who = person_or_reply(person) if person is not None else None
        where = lab_or_reply(lab) if lab is not None else None
        works = work_rows(kind, who, where)
        if since_year is not None:
            works = works.filter(pl.col("anio") >= since_year)
        payload: Payload = {"tipo_trabajo": kind}
        total = works.height
        if kind in LEADING and who is not None:
            # Leading and taking part are counted apart (the doctorate trap).
            leads = pl.col("personas").list.eval(
                (pl.element().struct.field("nombre") == who)
                & pl.element().struct.field("rol").is_in(LEADING[kind])
            )
            works = works.with_columns(dirige=leads.list.any())
            led = int(works["dirige"].sum())
            if kind in THESIS_KINDS:
                payload |= {"total_dirigidas": led, "total_comite": total - led}
            else:
                payload |= {"total_responsable": led, "total_colaboracion": total - led}
            if role == LEADS:
                # The count that goes with the list; the other one is not what was asked.
                works = works.filter("dirige")
                total = led
                payload.pop("total_comite", None)
                payload.pop("total_colaboracion", None)
                payload["solo_las_que_dirige"] = True
        if kind in THESIS_KINDS and who is not None:
            works = works.sort(["dirige", "titulo"], descending=[True, False])
        else:
            by_citations = kind == "openalex" and order != "recientes"
            keys = ["citas", "anio", "titulo"] if by_citations else ["anio", "titulo"]
            descending = [*([True] * (len(keys) - 1)), False]
            works = works.sort(keys, descending=descending, nulls_last=True)
        if who is not None:
            payload["persona_consultada"] = who
            # Always include the person's catalog lab so the answer model never guesses it.
            payload["laboratorio"] = labs_by_person().get(who)
        if where is not None:
            payload["laboratorio_consultado"] = where
            # Its works have authors from other labs too.
            homes = labs_by_person()
        if since_year is not None:
            payload["desde_anio"] = since_year
        shown = [
            shown_work(row)
            for row in works.head(limit).drop("dirige", strict=False).iter_rows(named=True)
        ]
        if where is not None:
            for work in shown:
                # A thesis of the lab may have nobody in the catalog: no "personas".
                if "personas" in work:
                    work["personas"] = [
                        {**one, "laboratorio": homes.get(one["nombre"])} for one in work["personas"]
                    ]
        if kind == "openalex":
            # Only the 25 most cited per person are stored: called a total, it was told as all
            # of someone's works («tiene 25 trabajos en OpenAlex», with 459).
            payload["mas_citados_guardados"] = total
            if who is not None:
                payload |= {
                    key: value
                    for key, value in openalex_fields(who).items()
                    if key == "openalex_trabajos"
                }
        else:
            payload["total_trabajos"] = total
        payload["trabajos_mostrados"] = len(shown)
        payload["trabajos"] = shown
        return payload

    def compare_labs(self, labs: list[str] | None = None) -> Payload:
        stats = load("lab_stats").sort("lab")
        if labs is not None:
            chosen = list(dict.fromkeys(lab_or_reply(lab) for lab in labs))
            stats = stats.filter(pl.col("lab").is_in(chosen)).sort(
                pl.col("lab").replace_strict({lab: i for i, lab in enumerate(chosen)})
            )
        members = load("people").select("person", "lab").drop_nulls("lab")
        snii = registered_snii().join(members, on="person")
        openalex = load_optional("openalex_authors")
        linked = (
            members.join(openalex.select("person", "cited_by_count"), on="person")
            if openalex is not None
            else members.with_columns(cited_by_count=pl.lit(0)).clear()
        )
        rows = []
        for row in stats.iter_rows(named=True):
            lab_snii = snii.filter(pl.col("lab") == row["lab"])
            lab_openalex = linked.filter(pl.col("lab") == row["lab"])
            rows.append(
                {
                    "laboratorio": row["lab"],
                    "investigadores": row["researchers"],
                    "tesis": row["theses"],
                    "tesis_doctorado": row["doctorate"],
                    "proporcion_doctorado": round(row["doctorate_share"] or 0, 2),
                    "publicaciones": row["outputs"],
                    "publicaciones_recientes": row["recent_outputs"],
                    "publicaciones_por_persona": row["outputs_per_researcher"],
                    "proyectos": row["projects"],
                    "snii_registrados": lab_snii.height,
                    "snii_por_nivel": [
                        {"snii_nivel": level, "investigadores_en_nivel": count}
                        for level, count in lab_snii.group_by("level")
                        .len()
                        .sort("level")
                        .iter_rows()
                    ],
                    "openalex_vinculados": lab_openalex.height,
                    "openalex_citas_suma": int(lab_openalex["cited_by_count"].sum()),
                }
            )
        payload: Payload = {"laboratorios": rows}
        if len(rows) > 1:
            payload["valores_mas_altos"] = leaders(rows)
        return payload

    def topic_trends(self, years: int = DEFAULT_TREND_YEARS) -> Payload:
        year = last_complete_year()
        every = rising_terms(years, 1, year=year)
        # Few titles say nothing of a trend; the most frequent need no such floor.
        trends = every.filter(pl.col("recent") + pl.col("before") >= TREND_MIN_TITLES)

        def rows(frame: pl.DataFrame) -> list[Payload]:
            return [
                {
                    "termino": r["term"],
                    "cambio_puntos": round(r["change"], 1),
                    "titulos_periodo_reciente": r["recent"],
                    "titulos_periodo_anterior": r["before"],
                }
                for r in frame.head(SHOWN_TERMS).iter_rows(named=True)
            ]

        return {
            "periodo_reciente": f"{year - years + 1}–{year}",
            "periodo_anterior": f"{year - 2 * years + 1}–{year - years}",
            "crecen": rows(
                trends.filter(pl.col("change") > 0).sort(
                    ["change", "term"], descending=[True, False]
                )
            ),
            "bajan": rows(trends.filter(pl.col("change") < 0).sort(["change", "term"])),
            # Without these, "what was studied most ten years ago?" got the terms that fell.
            "mas_frecuentes_reciente": rows(
                every.sort(["recent", "term"], descending=[True, False])
            ),
            "mas_frecuentes_anterior": rows(
                every.sort(["before", "term"], descending=[True, False])
            ),
        }

    def collaborations(
        self, person: str | None = None, lab: str | None = None, between: str | None = None
    ) -> Payload:
        if person is not None and lab is not None:
            raise ToolInputError(
                "Pide las colaboraciones de una persona o de un laboratorio, no de ambos."
            )
        if between is not None and (person is not None or lab is not None):
            raise ToolInputError("between compara todo el CIC: úsalo sin person ni lab.")
        pairs = load("person_pairs")
        if person is not None:
            person = person_or_reply(person)
            labs = labs_by_person()
            mine = pairs.filter(pl.col("person") == person).sort(
                ["theses", "other"], descending=[True, False]
            )
            return {
                "nombre": person,
                "colaboradores": [
                    {
                        "otra_persona": other,
                        "laboratorio": labs.get(other),
                        "tesis_compartidas": theses,
                    }
                    for other, theses in mine.head(SHOWN_PAIRS)
                    .select("other", "theses")
                    .iter_rows()
                ],
            }
        if lab is not None:
            return lab_links(lab_or_reply(lab))
        if between == "laboratorios":
            return {"laboratorios_que_mas_comparten": most_linked_labs()}
        return {
            "parejas": [
                {"nombre": first, "otra_persona": second, "tesis_compartidas": theses}
                for first, second, theses in unique_duos(pairs).head(SHOWN_PAIRS).iter_rows()
            ]
        }

    def work_abstract(self, title: str, person: str | None = None) -> Payload:
        """Looks up the OpenAlex abstract and topics for a specific publication."""
        resolved = person_or_reply(person) if person is not None else None
        if load_optional("openalex_abstracts") is None:
            raise ToolInputError("Los resúmenes de OpenAlex no están disponibles.")
        matches = abstracts.search_abstracts(title, person=resolved, limit=SHOWN_ABSTRACTS)
        if not matches:
            return {"encontrado": False, "fuente": "OpenAlex"}
        return {"fuente": "OpenAlex", "trabajos": [_abstract_entry(match) for match in matches]}

    def query_catalog(
        self,
        vista: str,
        lab: str | None = None,
        person: str | None = None,
        fuente: str | None = None,
        anio_desde: int | None = None,
        anio_hasta: int | None = None,
        snii_nivel: str | None = None,
        metrica_min: str | None = None,
        valor_min: int | None = None,
        agrupar_por: str | None = None,
    ) -> Payload:
        """Queries curated Polars views without arbitrary cutoffs or schema traps."""
        persona_only = (snii_nivel, metrica_min, valor_min, agrupar_por)
        if vista == "resumen_cic":
            if any(x is not None for x in (*persona_only, person, fuente, anio_desde, anio_hasta)):
                raise ToolInputError(
                    "vista=resumen_cic solo acepta lab (opcional); para comparar laboratorios "
                    "usa compare_labs."
                )
            return _query_resumen_cic(lab)
        if vista == "produccion_anual":
            if any(x is not None for x in persona_only):
                raise ToolInputError(
                    "snii_nivel, metrica_min, valor_min y agrupar_por solo aplican a "
                    "vista=personas."
                )
            return _query_produccion_anual(
                lab=lab,
                person=person,
                fuente=fuente or "catalogo",
                anio_desde=anio_desde,
                anio_hasta=anio_hasta,
            )
        if vista == "revistas":
            if any(x is not None for x in (*persona_only, anio_desde, anio_hasta)):
                raise ToolInputError(
                    "vista=revistas solo acepta lab, person y fuente (catalogo u openalex)."
                )
            return _query_revistas(lab=lab, person=person, fuente=fuente or "catalogo")
        if any(x is not None for x in (person, fuente, anio_desde, anio_hasta)):
            raise ToolInputError(
                "person, fuente, anio_desde y anio_hasta solo aplican a vista=produccion_anual "
                "o vista=revistas."
            )
        return _query_personas(
            lab=lab,
            snii_nivel=snii_nivel,
            metrica_min=metrica_min,
            valor_min=valor_min,
            agrupar_por=agrupar_por,
        )


def _normalize_arguments(name: str, arguments: Mapping[str, Any]) -> Mapping[str, Any]:
    """Canonicalizes accent/case variants of closed enum values (e.g. "Emerito" -> "Emérito")."""
    if name != "query_catalog":
        return arguments
    raw_snii = arguments.get("snii_nivel")
    if isinstance(raw_snii, str):
        canonical = SNII_LEVEL_CANONICAL.get(" ".join(text.words(raw_snii)))
        if canonical is not None and canonical != raw_snii:
            return {**arguments, "snii_nivel": canonical}
    return arguments


def _query_resumen_cic(lab: str | None) -> Payload:
    """CIC-wide deduplicated totals + language shares, or one lab's summary + distinctive terms."""
    has_snii = load_optional("snii") is not None
    if lab is not None:
        resolved = lab_or_reply(lab)
        stats = load("lab_stats").filter(pl.col("lab") == resolved)
        if stats.is_empty():
            return {"encontrado": False}
        row = stats.row(0, named=True)
        summary: Payload = {
            "laboratorio": resolved,
            "investigadores": int(row["researchers"]),
            "tesis": int(row["theses"]),
            "publicaciones": int(row["outputs"]),
            "proyectos": int(row["projects"]),
        }
        if has_snii:
            summary["snii_registrados"] = (
                views.people_view()
                .filter((pl.col("lab") == resolved) & pl.col("snii_level").is_not_null())
                .height
            )
        signature = views.lab_signature_view(resolved).head(SHOWN_SIGNATURE_TERMS)
        payload: Payload = {
            "vista": "resumen_cic",
            "laboratorio": resolved,
            "resumen_laboratorio": [summary],
            "temas_distintivos": [
                {
                    "termino": r["term"],
                    "titulos_en_lab": r["here"],
                    "titulos_en_cic": r["everywhere"],
                    "veces_mas_frecuente": round(r["lift"], 1),
                }
                for r in signature.iter_rows(named=True)
            ],
        }
        if has_snii and (cut := snii_cut()) is not None:
            payload["snii_corte"] = cut
        return payload

    totals_df = views.cic_totals_view()
    lang_df = views.language_summary_view()
    payload = {
        "vista": "resumen_cic",
        "alcance": SCOPE_ALL_CIC,
        "totales": [
            {"medida": CIC_TOTAL_LABELS.get(r["metric"], r["metric"]), "valor": r["value"]}
            for r in totals_df.iter_rows(named=True)
        ],
        "idiomas": [
            {
                "tipo": kind_in_words(r["source"]),
                "titulos_totales": r["titles"],
                "titulos_en_ingles": r["english"],
                "porcentaje_ingles": r["english_pct"],
            }
            for r in lang_df.iter_rows(named=True)
        ],
    }
    if has_snii:
        payload["snii_registrados"] = (
            views.people_view().filter(pl.col("snii_level").is_not_null()).height
        )
        if (cut := snii_cut()) is not None:
            payload["snii_corte"] = cut
    return payload


def _validate_personas_query(
    *,
    lab: str | None,
    snii_nivel: str | None,
    metrica_min: str | None,
    valor_min: int | None,
    agrupar_por: str | None,
) -> None:
    """Checks cross-argument rules for `query_catalog(vista='personas')`."""
    if (metrica_min is None) != (valor_min is None):
        raise ToolInputError(
            "Para filtrar por umbral debes indicar tanto metrica_min como valor_min."
        )
    if agrupar_por == "laboratorio" and lab is not None:
        raise ToolInputError("agrupar_por=laboratorio compara varios laboratorios: úsalo sin lab.")
    if agrupar_por == "snii_nivel" and snii_nivel not in (None, "cualquiera"):
        raise ToolInputError(
            "agrupar_por=snii_nivel cuenta todos los niveles: úsalo sin fijar un nivel concreto."
        )
    if (snii_nivel is not None or agrupar_por == "snii_nivel") and load_optional("snii") is None:
        raise ToolInputError("El padrón del SNII no está disponible.")
    if metrica_min in OPENALEX_METRICS and load_optional("openalex_authors") is None:
        raise ToolInputError("Los datos de OpenAlex no están disponibles.")


def _filter_personas_frame(
    *,
    resolved_lab: str | None,
    snii_nivel: str | None,
    metrica_min: str | None,
    valor_min: int | None,
) -> tuple[pl.DataFrame, tuple[int, int, int] | None]:
    """Applies lab, SNII, and threshold filters to `people_view()`, tracking OpenAlex scope."""
    frame = views.people_view()
    if resolved_lab is not None:
        frame = frame.filter(pl.col("lab") == resolved_lab)
    if snii_nivel == "cualquiera":
        frame = frame.filter(pl.col("snii_level").is_not_null())
    elif snii_nivel is not None:
        frame = frame.filter(pl.col("snii_level") == snii_nivel)

    openalex_scope: tuple[int, int, int] | None = None
    if metrica_min is not None and valor_min is not None:
        col = VIEW_METRIC_COLUMNS[metrica_min]
        if metrica_min in OPENALEX_METRICS:
            linked = frame.filter(pl.col(col).is_not_null()).height
            openalex_scope = (frame.height, linked, frame.height - linked)
        frame = frame.filter(pl.col(col) >= valor_min)
    return frame, openalex_scope


def _personas_metadata(
    *,
    resolved_lab: str | None,
    snii_nivel: str | None,
    metrica_min: str | None,
    valor_min: int | None,
    agrupar_por: str | None,
    openalex_scope: tuple[int, int, int] | None,
) -> Payload:
    """Builds the top-level metadata dict for a `vista='personas'` payload."""
    uses_snii = snii_nivel is not None or agrupar_por == "snii_nivel"
    if metrica_min in OPENALEX_METRICS:
        source_label = "OpenAlex"
    elif uses_snii:
        source_label = "padrón del SNII"
    else:
        source_label = CATALOG_SOURCE

    payload: Payload = {
        "vista": "personas",
        "alcance": SCOPE_THAT_LAB if resolved_lab is not None else SCOPE_ALL_CIC,
        "fuente": source_label,
    }
    if resolved_lab is not None:
        payload["laboratorio"] = resolved_lab
    if snii_nivel is not None:
        payload["snii_nivel_filtrado"] = snii_nivel
    if uses_snii and (cut := snii_cut()) is not None:
        payload["snii_corte"] = cut
    if metrica_min is not None and valor_min is not None:
        payload["filtro_metrica"] = metrica_min
        payload["valor_minimo"] = valor_min
    if openalex_scope is not None and agrupar_por != "snii_nivel":
        considered, with_data, without_data = openalex_scope
        payload |= {
            "personas_consideradas": considered,
            "con_dato": with_data,
            "sin_dato": without_data,
        }
    return payload


def _query_personas(
    *,
    lab: str | None,
    snii_nivel: str | None,
    metrica_min: str | None,
    valor_min: int | None,
    agrupar_por: str | None,
) -> Payload:
    """Filters, groups, or lists CIC staff completely from `views.people_view()`."""
    _validate_personas_query(
        lab=lab,
        snii_nivel=snii_nivel,
        metrica_min=metrica_min,
        valor_min=valor_min,
        agrupar_por=agrupar_por,
    )
    resolved_lab = lab_or_reply(lab) if lab is not None else None
    frame, openalex_scope = _filter_personas_frame(
        resolved_lab=resolved_lab,
        snii_nivel=snii_nivel,
        metrica_min=metrica_min,
        valor_min=valor_min,
    )
    payload = _personas_metadata(
        resolved_lab=resolved_lab,
        snii_nivel=snii_nivel,
        metrica_min=metrica_min,
        valor_min=valor_min,
        agrupar_por=agrupar_por,
        openalex_scope=openalex_scope,
    )
    if agrupar_por == "snii_nivel":
        return _grouped_by_snii(payload, frame)
    if agrupar_por == "laboratorio":
        return _grouped_by_lab(payload, frame)
    return _listed_personas(payload, frame, metrica_min)


def _grouped_by_snii(payload: Payload, frame: pl.DataFrame) -> Payload:
    """Counts CIC staff per SNII level in canonical order, plus how many have no roster match."""
    registered = frame.filter(pl.col("snii_level").is_not_null())
    counts = dict(registered.group_by("snii_level").len().iter_rows())
    ordered = [lvl for lvl in views.SNII_LEVEL_ORDER if lvl in counts]
    extras = sorted(set(counts) - set(views.SNII_LEVEL_ORDER))
    groups = [
        {"snii_nivel": lvl, "personas_en_grupo": int(counts[lvl])} for lvl in ordered + extras
    ]
    return payload | {
        "agrupar_por": "snii_nivel",
        "personas_consideradas": frame.height,
        "snii_registrados": registered.height,
        "sin_dato": frame.height - registered.height,
        "grupos": groups,
    }


def _grouped_by_lab(payload: Payload, frame: pl.DataFrame) -> Payload:
    """Counts matching CIC staff per laboratory, highest count first then alphabetically."""
    grouped = frame.group_by("lab").len("count").sort(["count", "lab"], descending=[True, False])
    groups = [
        {"laboratorio": lab_name, "personas_en_grupo": int(cnt)}
        for lab_name, cnt in grouped.iter_rows()
    ]
    return payload | {
        "agrupar_por": "laboratorio",
        "total_coincidencias": frame.height,
        "grupos": groups,
    }


def _listed_personas(payload: Payload, frame: pl.DataFrame, metrica_min: str | None) -> Payload:
    """Complete list of matching CIC staff, with zero truncation."""
    if metrica_min is not None:
        col = VIEW_METRIC_COLUMNS[metrica_min]
        ordered = frame.sort([col, "person"], descending=[True, False])
    else:
        ordered = frame.sort("person")
    members: list[Payload] = []
    for r in ordered.iter_rows(named=True):
        entry: Payload = {"nombre": r["person"], "laboratorio": r["lab"]}
        if r["snii_level"] is not None:
            entry["snii_nivel"] = r["snii_level"]
        if metrica_min is not None:
            entry["valor"] = int(r[VIEW_METRIC_COLUMNS[metrica_min]])
        members.append(entry)
    return payload | {"total_coincidencias": len(members), "integrantes": members}


def _load_yearly_frame(
    *,
    who: str | None,
    where: str | None,
    fuente: str,
    anio_desde: int | None,
    anio_hasta: int | None,
) -> pl.DataFrame:
    """Loads, year-filters, and caps the yearly series frame for `produccion_anual`."""
    if fuente == "openalex" and who is not None:
        frame = views.openalex_yearly_view(who)
        if frame is None:
            raise ToolInputError("Los datos anuales de OpenAlex no están disponibles.")
    else:
        frame = views.yearly_outputs_view(lab=where, person=who)
    if anio_desde is not None:
        frame = frame.filter(pl.col("year") >= anio_desde)
    if anio_hasta is not None:
        frame = frame.filter(pl.col("year") <= anio_hasta)
    cap = DEFAULT_SERIES_YEARS if (anio_desde is None and anio_hasta is None) else MAX_SERIES_YEARS
    return frame.tail(cap) if frame.height > cap else frame


def _yearly_series_body(frame: pl.DataFrame, fuente: str) -> Payload:
    """Formats yearly rows, period totals, peak year, and partial-year flag."""
    if fuente == "openalex":
        series = [
            {
                "anio": int(r["year"]),
                "openalex_trabajos": int(r["works"]),
                "openalex_citas": int(r["citations"]),
            }
            for r in frame.iter_rows(named=True)
        ]
        peak = frame.sort(["works", "year"], descending=[True, True]).row(0, named=True)
        body: Payload = {
            "total_trabajos_periodo": int(frame["works"].sum()),
            "total_citas_periodo": int(frame["citations"].sum()),
            "anio_pico": int(peak["year"]),
            "valor_pico": int(peak["works"]),
            "serie_anual": series,
        }
    else:
        series = [
            {
                "anio": int(r["year"]),
                "articulos": int(r["articles"]),
                "congresos": int(r["conferences"]),
                "publicaciones": int(r["outputs"]),
            }
            for r in frame.iter_rows(named=True)
        ]
        peak = frame.sort(["outputs", "year"], descending=[True, True]).row(0, named=True)
        body = {
            "total_periodo": int(frame["outputs"].sum()),
            "total_articulos_periodo": int(frame["articles"].sum()),
            "total_congresos_periodo": int(frame["conferences"].sum()),
            "anio_pico": int(peak["year"]),
            "valor_pico": int(peak["outputs"]),
            "serie_anual": series,
        }
    partial = last_data_year()
    if any(row["anio"] >= partial for row in series):
        body["ultimo_anio_parcial"] = partial
    return body


def _catalog_scope_fields(
    who: str | None, where: str | None, *, vista: str, fuente: str
) -> Payload:
    """Builds the shared scope/source header fields for `produccion_anual` and `revistas`."""
    if who is not None:
        scope = SCOPE_THAT_PERSON
    elif where is not None:
        scope = SCOPE_THAT_LAB
    else:
        scope = SCOPE_ALL_CIC

    payload: Payload = {
        "vista": vista,
        "alcance": scope,
        "fuente": "OpenAlex" if fuente == "openalex" else CATALOG_SOURCE,
    }
    if who is not None:
        payload["persona_consultada"] = who
        payload["laboratorio"] = labs_by_person().get(who)
    if where is not None:
        payload["laboratorio_consultado"] = where
    return payload


def _query_produccion_anual(
    *,
    lab: str | None,
    person: str | None,
    fuente: str,
    anio_desde: int | None,
    anio_hasta: int | None,
) -> Payload:
    """Yearly publications for all of CIC (deduplicated), one lab, or one person."""
    if person is not None and lab is not None:
        raise ToolInputError(PERSON_OR_LAB_ERROR)
    if anio_desde is not None and anio_hasta is not None and anio_desde > anio_hasta:
        raise ToolInputError("anio_desde no puede ser mayor que anio_hasta.")
    if fuente == "openalex" and person is None:
        raise ToolInputError(
            "En produccion_anual, fuente=openalex solo está disponible para una persona; "
            "para un laboratorio o todo el CIC usa fuente=catalogo."
        )
    who = person_or_reply(person) if person is not None else None
    where = lab_or_reply(lab) if lab is not None else None
    frame = _load_yearly_frame(
        who=who, where=where, fuente=fuente, anio_desde=anio_desde, anio_hasta=anio_hasta
    )

    payload = _catalog_scope_fields(who, where, vista="produccion_anual", fuente=fuente)
    if anio_desde is not None:
        payload["desde_anio"] = anio_desde
    if frame.is_empty():
        return payload | {"serie_anual": []}
    return payload | _yearly_series_body(frame, fuente)


def _format_venue_rows(top: pl.DataFrame, fuente: str) -> list[Payload]:
    """Formats the top venue rows for OpenAlex or catalog `revistas` payloads."""
    if fuente == "openalex":
        return [
            {"revista": r["venue"], "openalex_trabajos": int(r["works"])}
            for r in top.iter_rows(named=True)
        ]
    return [
        {
            "revista": r["venue"],
            "articulos": int(r["articles"]),
            "congresos": int(r["conferences"]),
            "publicaciones": int(r["outputs"]),
            "primer_anio": int(r["first"]) if r["first"] is not None else None,
            "ultimo_anio": int(r["last"]) if r["last"] is not None else None,
        }
        for r in top.iter_rows(named=True)
    ]


def _query_revistas(*, lab: str | None, person: str | None, fuente: str) -> Payload:
    """Top journals and conferences for all of CIC (deduplicated), one lab, or one person."""
    if person is not None and lab is not None:
        raise ToolInputError(PERSON_OR_LAB_ERROR)
    who = person_or_reply(person) if person is not None else None
    where = lab_or_reply(lab) if lab is not None else None

    if fuente == "openalex":
        frame = views.openalex_venues_view(lab=where, person=who)
        if frame is None:
            raise ToolInputError("Las revistas de OpenAlex no están disponibles.")
    else:
        frame = views.catalog_venues_view(lab=where, person=who)

    payload = _catalog_scope_fields(who, where, vista="revistas", fuente=fuente)
    if fuente == "openalex":
        # OpenAlex venue tables store at most the top 200 API groups per scope (dropping unnamed
        # sources and merging duplicate display names), so the row count is always a lower bound.
        payload["total_revistas_distintas_al_menos"] = frame.height
        payload["total_revistas_truncado"] = True
    else:
        payload["total_revistas_distintas"] = frame.height

    payload["revistas"] = _format_venue_rows(frame.head(SHOWN_VENUES), fuente)
    return payload


def _search_snippet(work_label: str, people: Sequence[str]) -> str | None:
    """Short OpenAlex abstract for `work_label` attributed to any CIC author in `people`."""
    for person in people:
        hit = abstracts.find_abstract(work_label, person=person, require_abstract=True)
        if hit is not None:
            return abstracts.truncate_abstract(hit.abstract, MAX_SEARCH_SNIPPET_CHARS)
    return None


def _search_hit(
    row: dict[str, Any], key: str, *, semantic: bool, homes: Mapping[str, str | None]
) -> Payload:
    """One search_works advisor or lab hit, without evidence_count or affinity."""
    found: Payload = {key: row["person" if key == "nombre" else "lab"]}
    if key == "nombre":
        found["laboratorio"] = homes.get(row["person"])
    if not semantic:
        found["terminos_coincidentes"] = row["matched"]
        return found
    if key == "nombre":
        closest = kind_in_words(row["matched"])
        found["trabajo_mas_cercano"] = closest
        found["otros_trabajos"] = other_person_works(row["matched"], row["related"] or [])
        snippet = _search_snippet(closest, [row["person"]])
    else:
        # With who took part: without it, the answers gave a lab's work to whoever
        # they were naming from that lab.
        closest_lab = lab_work(row["matched"], row["evidence_people"])
        found["trabajo_mas_cercano"] = closest_lab
        found["otros_trabajos"] = other_lab_works(
            row["matched"], row["related"] or [], row["related_people"] or []
        )
        snippet = _search_snippet(closest_lab["tipo_y_titulo"], row["evidence_people"] or [])
    if snippet is not None:
        found["resumen_cercano"] = snippet
    return found


def _abstract_entry(match: abstracts.WorkAbstract) -> Payload:
    """Formats one WorkAbstract record into a chat tool row."""
    entry: Payload = {
        "titulo": match.title,
        "fuente": "OpenAlex",
        "resumen": (
            abstracts.truncate_abstract(match.abstract, MAX_CHAT_ABSTRACT_CHARS)
            if match.abstract
            else None
        ),
    }
    optional: dict[str, Any] = {
        "tipo": OPENALEX_TYPES.get(match.kind, match.kind) if match.kind else None,
        "anio": match.year,
        "personas": [{"nombre": name} for name in match.people] if match.people else None,
        "revista": match.venue or None,
        "doi": match.doi or None,
        "temas_openalex": match.topics or None,
    }
    for field_name, value in optional.items():
        if value is not None:
            entry[field_name] = value
    return entry


def leaders(rows: list[Payload]) -> list[Payload]:
    """Which lab has the highest value of each measure among `rows`, every one on a tie."""
    found = []
    for measure, words in LAB_MEASURES.items():
        highest = max(row[measure] or 0 for row in rows)
        found += [
            {"medida": words, "laboratorio": row["laboratorio"], "valor": highest}
            for row in rows
            if highest and row[measure] == highest
        ]
    return found


def metric_values(metric: str, since_year: int | None) -> pl.DataFrame:
    """(person, valor) for everyone with data for `metric`."""
    if metric in THESIS_METRICS:
        level = THESIS_METRICS[metric]
        directed = load("advisor_roles").filter(pl.col("role").is_in(DIRECTOR_ROLES))
        if level is not None:
            directed = directed.filter(pl.col("level") == level)
        values = directed.group_by("person").agg(valor=pl.sum("theses"))
    elif metric in PUBLICATION_METRICS:
        kind = PUBLICATION_METRICS[metric]
        rows = load("person_year")
        if kind is not None:
            rows = rows.filter(pl.col("kind") == kind)
        if since_year is not None:
            rows = rows.filter(pl.col("year") >= since_year)
        values = rows.group_by("person").agg(valor=pl.sum("outputs"))
    elif metric in PROJECT_METRICS:
        values = load("people").select("person", valor=pl.col(PROJECT_METRICS[metric]))
    else:
        openalex = load_optional("openalex_authors")
        if openalex is None:
            return pl.DataFrame(schema={"person": pl.String, "valor": pl.Int64})
        values = openalex.select("person", valor=pl.col(OPENALEX_METRICS[metric])).drop_nulls()
    return values.with_columns(pl.col("valor").cast(pl.Int64))


def registered_snii() -> pl.DataFrame:
    """Everyone with a level in the SNII roster (person, level), as Laboratorios counts them:
    also those whose term has ended, because the roster is slow to show renewals."""
    snii = load_optional("snii")
    if snii is None:
        return pl.DataFrame(schema={"person": pl.String, "level": pl.String})
    return snii.select("person", "level")


def snii_fields(person: str) -> Payload:
    """The person's SNII appointment, or snii_vinculado: false (never "not in the SNII").

    Like the profile page, a term that has ended reads "por actualizar", never as expired:
    they most likely renewed and the roster does not say so yet.
    """
    snii = load_optional("snii")
    mine = snii.filter(pl.col("person") == person) if snii is not None else None
    if mine is None or mine.is_empty():
        return {"snii_vinculado": False}
    row = mine.row(0, named=True)
    if row["end"] is None:
        term = f"desde {row['start']}"
    elif row["end"] < current_year():
        term = "por actualizar"
    else:
        term = f"{row['start']}–{row['end']}"
    return {
        "snii_vinculado": True,
        "snii_nivel": row["level"],
        "snii_vigencia": term,
        "snii_corte": row.get("cut"),
    }


def openalex_fields(person: str) -> Payload:
    """The person's OpenAlex totals, or openalex_vinculado: false (never zeros)."""
    openalex = load_optional("openalex_authors")
    mine = openalex.filter(pl.col("person") == person) if openalex is not None else None
    if mine is None or mine.is_empty():
        return {"openalex_vinculado": False}
    row = mine.row(0, named=True)
    return {
        "openalex_vinculado": True,
        "openalex_trabajos": row["works_count"],
        "openalex_citas": row["cited_by_count"],
        "openalex_h_index": row["h_index"],
    }


def topics(person: str) -> list[str]:
    """The person's most distinctive title terms."""
    counts = load("term_person").filter(pl.col("person") == person).select("term", "titles")
    return distinctive(counts, SHOWN_TOPICS)["term"].to_list()


def recent_works(person: str) -> list[Payload]:
    """The person's latest articles, conference papers and projects in the catalog."""
    parts = []
    outputs = load_optional("output_titles")
    if outputs is not None:
        parts.append(
            outputs.filter(pl.col("person") == person).select(
                titulo="title", tipo="kind", anio=pl.col("year").cast(pl.Int64)
            )
        )
    projects = load_optional("project_titles")
    if projects is not None:
        # A project counts as recent by the last year it was active.
        parts.append(
            projects.filter(pl.col("person") == person).select(
                titulo="title",
                tipo=pl.lit("Proyecto"),
                anio=pl.col("years").list.max().cast(pl.Int64),
            )
        )
    if not parts:
        return []
    works = pl.concat(parts)
    latest = works.sort(["anio", "titulo"], descending=[True, False], nulls_last=True)
    return latest.head(RECENT_WORKS).to_dicts()


def lab_link_rows(lab: str) -> pl.DataFrame:
    """What `lab` shares with each other lab (other, link, items), most first.

    Shared articles and projects are stored in both directions (A-B and B-A), so one is
    enough; a co-direction is stored once, from the thesis's lab to the co-director's, and
    also when both are the same lab, which is no link to another lab.
    """
    pairs = load("lab_pairs")
    links = pl.concat(
        [
            pairs.filter(pl.col("lab_a") == lab).select(other="lab_b", link="link", items="items"),
            pairs.filter((pl.col("lab_b") == lab) & (pl.col("link") == CO_DIRECTION)).select(
                other="lab_a", link="link", items="items"
            ),
        ]
    )
    return (
        links.filter(pl.col("other") != lab)
        .group_by("other", "link")
        .agg(pl.sum("items"))
        .sort(["items", "other", "link"], descending=[True, False, False])
    )


def most_linked_labs() -> list[Payload]:
    """The labs that share the most works with others, by kind of link and in all."""
    rows = []
    for lab in load("lab_stats")["lab"]:
        links = lab_link_rows(lab)
        by_link = dict(links.group_by("link").agg(pl.sum("items")).iter_rows())
        rows.append(
            {
                "laboratorio": lab,
                "publicaciones_compartidas": by_link.get(SHARED_OUTPUTS, 0),
                "proyectos_compartidos": by_link.get(SHARED_PROJECTS, 0),
                "codirecciones_compartidas": by_link.get(CO_DIRECTION, 0),
                "total_compartidos": int(links["items"].sum()),
                "laboratorios_distintos": links["other"].n_unique(),
            }
        )
    rows = [row for row in rows if row["total_compartidos"]]
    rows.sort(key=lambda row: (-row["total_compartidos"], row["laboratorio"]))
    return rows[:DEFAULT_LIMIT]


def lab_links(lab: str) -> Payload:
    """What `lab` shares with each other lab, by kind of link and complete lab totals."""
    shared = lab_link_rows(lab)
    totals = (
        shared.group_by("other")
        .agg(total=pl.col("items").sum().cast(pl.Int64))
        .sort(["total", "other"], descending=[True, False])
    )
    return {
        "laboratorio": lab,
        "laboratorios_vinculados": [
            {"laboratorio": other, "tipo_vinculo": link, "trabajos_compartidos": items}
            for other, link, items in shared.head(SHOWN_LAB_LINKS).iter_rows()
        ],
        "totales_por_laboratorio": [
            {"laboratorio": other, "trabajos_compartidos": int(total)}
            for other, total in totals.iter_rows()
        ],
    }


def work_rows(kind: str, person: str | None, lab: str | None) -> pl.DataFrame:
    """The works of `kind`, one row each, with the CIC people on it (`personas`: name and
    role), for `person`, for `lab` or for all of CIC. Columns: titulo, tipo, anio (null for
    theses), personas, and for OpenAlex revista, citas, doi."""
    builders: dict[str, Callable[[], pl.DataFrame]] = {
        "publicaciones": partial(output_works, None, person),
        "articulos": partial(output_works, "Artículo", person),
        "congresos": partial(output_works, "Congreso", person),
        "proyectos": project_works,
        **{name: partial(thesis_works, level) for name, level in THESIS_KINDS.items()},
        "openalex": openalex_works,
    }
    works = builders[kind]()
    names_on = pl.col("personas").list.eval(pl.element().struct.field("nombre"))
    if person is not None:
        works = works.filter(names_on.list.contains(person))
    if lab is not None:
        members = [p for p, their_lab in labs_by_person().items() if their_lab == lab]
        on_lab = names_on.list.eval(pl.element().is_in(members)).list.any()
        works = works.filter(on_lab | (pl.col("laboratorio") == lab))
    return works


def output_works(kind: str | None, person: str | None = None) -> pl.DataFrame:
    """Catalog articles and conference papers, with all their CIC people on one row.

    Two outputs with the same title, year and kind (an article and its reprint) are two, as
    on the profile page: output_titles repeats the person, so the title is listed as many
    times as `person` has it (without one, as many as anyone on it has it)."""
    outputs = load("output_titles")
    if kind is not None:
        outputs = outputs.filter(pl.col("kind") == kind)
    work = ["title", "year", "kind"]
    copies = outputs.group_by([*work, "person"], maintain_order=True).len("copias")
    most = pl.col("copias").max()
    if person is not None:
        most = pl.col("copias").filter(pl.col("person") == person).max().fill_null(1)
    grouped = copies.group_by(work, maintain_order=True).agg(
        personas=pl.struct(nombre="person"), copias=most
    )
    repeated = grouped.with_columns(copia=pl.int_ranges("copias")).explode("copia")
    return repeated.select(
        titulo="title",
        tipo="kind",
        anio=pl.col("year").cast(pl.Int64),
        personas="personas",
        laboratorio=pl.lit(None, pl.String),
    )


def project_works() -> pl.DataFrame:
    """CIC projects, dated by their last active year, with each person's role."""
    projects = load("project_titles").with_columns(
        anio=pl.col("years").list.max().cast(pl.Int64),
        role=pl.col("role").replace(ROLE_LABELS),
    )
    grouped = projects.group_by("title", "anio", maintain_order=True).agg(
        personas=pl.struct(nombre="person", rol="role").unique(maintain_order=True)
    )
    return grouped.select(
        titulo="title",
        tipo=pl.lit("Proyecto"),
        anio="anio",
        personas="personas",
        laboratorio=pl.lit(None, pl.String),
    )


def thesis_works(level: str | None) -> pl.DataFrame:
    """CIC theses (of one `level`, or all) with who directs them and who sits on the
    committee; never the student. The catalog has no year for them."""
    theses = load("thesis_titles")
    if level is not None:
        theses = theses.filter(pl.col("level") == level)
    rows = []
    for t in theses.iter_rows(named=True):
        people = [
            {"nombre": name, "rol": ROLE_LABELS[role]}
            for name, role in ((t["director_1"], ROLES[0]), (t["director_2"], ROLES[1]))
            if name
        ]
        people += [{"nombre": name, "rol": ROLE_LABELS[COMMITTEE]} for name in t["committee"] or []]
        rows.append(
            {
                # load() already removed wrapping quotes (tidy_titles); inner ones stay.
                "titulo": t["title"],
                "tipo": THESIS_KIND.get(t["level"], t["level"]),
                "anio": None,
                "personas": people,
                "laboratorio": t["lab"],
            }
        )
    schema: dict[str, pl.DataType] = {
        "titulo": pl.String(),
        "tipo": pl.String(),
        "anio": pl.Int64(),
        "personas": pl.List(pl.Struct({"nombre": pl.String(), "rol": pl.String()})),
        "laboratorio": pl.String(),
    }
    return pl.DataFrame(rows, schema=schema)


def openalex_works() -> pl.DataFrame:
    """Each linked person's most cited works in OpenAlex (up to 25 per person)."""
    works = load_optional("openalex_works")
    if works is None:
        raise ToolInputError("Los trabajos de OpenAlex no están disponibles.")
    # Dissertations are mostly students' work: hidden here as on the profile page.
    works = works.filter(~pl.col("type").is_in(HIDDEN_WORK_TYPES))
    return (
        works.group_by("title", "year", "doi", maintain_order=True)
        .agg(
            personas=pl.struct(nombre="person").unique(maintain_order=True),
            tipo=pl.col("type").first(),
            revista=pl.col("venue").first(),
            citas=pl.col("cited_by_count").max(),
        )
        .select(
            titulo="title",
            tipo=pl.col("tipo").replace(OPENALEX_TYPES),
            anio=pl.col("year").cast(pl.Int64),
            personas="personas",
            laboratorio=pl.lit(None, pl.String),
            revista="revista",
            citas=pl.col("citas").cast(pl.Int64),
            doi="doi",
        )
    )


def shown_work(row: Payload) -> Payload:
    """A work as the models see it: no empty fields."""
    shown = {key: value for key, value in row.items() if value not in (None, "", [])}
    if "tipo" in shown:
        shown["tipo"] = kind_in_words(shown["tipo"])
    return shown


def snii_cut() -> str | None:
    """The SNII list the levels come from, such as "1.º semestre de 2026"; None if the data
    does not say it."""
    snii = load_optional("snii")
    if snii is None or snii.is_empty() or "cut" not in snii.columns:
        return None
    return snii["cut"][0]


def same_work(work: str, closest: str) -> bool:
    """Whether `work` ("Tipo · título (año)") names the same work as `closest` ("Tipo · título")."""
    if work == closest:
        return True
    prefix = f"{closest} ("
    return work.startswith(prefix) and work.endswith(")") and work[len(prefix) : -1].isdigit()


def other_person_works(closest: str, related: Sequence[str]) -> list[str]:
    """Up to SHOWN_OTHER_WORKS related works for a person, skipping the closest work repeat."""
    return [kind_in_words(work) for work in related if not same_work(work, closest)][
        :SHOWN_OTHER_WORKS
    ]


def other_lab_works(
    closest: str, related: Sequence[str], related_people: Sequence[Sequence[str]]
) -> list[Payload]:
    """Up to SHOWN_OTHER_WORKS related works for a lab, skipping the closest work repeat."""
    return [
        lab_work(work, people)
        for work, people in zip(related, related_people, strict=True)
        if not same_work(work, closest)
    ][:SHOWN_OTHER_WORKS]


def lab_work(work: str, people: Sequence[str]) -> Payload:
    """A lab's work with its kind in words and the people who took part in it."""
    return {"tipo_y_titulo": kind_in_words(work), "personas_del_trabajo": list(people)}


def kind_in_words(work: str) -> str:
    """The catalog's «Congreso», alone or as «Congreso · título», said as what it is: given
    just «Congreso», the answers wrote «tiene el congreso» or called it an article."""
    kind, dot, title = work.partition(" · ")
    return (CONFERENCE_WORK if kind == "Congreso" else kind) + dot + title
