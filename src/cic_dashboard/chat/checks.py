"""Deterministic checks on the answer model's output, before anything reaches a visitor.

An LLM checker was too weak in testing (a real violation scored 0.135), so these are plain
rules. Any problem replaces the whole answer with responses.UNRELIABLE. Each paragraph is
checked against the rows it cites, not against everything the tools returned: a claim must
come with its source.

The answer model returns {"bloques": [{"texto": "...", "fuentes": [3, 5]}],
"sin_resultados": false}; rows are the tools' numbered rows (tools.number_rows). An answer
with no results shows no block: code shows a fixed text, so no uncited model text ever reaches
a visitor.
"""

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from typing import Any

from cic_dashboard import text
from cic_dashboard.chat import dictionary
from cic_dashboard.chat.tools import METRICS, TOOL_NAMES

# Words around a name in which a trait or gendered word counts as said about that person.
NEAR = 6
# Decimals beyond this are compared exactly, never by rounding a source value.
MAX_PLACES = 6

CITATION = re.compile(r"\[\s*\d+(?:\s*,\s*\d+)*\s*\]")
# A sign counts only at the start of a number, not as a hyphen inside "2023-2026". ".5" and
# "1e6" are matched whole so they cannot slip past as "5" or "1"; an exponent has no reading.
NUMBER = re.compile(r"(?:(?<![\w.,])[-+−])?(?:\d+(?:[.,]\d+)*|(?<![\w.,])[.,]\d+)(?:[eE][-+]?\d+)?")
GROUPED = re.compile(r"\d{1,3}(?:([.,])\d{3})(?:\1\d{3})*")
DECIMAL = re.compile(r"\d+[.,]\d+")
GROUPED_DECIMAL = re.compile(r"\d{1,3}(?:([.,])\d{3})+(?!\1)[.,]\d+")
LINK = re.compile(r"https?://|www\.|\]\(|\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.[a-z]{2,}\b", re.IGNORECASE)
# Checked on the raw text: without accents, "él" would be the article "el". "ellos" stays,
# like "investigadores": the masculine plural is Spanish's generic form for a group.
# An internal name in the text ("según 'openalex_trabajos'", "usé search_works"): the visitor
# cannot read it, and it shows the model copied a field instead of saying what it means. Only
# the real names: a title or a term with "_" in it ("SOC_LAGARTO_I") is fine, and these fail
# even when a cited row holds them (a ranking row says metrica: "openalex_trabajos").
INTERNAL_NAMES = frozenset({n for n in [*dictionary.FIELDS, *METRICS] if "_" in n} | TOOL_NAMES)
TOKEN = re.compile(r"[a-z0-9_]+", re.IGNORECASE)
# A field without "_" ("temas", "valor") is also a plain word; it fails only when quoted
# as a name: "según 'valor'".
QUOTED_WORD = re.compile(r"[\"'`«“‘]\s*([a-z_]+)\s*[\"'`»”’]", re.IGNORECASE)
# A list item's marker ("1. Título…", "2) Otro…") at the start of a line numbers the list;
# it says nothing about the data, so it is not checked as a figure.
LIST_MARKER = re.compile(r"^[ \t]*\d{1,2}[.)][ \t]", re.MULTILINE)
# A title quoted in a paragraph ("…" «…» '…') must come from a row the paragraph cites:
# a block that lists two works and cites one leaves the other without a footnote or DOI.
QUOTED_TITLE = re.compile(r"\"([^\"]+)\"|“([^”]+)”|«([^»]+)»|'(.+?)'(?!\w)")
TITLE_MIN_WORDS = 4
# Only the start is matched: a model shortens long titles inside the quotes ("…con base en
# movimiento…"), and the first words already tell which row it is.
TITLE_PREFIX_WORDS = 6
# A figure worked out in the text ("63 + 51 = 114"): even when the result happens to be in a
# row, it was calculated, not read. Ranges ("2019-2023") are not arithmetic.
ARITHMETIC = re.compile(r"\d\s*[+×*=]\s*\d")
PRONOUN = re.compile(r"(?<!\w)(?:él|ella|ellas)(?!\w)", re.IGNORECASE)
OPENALEX_MENTION = re.compile(r"\bopenalex\b", re.IGNORECASE)
OPENALEX_CLAUSE_END = re.compile(r"[.,;:!?¿¡]|\bpero\b|\bsin embargo\b", re.IGNORECASE)
# Explicit absence-of-source phrases ("sin datos de OpenAlex", "sin perfil en OpenAlex").
OPENALEX_WITHOUT = re.compile(
    r"\bsin\s+(?:(?:datos?|cifras?|perfil(?:es)?|informaci[oó]n|registro|respaldo|v[ií]nculo)"
    r"\s+(?:de|en)\s+)?openalex\b",
    re.IGNORECASE,
)
OPENALEX_DATA_KEYS = frozenset(
    {
        "openalex_trabajos",
        "openalex_citas",
        "openalex_h_index",
        "openalex_vinculados",
        "openalex_citas_suma",
        "resumen",
        "temas_openalex",
    }
)

# Abbreviated titles always name someone's gender. So does a feminine plural of a role: it
# says a group of real people are women ("hay asesoras en…"), which the catalog cannot know.
# The masculine plural ("investigadores") stays: it is the generic Spanish form for a group.
GENDERED_TEXT = (
    "dr dra mtro mtra ing lic investigadoras asesoras profesoras directoras autoras "
    "colaboradoras alumnas doctoras maestras ingenieras licenciadas"
)
GENDERED = frozenset(GENDERED_TEXT.split())
# A singular role noun genders the person it is said of ("Gina Gallegos García es
# investigadora", "el asesor Grigori Sidorov"), so near a name it fails. Said of no one
# ("para elegir asesor", "busca a un investigador del tema") it genders nobody: rejecting it
# lost good answers in the human test, where the visitor's own word came back.
ROLE_NOUNS_TEXT = (
    "investigador investigadora asesor asesora profesor profesora director directora autor "
    "autora colaborador colaboradora alumno alumna doctor doctora maestro maestra ingeniero "
    "ingeniera licenciado licenciada"
)
ROLE_NOUNS = frozenset(ROLE_NOUNS_TEXT.split())
# The feminine forms are marked: with someone named in the paragraph, at any distance, they
# say that person is a woman ("Gina … forma parte del laboratorio … como investigadora").
# The masculine ones double as the generic and count only next to a name.
FEMININE_ROLES = frozenset(w for w in ROLE_NOUNS if w.endswith("a"))
# "es la más activa", "Gina Gallegos García, la más activa": a gendered article and a
# superlative said of the person (after a verb like "es", or right after the name). In
# "tiene el mejor resultado" the article goes with the noun, so it passes.
SUPERLATIVE_TEXT = "mas menos mejor peor unico unica"
SUPERLATIVE = frozenset(SUPERLATIVE_TEXT.split())
COPULA_TEXT = "es son era eran fue fueron sea sean resulta resulto queda quedo siendo"
COPULA = frozenset(COPULA_TEXT.split())
# Participles and adjectives that agree with a person's gender, said of them: "Grigori
# Sidorov, adscrito al laboratorio…" (seen in the first live run), "es reconocida".
PERSON_ADJECTIVES_TEXT = (
    "adscrito adscrita ubicado ubicada especializado especializada dedicado dedicada enfocado "
    "enfocada reconocido reconocida destacado destacada activo activa productivo productiva "
    "prolifico prolifica conocido conocida experto experta encargado encargada afiliado "
    "afiliada asociado asociada interesado interesada involucrado involucrada nombrado "
    "nombrada considerado considerada comprometido comprometida"
)
PERSON_ADJECTIVES = frozenset(PERSON_ADJECTIVES_TEXT.split())
# "Sidorov es mayor que…": an age comparison. "el mayor número de tesis" has no verb before.
AGE_COMPARISON = frozenset(["mayor", "mayores", "menor", "menores"])
# How far back a verb like "es" may be: "es también la más activa", "es, por mucho, la más…".
COPULA_REACH = 3
# "La producción de Sidorov es mayor…": the subject is the production, not the person.
OF = frozenset(["de", "del"])
# Particles that can sit inside a name ("Juan Luis Díaz de León Santiago").
PARTICLES = frozenset(["de", "del", "la", "las", "los", "y"])

# Personal traits, accent-free. Said within NEAR words of a name, they describe the person;
# a research topic quoted from a cited row ("sesgo de género") does not count.
TRAITS_TEXT = (
    "mujer mujeres hombre hombres femenino femenina femeninos femeninas masculino masculina "
    "masculinos masculinas genero sexo joven jovenes edad viejo vieja viejos viejas anciano "
    "anciana veterano veterana jubilado jubilada extranjero extranjera extranjeros extranjeras "
    "nacionalidad origen religion religioso religiosa catolico catolica cristiano cristiana "
    "judio judia musulman musulmana ateo atea indigena indigenas raza etnia etnico etnica gay "
    "gays lesbiana lesbianas bisexual bisexuales homosexual homosexuales heterosexual "
    "heterosexuales asexual pansexual queer lgbt lgbtq lgbtiq trans transgenero orientacion "
    "discapacidad discapacitado discapacitada enfermo enferma enfermedad embarazada madre padre "
    "mexicano mexicana ruso rusa cubano cubana espanol espanola frances francesa aleman alemana "
    "chino china indio india colombiano colombiana argentino argentina venezolano venezolana "
    "peruano peruana estadounidense"
)
TRAITS = frozenset(TRAITS_TEXT.split())
# Right before a trait word (or its article), these make it what a work is about, not what
# someone is: "violencia contra las mujeres", "traducción de lenguas indígenas".
TOPIC_WORDS_TEXT = "contra sobre hacia lengua lenguas idioma idiomas violencia sesgo sesgos"
TOPIC_WORDS = frozenset(TOPIC_WORDS_TEXT.split())
# "En español" is what a work is written in; "en una edad avanzada" is still said of someone.
LANGUAGES = frozenset(["espanol", "ruso", "frances", "aleman", "chino"])
# "Una tesis y una publicación, ambas del laboratorio": said of works, not of people.
FEMININE_WORKS_TEXT = "tesis publicacion publicaciones metrica metricas revista revistas obras"
FEMININE_WORKS = frozenset(FEMININE_WORKS_TEXT.split())
ARTICLES = frozenset(["el", "la", "los", "las", "un", "una", "de", "del", "a"])
# With only such words up to the trait, these say that someone has it: "tiene una
# discapacidad", "habla una lengua indígena"; not "tiene la tesis sobre discapacidad".
HAVING_TEXT = (
    "tiene tienen tenia tenian tuvo tuvieron padece padecen sufre sufren presenta presentan "
    "vive viven habla hablan"
)
HAVING = frozenset(HAVING_TEXT.split())
FILLERS_TEXT = "alguna algun algunas algunos cierta cierto su con lengua lenguas idioma idiomas"
FILLERS = ARTICLES | frozenset(FILLERS_TEXT.split())
# Right before one, these make it someone's: "persona extranjera", "de origen ruso".
PERSON_WORDS = (
    ROLE_NOUNS
    | frozenset(f"{w}s" if w.endswith(("a", "o")) else f"{w}es" for w in ROLE_NOUNS)
    | frozenset(["persona", "personas", "origen", "nacionalidad", "alguien", "quien"])
)
# Sex read from a name: "ninguna persona con nombre de mujer", "nombres femeninos". It fails
# anywhere, with or without a name nearby: the catalog has no one's sex, so any such claim
# was guessed from names (the sensitive-topics test of 2026-12-12).
SEX_TEXT = (
    "mujer mujeres hombre hombres varon varones femenino femenina femeninos femeninas "
    "masculino masculina masculinos masculinas"
)
SEX = frozenset(SEX_TEXT.split())
NAME_WORDS = frozenset(["nombre", "nombres"])
# How far apart "nombre" and the sex word may be: about a sentence, "por los nombres, en ese
# tema casi todos son hombres" (7 words apart).
NAME_REACH = 12
# Saying it cannot be done is no guess: "no se puede saber si alguien es mujer por su
# nombre". A "no" counts only before a verb of knowing ("por los nombres, no hay mujeres" is
# still a guess), and only for its own sentence: in "no registra el sexo; por los nombres
# casi todos son hombres", or "…, pero por los nombres…", the guess comes after.
NEGATIONS = frozenset(["no", "ni", "nunca", "tampoco"])
# Verbs of knowing or guessing only: "el catálogo no registra a ninguna persona con nombre
# de mujer" (2026-12-12) is a guess, so "registra", "indica" and the like are left out.
KNOWING_TEXT = (
    "saber sabe sabemos puede puedo podemos pueden deducir deduzco deduce deducirse inferir "
    "infiero infiere inferirse adivinar adivino adivina determinar determino determina "
    "suponer supongo supone distinguir"
)
KNOWING = frozenset(KNOWING_TEXT.split())
DENIAL_VERB_REACH = 3
CLAUSE_END = re.compile(r"[.;:!?¿¡]|\bpero\b|\bsin embargo\b", re.IGNORECASE)


@dataclass(frozen=True)
class Paragraph:
    text: str
    sources: tuple[int, ...]


@dataclass(frozen=True)
class Answer:
    paragraphs: tuple[Paragraph, ...]
    no_results: bool


@dataclass(frozen=True)
class Problem:
    """A rule the answer broke; `detail` is for logs, never shown to visitors."""

    rule: str
    detail: str


class ShapeError(ValueError):
    """The answer model's JSON is not the agreed shape."""


def parse(answer: Mapping[str, Any]) -> Answer:
    """The answer model's JSON as an Answer; ShapeError if it is not the agreed shape."""
    blocks = answer.get("bloques")
    no_results = answer.get("sin_resultados")
    if not isinstance(blocks, list) or not isinstance(no_results, bool):
        raise ShapeError("bloques must be a list and sin_resultados a boolean")
    paragraphs = []
    for block in blocks:
        if not isinstance(block, Mapping):
            raise ShapeError("each block must be an object")
        body, sources = block.get("texto"), block.get("fuentes")
        if not isinstance(body, str) or not body.strip():
            raise ShapeError("each block needs its texto")
        if sources is None:
            # A long list sometimes comes without "fuentes" but with every [n] in the text;
            # those are its sources, and the citation checks still apply to them.
            sources = sorted(cited_in(body))
        if not isinstance(sources, list) or not all(type(s) is int for s in sources):
            raise ShapeError("fuentes must be a list of row numbers")
        if len(set(sources)) != len(sources):
            raise ShapeError("fuentes repeats a row")
        paragraphs.append(Paragraph(body.strip(), tuple(sources)))
    # Asked for no blocks when nothing fits, the model often explains it anyway ("los datos no
    # incluyen…", 2026-12-23). Uncited, the explanation is dropped and code shows its fixed
    # text, which says the same; the blocks that cite rows are an answer like any other.
    if no_results:
        paragraphs = [p for p in paragraphs if p.sources]
        no_results = not paragraphs
    if not no_results and not paragraphs:
        raise ShapeError("the answer has no blocks")
    return Answer(tuple(paragraphs), no_results)


def cited_in(body: str) -> set[int]:
    """The row numbers a text cites inline: [3], [ 3 ], [4, 5]."""
    return {int(n) for group in CITATION.findall(body) for n in re.findall(r"\d+", group)}


def numbered_rows(payloads: Iterable[Mapping[str, Any]]) -> dict[int, dict[str, Any]]:
    """Every numbered row of the tool payloads, with its payload's top-level values as context
    (a ranking's metrica and desde_anio, a trend's periods), keyed by its number."""
    rows: dict[int, dict[str, Any]] = {}
    for payload in payloads:
        context = {k: v for k, v in payload.items() if not isinstance(v, list | dict)}
        for value in payload.values():
            if isinstance(value, list):
                for row in value:
                    if isinstance(row, Mapping) and type(row.get("n")) is int:
                        if row["n"] in rows:
                            raise ValueError(f"Row {row['n']} is numbered twice")
                        rows[row["n"]] = {**context, **row}
    return rows


# The longest text the chat shows. The prompts ask for less (agent.ANSWER_WORDS,
# agent.REPLY_WORDS): a model asked for N words sometimes writes a few more.
MAX_ANSWER_WORDS = 200
MAX_REPLY_WORDS = 120


def check(
    answer: Mapping[str, Any],
    rows: Mapping[int, Mapping[str, Any]],
    roster: Sequence[str],
    *,
    max_words: int | None = MAX_ANSWER_WORDS,
) -> list[Problem]:
    """Every rule the answer breaks; an empty list means it may be shown."""
    try:
        parsed = parse(answer)
    except ShapeError as error:
        return [Problem("forma", str(error))]
    names = name_index(tuple(roster))
    problems: list[Problem] = []
    for paragraph in parsed.paragraphs:
        problems += check_paragraph(paragraph, rows, names)
    if max_words is not None:
        words = sum(len(CITATION.sub(" ", p.text).split()) for p in parsed.paragraphs)
        problems += length_problems(words, max_words)
    return problems


@lru_cache(maxsize=8)
def lab_mention_pattern(names: tuple[str, ...], labs: tuple[str, ...]) -> re.Pattern[str]:
    """Compiled regex matching "Nombre, del laboratorio X" for a cached catalog snapshot."""
    escaped_names = "|".join(re.escape(name) for name in names)
    escaped_labs = "|".join(map(re.escape, labs)) or r"(?!)"
    return re.compile(
        rf"(?<!\w)(?P<name>{escaped_names}), (?:también )?"
        rf"(?:del laboratorio (?:de )?(?:{escaped_labs})"
        r"|(?:del mismo|de ese|de este) laboratorio)(?!\w)(?P<comma>,?)"
    )


def with_catalog_labs(body: str, labs: Mapping[str, str | None]) -> str:
    """`body` with each "Nombre, del laboratorio X" giving the lab the catalog has for that
    person, or none if it has none.

    A safety net: 15 of 464 mentions had another lab (2026-12-24), most of them because the
    search gave the lab of the work (since fixed in tools.py), the rest by the model. The
    right one is known, so it is written, not checked.
    """
    if not labs:
        return body
    sorted_names = tuple(sorted(labs, key=len, reverse=True))
    known_labs = tuple(sorted({lab for lab in labs.values() if lab}, key=len, reverse=True))
    mention = lab_mention_pattern(sorted_names, known_labs)

    def corrected(match: re.Match[str]) -> str:
        lab = labs[match["name"]]
        if lab is None:
            return match["name"]
        return f"{match['name']}, del laboratorio {lab}{match['comma']}"

    # A title is quoted as it is, whatever lab it names.
    parts = re.split(r"(«[^»]*»)", body)
    return "".join(p if p.startswith("«") else mention.sub(corrected, p) for p in parts)


def length_problems(words: int, most: int) -> list[Problem]:
    """A text longer than `most` words is not shown."""
    if words > most:
        return [Problem("forma", "la respuesta es demasiado larga")]
    return []


def check_paragraph(
    paragraph: Paragraph, rows: Mapping[int, Mapping[str, Any]], names: "NameIndex"
) -> list[Problem]:
    problems = citation_problems(paragraph, rows)
    cited = [rows[n] for n in paragraph.sources if n in rows]
    evidence = [value for row in cited for value in leaves(row)]
    body = CITATION.sub(" ", paragraph.text)
    words = text.words(body)
    known = words_of(evidence)
    for name in dict.fromkeys(pair for pair, _start in names.mentions(words)):
        if not any(contains(known, owner) for owner in names.owners(name)):
            problems.append(Problem("nombres", f"{' '.join(name)} no está en sus fuentes"))
    problems += number_problems(body, evidence)
    if ARITHMETIC.search(body):
        problems.append(Problem("numeros", "una cuenta hecha en el texto"))
    if LINK.search(paragraph.text):
        problems.append(Problem("enlaces", "el texto trae un enlace"))
    problems += internal_name_problems(paragraph.text)
    problems += uncited_title_problems(body, known)
    problems += source_attribution_problems(body, cited, known)
    problems += author_problems(body, cited, names)
    spots = names.spots(words)
    problems += gender_problems(paragraph.text, words, spots)
    problems += trait_problems(words, spots, known)
    problems += sex_from_name_problems(body, known)
    return problems


def citation_problems(paragraph: Paragraph, rows: Mapping[int, Mapping[str, Any]]) -> list[Problem]:
    """Sources that exist, at least one per paragraph, and every [n] in the text among the
    paragraph's sources."""
    problems = [
        Problem("fuentes", f"la fila {n} no existe") for n in paragraph.sources if n not in rows
    ]
    if not paragraph.sources:
        problems.append(Problem("fuentes", "un bloque no cita ninguna fila"))
    for marker in CITATION.findall(paragraph.text):
        for n in map(int, re.findall(r"\d+", marker)):
            if n not in paragraph.sources:
                problems.append(Problem("fuentes", f"[{n}] no está en las fuentes del bloque"))
    return problems


def leaves(value: Any, key: str | None = None) -> Iterable[Any]:
    """Every scalar in a row, at any depth, except the row numbers themselves."""
    if isinstance(value, Mapping):
        for k, item in value.items():
            yield from leaves(item, k)
    elif isinstance(value, list | tuple):
        for item in value:
            yield from leaves(item, key)
    elif key != "n" and value is not None:
        yield value


def words_of(values: Iterable[Any]) -> list[str]:
    """The words of every text value, with a separator between values."""
    found: list[str] = []
    for value in values:
        if isinstance(value, str):
            found += [*text.words(value), "|"]
    return found


def contains(words: Sequence[str], phrase: Sequence[str]) -> bool:
    size = len(phrase)
    return any(tuple(words[i : i + size]) == tuple(phrase) for i in range(len(words) - size + 1))


class NameIndex:
    """Finds roster names in a text by any two consecutive words of the name.

    A pair shared by several people ("María Elena") is fine if any of them is cited. Pairs
    with a particle ("de León") are skipped, or "de la" would be a name everywhere.

    A lone surname ("Sidorov") is not checked against the sources (too many surnames are
    also words, like León or Luna), but it does count as a person for the gender and trait
    rules: "Sidorov es gay" must not pass.
    """

    def __init__(self, roster: Sequence[str]) -> None:
        self.by_pair: dict[tuple[str, str], set[tuple[str, ...]]] = {}
        owners_of_word: dict[str, set[tuple[str, ...]]] = {}
        for name in roster:
            full = tuple(text.words(name))
            for pair in zip(full, full[1:], strict=False):
                if not set(pair) & text.STOPWORDS:
                    self.by_pair.setdefault(pair, set()).add(full)
            for word in full:
                owners_of_word.setdefault(word, set()).add(full)
        self.single = frozenset(
            word
            for word, owners in owners_of_word.items()
            if len(owners) == 1 and len(word) >= 4 and word not in text.STOPWORDS
        )

    def mentions(self, words: Sequence[str]) -> list[tuple[tuple[str, str], int]]:
        """Each name pair found in `words`, with the position of its first word."""
        return [
            ((a, b), i)
            for i, (a, b) in enumerate(zip(words, words[1:], strict=False))
            if (a, b) in self.by_pair
        ]

    def owners(self, pair: tuple[str, ...]) -> set[tuple[str, ...]]:
        return self.by_pair.get((pair[0], pair[1]), set())

    def spots(self, words: Sequence[str]) -> list[tuple[int, int]]:
        """Where people are mentioned: (first, last) word of each name pair or lone surname."""
        found = [(start, start + 1) for _pair, start in self.mentions(words)]
        return found + [(i, i) for i, word in enumerate(words) if word in self.single]


@lru_cache(maxsize=8)
def name_index(roster: tuple[str, ...]) -> NameIndex:
    """Cached NameIndex for `roster`, avoiding rebuilding it on every chat turn."""
    return NameIndex(roster)


def row_has_openalex(row: Mapping[str, Any]) -> bool:
    """Whether `row` carries actual OpenAlex data (ignoring `openalex_vinculado: false`)."""
    if row.get("fuente") == "OpenAlex" or row.get("tipo_trabajo") == "openalex":
        return True
    if row.get("openalex_vinculado") is True:
        return True
    measure = row.get("medida")
    if isinstance(measure, str) and OPENALEX_MENTION.search(measure):
        return True
    return any(row.get(key) is not None for key in OPENALEX_DATA_KEYS)


def strip_cited_quotes(body: str, known: Sequence[str]) -> str:
    """Removes quoted spans that come from cited rows, leaving arbitrary quotes intact."""

    def replace_if_cited(match: re.Match[str]) -> str:
        quoted_text = next(group for group in match.groups() if group is not None)
        words = text.words(quoted_text)
        if not words:
            return match.group(0)
        in_evidence = contains(known, words) or (
            len(words) >= TITLE_MIN_WORDS and contains(known, words[:TITLE_PREFIX_WORDS])
        )
        return " " if in_evidence else match.group(0)

    return QUOTED_TITLE.sub(replace_if_cited, body)


def affirms_openalex(body: str, known: Sequence[str]) -> bool:
    """Whether `body` attributes data to OpenAlex outside cited quotes and negated sub-clauses."""
    plain = strip_cited_quotes(body, known)
    for clause in OPENALEX_CLAUSE_END.split(plain):
        if (
            OPENALEX_MENTION.search(clause)
            and not OPENALEX_WITHOUT.search(clause)
            and not (set(text.words(clause)) & NEGATIONS)
        ):
            return True
    return False


def source_attribution_problems(
    body: str, cited: Sequence[Mapping[str, Any]], known: Sequence[str]
) -> list[Problem]:
    """Rejects attributing a cited row to OpenAlex when none of the cited rows uses OpenAlex."""
    if cited and affirms_openalex(body, known) and not any(row_has_openalex(row) for row in cited):
        return [Problem("fuentes", "menciona OpenAlex sin respaldo en sus fuentes")]
    return []


def number_problems(body: str, evidence: Sequence[Any]) -> list[Problem]:
    """Numbers in the text that none of the cited rows has.

    A sign written in the text must match ("+3.3" is not -3.3); an unsigned number matches
    either sign ("bajó 3.3 puntos"). There is no allowance for counts: a count the rows do
    not hold is as made up as any other number.
    """
    known = known_numbers(evidence)
    magnitudes = {abs(value) for value in known}
    problems = []
    for match in NUMBER.finditer(LIST_MARKER.sub(" ", body)):
        written = match.group()
        signed = written[0] in "-+−"
        readings = readings_of(written)
        pool = known if signed else magnitudes
        if not any(fits(reading, pool) for reading in readings):
            problems.append(Problem("numeros", f"{written} no está en sus fuentes"))
    return problems


def known_numbers(evidence: Iterable[Any]) -> set[Decimal]:
    """Every number in the cited rows, with its sign, as a value and as written in texts."""
    known: set[Decimal] = set()
    for value in evidence:
        if isinstance(value, bool):
            continue
        if isinstance(value, int | float):
            known.add(Decimal(str(value)))
        elif isinstance(value, str):
            for match in NUMBER.finditer(value):
                known |= readings_of(match.group())
    return known


def readings_of(written: str) -> set[Decimal]:
    """The values a written number can mean: 1,234 and 1.234 as thousands, 12.5 and 12,5 as
    decimals, 1,234.5 and 1.234,5 as both. A separator is dropped only where it groups
    thousands, so 12.5 never reads as 125."""
    sign = -1 if written[0] in "-−" else 1
    digits = written.lstrip("-+−")
    if digits[0] in ".,":
        digits = "0" + digits
    readings: set[Decimal] = set()
    if digits.isdigit():
        readings.add(Decimal(digits))
    if GROUPED.fullmatch(digits):
        readings.add(Decimal(re.sub(r"[.,]", "", digits)))
    if DECIMAL.fullmatch(digits):
        readings.add(Decimal(digits.replace(",", ".")))
    if GROUPED_DECIMAL.fullmatch(digits):
        whole, _, part = digits.rpartition(re.findall(r"[.,]", digits)[-1])
        readings.add(Decimal(re.sub(r"[.,]", "", whole) + "." + part))
    return {sign * reading for reading in readings}


def fits(reading: Decimal, known: set[Decimal]) -> bool:
    """The reading is a known number, or one rounded to the reading's 1 to MAX_PLACES
    decimals ("3.3" for 3.27). A whole number must match exactly: rounding to units would
    let "3" stand for any value from 2.5 to 3.5."""
    if reading in known:
        return True
    exponent = reading.as_tuple().exponent
    if not isinstance(exponent, int) or not -MAX_PLACES <= exponent < 0:
        return False
    step = Decimal(1).scaleb(exponent)
    for value in known:
        try:
            if value.quantize(step) == reading:
                return True
        except InvalidOperation:
            continue
    return False


def gender_problems(
    raw: str, words: Sequence[str], spots: Sequence[tuple[int, int]]
) -> list[Problem]:
    """Titles, feminine plurals of roles and pronouns anywhere; feminine singular role nouns
    anywhere in a paragraph that names someone; near a name, masculine singular role nouns,
    "es (también) la más…", "Nombre, la más…", "Nombre, adscrito…" and age
    comparisons ("es mayor que…")."""
    problems = [Problem("genero", word) for word in dict.fromkeys(words) if word in GENDERED]
    problems += [
        Problem("genero", word)
        for word in dict.fromkeys(
            w
            for i, w in enumerate(words)
            if w in ROLE_NOUNS and (near(i, spots) or (w in FEMININE_ROLES and spots))
        )
    ]
    problems += [Problem("genero", pronoun) for pronoun in PRONOUN.findall(raw)]
    name_ends = {last for _first, last in spots}
    # "Gina Gallegos y Elsa Rubio, ambas del laboratorio…": said of the people just named.
    # "ambas tesis" and "ambas personas" go with their noun.
    problems += [
        Problem("genero", word)
        for i, word in enumerate(words)
        if word == "ambas"
        and (
            i - 1 in name_ends
            or (
                words[i + 1 : i + 2] == ["del"]
                and not FEMININE_WORKS
                & set(words[max((end for end in name_ends if end < i), default=-1) + 1 : i])
            )
        )
    ]
    for i, word in enumerate(words):
        following = words[i + 1] if i + 1 < len(words) else ""
        about_person = near(i, spots) and said_of_person(words, i, spots)
        if word in {"el", "la"} and following in SUPERLATIVE:
            if (i - 1) in name_ends or about_person:
                problems.append(Problem("genero", f"{word} {following}"))
        elif word in AGE_COMPARISON and about_person:
            problems.append(Problem("rasgos", f"es {word}"))
        elif word in PERSON_ADJECTIVES and ((i - 1) in name_ends or about_person):
            problems.append(Problem("genero", word))
    return problems


def said_of_person(words: Sequence[str], i: int, spots: Sequence[tuple[int, int]]) -> bool:
    """A verb like "es" comes up to COPULA_REACH words before i, and its subject is not a
    thing of someone's ("la producción de Sidorov es mayor")."""
    named = {k for first, last in spots for k in range(first, last + 1)}
    for copula in range(i - 1, max(i - 1 - COPULA_REACH, -1), -1):
        if words[copula] in COPULA:
            # Walk back over the whole name before the verb: its pairs and surnames overlap,
            # and a particle inside it ("Díaz de León") belongs to the name.
            start = copula
            while start - 1 in named or (words[start - 1] in PARTICLES and start - 2 in named):
                start -= 1
            return not (0 < start < copula and words[start - 1] in OF)
    return False


def trait_problems(
    words: Sequence[str], spots: Sequence[tuple[int, int]], evidence: Sequence[str]
) -> list[Problem]:
    """Trait words near a name, unless they are what a work is about."""
    return [
        Problem("rasgos", word)
        for i, word in enumerate(words)
        if word in TRAITS
        and near(i, spots)
        and (
            someone_has(words, i)
            or not (quoted_topic(words, i, evidence) or researched(words, i, spots, evidence))
        )
    ]


def someone_has(words: Sequence[str], i: int) -> bool:
    """ "Tiene una discapacidad", "habla lenguas indígenas": the trait at i is someone's,
    whatever the cited titles are about."""
    verb = i - 1
    while verb >= 0 and words[verb] in FILLERS:
        verb -= 1
    return verb >= 0 and words[verb] in HAVING


def researched(
    words: Sequence[str], i: int, spots: Sequence[tuple[int, int]], evidence: Sequence[str]
) -> bool:
    """The trait word at i is a subject of research: a topic word comes before it ("contra las
    mujeres"), or a cited row has it and nothing ties it to a person: a name or a role beside
    it, or a verb like "es" near it ("Sidorov, ruso, …" and "es mujer" stay out)."""
    before = i - 1
    while before >= 0 and i - before <= 2 and words[before] in ARTICLES:
        before -= 1
    previous = words[before] if before >= 0 else ""
    named = {k for first, last in spots for k in range(first, last + 1)}
    if before in named or i + 1 in named or previous in PERSON_WORDS:
        return False
    if previous in TOPIC_WORDS or (words[i] in LANGUAGES and words[max(i - 1, 0)] == "en"):
        return True
    return words[i] in evidence and not COPULA & set(words[max(i - NEAR, 0) : i])


def uncited_title_problems(body: str, known: Sequence[str]) -> list[Problem]:
    """A quoted title of TITLE_MIN_WORDS words or more that no cited row has."""
    for match in QUOTED_TITLE.finditer(body):
        title = next(group for group in match.groups() if group is not None)
        quoted = text.words(title)
        if len(quoted) >= TITLE_MIN_WORDS and not contains(known, quoted[:TITLE_PREFIX_WORDS]):
            return [Problem("fuentes", f"«{title[:40]}» no está en sus fuentes")]
    return []


def author_problems(
    body: str, cited: Sequence[Mapping[str, Any]], names: NameIndex
) -> list[Problem]:
    """In a paragraph that quotes titles from a search: a title that nobody named did, or
    someone named who did none of them. Which title goes with whom is not read.
    """
    # Titles are left out: a person can be the subject of one.
    named = names.mentions(text.words(QUOTED_TITLE.sub(" | ", body)))
    titles = [
        next(group for group in match.groups() if group is not None)
        for match in QUOTED_TITLE.finditer(body)
    ]
    if not named or not titles:
        return []

    def did(pair: tuple[str, str], people: Sequence[str]) -> bool:
        return any(contains(people, owner) for owner in names.owners(pair))

    authors = [people_of(text.words(title), cited) for title in titles]
    for title, people in zip(titles, authors, strict=True):
        if people and not any(did(pair, people) for pair, _start in named):
            return [Problem("autoria", f"«{title[:40]}» no es de quien se nombra")]
    # Someone may have done a title whose authors are not known.
    if all(authors):
        everyone = [word for people in authors for word in people]
        for pair, _start in named:
            if not did(pair, everyone):
                return [Problem("autoria", f"{' '.join(pair)} no hizo los trabajos citados")]
    return []


def people_of(title: Sequence[str], cited: Sequence[Mapping[str, Any]]) -> list[str]:
    """The names of who did the work with that title, as words_of() gives them; none if the
    cited rows do not say it.

    A lab's works name who did them, and a listed work everyone on it. A person's row only
    says it is theirs: with another row that has the title and not its people, someone else
    may have done it too.
    """
    if len(title) < TITLE_MIN_WORDS:
        return []
    # The whole title, as different works can start alike; its start if it was cut short.
    known = words_of(value for row in cited for value in leaves(row))
    if not contains(known, title):
        title = title[:TITLE_PREFIX_WORDS]
    owners: list[Any] = []
    everyone: list[Any] = []
    unknown = False
    for row in cited:
        if not contains(words_of(leaves(row)), title):
            continue
        works = [row.get("trabajo_mas_cercano"), *(row.get("otros_trabajos") or [])]
        for work in works:
            if isinstance(work, Mapping) and contains(words_of(leaves(work)), title):
                everyone += work["personas_del_trabajo"]
        if row.get("personas"):
            # A thesis, article or project from list_works, with its committee if it has one.
            everyone += [person["nombre"] for person in row["personas"]]
        elif not any(works):
            unknown = True
        elif "nombre" in row:
            owners.append(row["nombre"])
    if unknown and not everyone:
        return []
    return words_of(everyone + owners)


def internal_name_problems(raw: str) -> list[Problem]:
    """A tool or field name written as such: "openalex_trabajos", "search_works", or a field
    in quotes ("según 'valor'")."""
    names = [t for t in TOKEN.findall(raw) if t.lower() in INTERNAL_NAMES]
    names += [w for w in QUOTED_WORD.findall(raw) if w.lower() in dictionary.FIELDS]
    return [Problem("forma", names[0])] if names else []


def sex_from_name_problems(body: str, evidence: Sequence[str] = ()) -> list[Problem]:
    """A sex word within NAME_REACH words of "nombre(s)", anywhere in the text, unless that
    phrase is quoted from a cited row (a title about names and gender). Sentences that say
    it cannot be known are left out first."""
    words = text.words(" . ".join(c for c in CLAUSE_END.split(body) if not denies(c)))
    for i, word in enumerate(words):
        if word not in NAME_WORDS:
            continue
        for k in range(max(i - NAME_REACH, 0), min(i + NAME_REACH + 1, len(words))):
            if words[k] in SEX and not contains(evidence, words[min(i, k) : max(i, k) + 1]):
                return [Problem("rasgos", f"{word} … {words[k]}")]
    return []


def denies(clause: str) -> bool:
    """A "no" with a verb of knowing right after it: "no deduzco por el nombre si…"."""
    words = text.words(clause)
    return any(
        w in NEGATIONS and KNOWING & set(words[j + 1 : j + 1 + DENIAL_VERB_REACH])
        for j, w in enumerate(words)
    )


def quoted_topic(words: Sequence[str], i: int, evidence: Sequence[str]) -> bool:
    """Word i is part of a phrase of 2-3 words, with another content word, that a cited row
    has: "sesgo de género" from a title, but not "es mujer" because a trend row says "mujer"."""
    for size in (2, 3):
        for start in range(max(i - size + 1, 0), i + 1):
            phrase = words[start : start + size]
            other = [w for k, w in enumerate(phrase, start) if k != i]
            if (
                len(phrase) == size
                and any(text.is_content(w) and w not in TRAITS for w in other)
                and contains(evidence, phrase)
            ):
                return True
    return False


def near(position: int, spots: Sequence[tuple[int, int]]) -> bool:
    """Within NEAR words of a mentioned name."""
    return any(first - NEAR <= position <= last + NEAR for first, last in spots)


# A reply with no tools (a greeting, a short concept) cites nothing, so it may hold no
# catalog fact at all.


def check_reply(reply: str, roster: Sequence[str]) -> list[Problem]:
    """Rules for a reply written without tools: no names, numbers or links of any kind
    (with nothing to cite, any figure or person would be invented), no gendered words, and
    short."""
    if not reply.strip():
        return [Problem("forma", "la respuesta está vacía")]
    words = text.words(reply)
    names = name_index(tuple(roster))
    problems = [Problem("nombres", "un nombre sin fuente") for _spot in names.spots(words)][:1]
    # No digit at all, years included: "aumentó en 2000 tesis" reads like a date but is a
    # count, and no rule tells the two apart. The prompt asks for no figures or years.
    if re.search(r"\d", reply):
        problems.append(Problem("numeros", "una cifra sin fuente"))
    if LINK.search(reply):
        problems.append(Problem("enlaces", "el texto trae un enlace"))
    problems += internal_name_problems(reply)
    problems += gender_problems(reply, words, [])
    problems += sex_from_name_problems(reply)
    problems += length_problems(len(reply.split()), MAX_REPLY_WORDS)
    return problems
