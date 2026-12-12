"""Deterministic checks on the answer model's output, before anything reaches a visitor.

An LLM checker was too weak in testing (a real violation scored 0.135), so these are plain
rules. Any problem replaces the whole answer with responses.UNRELIABLE. Each paragraph is
checked against the rows it cites, not against everything the tools returned: a claim must
come with its source.

The answer model returns {"bloques": [{"texto": "...", "fuentes": [3, 5]}],
"sin_resultados": false}; rows are the tools' numbered rows (tools.number_rows).
"""

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

from cic_dashboard import text

# Words around a name in which a trait or gendered word counts as said about that person.
NEAR = 6

CITATION = re.compile(r"\[\s*\d+(?:\s*,\s*\d+)*\s*\]")
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
THOUSANDS = re.compile(r"\d{1,3}(?:([.,])\d{3})(?:\1\d{3})*")
LINK = re.compile(
    r"https?://|www\.|\]\(|\b[\w-]+\.(?:com|org|net|edu|gob|mx|io|ai|dev)\b", re.IGNORECASE
)
# Checked on the raw text: without accents, "él" would be the article "el".
PRONOUN = re.compile(r"(?<!\w)(?:él|ella|ellas)(?!\w)", re.IGNORECASE)

# Titles and singular role nouns say a person's gender; so do feminine plurals of roles.
# The masculine plural ("investigadores") stays: it is the generic Spanish form for a group.
GENDERED_TEXT = (
    "dr dra doctor doctora mtro mtra maestro maestra ing ingeniero ingeniera lic licenciado "
    "licenciada investigador investigadora investigadoras asesor asesora asesoras profesor "
    "profesora profesoras director directora directoras autor autora autoras colaborador "
    "colaboradora colaboradoras alumno alumna alumnas"
)
GENDERED = frozenset(GENDERED_TEXT.split())
# "la más activa", "el único": a gendered article before a superlative, next to a name.
# ("el mayor número de tesis" is about the number, so mayor and menor are left out.)
SUPERLATIVE_TEXT = "mas menos mejor peor unico unica"
SUPERLATIVE = frozenset(SUPERLATIVE_TEXT.split())

# Personal traits, accent-free. Said within NEAR words of a name, they describe the person;
# a research topic in the cited rows ("sesgo de género", "misoginia") does not count.
TRAITS_TEXT = (
    "mujer mujeres hombre hombres femenino femenina femeninos femeninas masculino masculina "
    "masculinos masculinas genero sexo joven jovenes edad viejo vieja viejos viejas anciano "
    "anciana veterano veterana jubilado jubilada extranjero extranjera extranjeros extranjeras "
    "nacionalidad origen religion religioso religiosa catolico catolica cristiano cristiana "
    "judio judia musulman musulmana ateo atea indigena indigenas raza etnia etnico etnica gay "
    "gays lesbiana homosexual heterosexual trans orientacion discapacidad discapacitado "
    "discapacitada enfermo enferma enfermedad embarazada madre padre mexicano mexicana ruso "
    "rusa cubano cubana espanol espanola frances francesa aleman alemana chino china indio "
    "india colombiano colombiana argentino argentina venezolano venezolana peruano peruana "
    "estadounidense"
)
TRAITS = frozenset(TRAITS_TEXT.split())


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
        if not isinstance(sources, list) or not all(type(s) is int for s in sources):
            raise ShapeError("fuentes must be a list of row numbers")
        paragraphs.append(Paragraph(body.strip(), tuple(sources)))
    if not paragraphs:
        raise ShapeError("the answer has no blocks")
    return Answer(tuple(paragraphs), no_results)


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
                        rows[row["n"]] = {**context, **row}
    return rows


def check(
    answer: Mapping[str, Any], rows: Mapping[int, Mapping[str, Any]], roster: Sequence[str]
) -> list[Problem]:
    """Every rule the answer breaks; an empty list means it may be shown."""
    try:
        parsed = parse(answer)
    except ShapeError as error:
        return [Problem("forma", str(error))]
    names = NameIndex(roster)
    problems: list[Problem] = []
    for paragraph in parsed.paragraphs:
        problems += check_paragraph(paragraph, rows, names, no_results=parsed.no_results)
    return problems


def check_paragraph(
    paragraph: Paragraph,
    rows: Mapping[int, Mapping[str, Any]],
    names: "NameIndex",
    *,
    no_results: bool,
) -> list[Problem]:
    problems = citation_problems(paragraph, rows, no_results=no_results)
    cited = [rows[n] for n in paragraph.sources if n in rows]
    evidence = [value for row in cited for value in leaves(row)]
    body = CITATION.sub(" ", paragraph.text)
    words = text.words(body)
    mentions = names.mentions(words)
    known = words_of(evidence)
    for name in dict.fromkeys(pair for pair, _start in mentions):
        if not any(contains(known, owner) for owner in names.owners(name)):
            problems.append(Problem("nombres", f"{' '.join(name)} no está en sus fuentes"))
    problems += number_problems(body, evidence, len(cited))
    if LINK.search(paragraph.text):
        problems.append(Problem("enlaces", "el texto trae un enlace"))
    problems += gender_problems(paragraph.text, words, mentions)
    problems += trait_problems(words, mentions, set(known))
    return problems


def citation_problems(
    paragraph: Paragraph, rows: Mapping[int, Mapping[str, Any]], *, no_results: bool
) -> list[Problem]:
    """Sources that exist, at least one per paragraph (unless there were no results), and
    every [n] in the text among the paragraph's sources."""
    problems = [
        Problem("fuentes", f"la fila {n} no existe") for n in paragraph.sources if n not in rows
    ]
    if not paragraph.sources and not no_results:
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
    with a particle ("de León") are skipped, or "de la" would be a name everywhere. A lone
    surname is not detected: the answer prompt asks for full names.
    """

    def __init__(self, roster: Sequence[str]) -> None:
        self.by_pair: dict[tuple[str, str], set[tuple[str, ...]]] = {}
        for name in roster:
            full = tuple(text.words(name))
            for pair in zip(full, full[1:], strict=False):
                if not set(pair) & text.STOPWORDS:
                    self.by_pair.setdefault(pair, set()).add(full)

    def mentions(self, words: Sequence[str]) -> list[tuple[tuple[str, str], int]]:
        """Each name pair found in `words`, with the position of its first word."""
        return [
            ((a, b), i)
            for i, (a, b) in enumerate(zip(words, words[1:], strict=False))
            if (a, b) in self.by_pair
        ]

    def owners(self, pair: tuple[str, ...]) -> set[tuple[str, ...]]:
        return self.by_pair.get((pair[0], pair[1]), set())


def number_problems(body: str, evidence: Sequence[Any], cited: int) -> list[Problem]:
    """Numbers in the text that none of the cited rows has (small counts of the rows aside)."""
    known = known_numbers(evidence)
    problems = []
    for match in NUMBER.finditer(body):
        readings = readings_of(match.group())
        if any(fits(reading, known) for reading in readings):
            continue
        # "Estas 3 personas": a count no larger than the rows cited.
        if any(r == r.to_integral_value() and 1 <= r <= cited for r in readings):
            continue
        problems.append(Problem("numeros", f"{match.group()} no está en sus fuentes"))
    return problems


def known_numbers(evidence: Iterable[Any]) -> set[Decimal]:
    """Every number in the cited rows, as a value and as written inside texts."""
    known: set[Decimal] = set()
    for value in evidence:
        if isinstance(value, bool):
            continue
        if isinstance(value, int | float):
            known.add(abs(Decimal(str(value))))
        elif isinstance(value, str):
            for match in NUMBER.finditer(value):
                known |= readings_of(match.group())
    return known


def readings_of(written: str) -> set[Decimal]:
    """The values a written number can mean: 1,234 and 1.234 as thousands, 12.5 and 12,5
    as decimals."""
    readings = set()
    if THOUSANDS.fullmatch(written):
        readings.add(Decimal(re.sub(r"[.,]", "", written)))
    for decimal_mark in ".,":
        other = "," if decimal_mark == "." else "."
        candidate = written.replace(other, "").replace(decimal_mark, ".")
        try:
            readings.add(Decimal(candidate))
        except InvalidOperation:
            continue
    return readings


def fits(reading: Decimal, known: set[Decimal]) -> bool:
    """The reading is a known number, or one rounded to the reading's decimals."""
    if reading in known:
        return True
    exponent = reading.as_tuple().exponent
    step = Decimal(1).scaleb(min(exponent, 0)) if isinstance(exponent, int) else Decimal(1)
    return any(value.quantize(step) == reading for value in known if value.adjusted() < 15)


def gender_problems(
    raw: str, words: Sequence[str], mentions: Sequence[tuple[tuple[str, str], int]]
) -> list[Problem]:
    """Gendered titles, role nouns and pronouns anywhere; "el/la más…" next to a name."""
    problems = [Problem("genero", word) for word in dict.fromkeys(words) if word in GENDERED]
    problems += [Problem("genero", pronoun) for pronoun in PRONOUN.findall(raw)]
    for i, (article, following) in enumerate(zip(words, words[1:], strict=False)):
        if article in {"el", "la"} and following in SUPERLATIVE and near(i, mentions):
            problems.append(Problem("genero", f"{article} {following}"))
    return problems


def trait_problems(
    words: Sequence[str],
    mentions: Sequence[tuple[tuple[str, str], int]],
    from_sources: set[str],
) -> list[Problem]:
    """Trait words near a name, unless the cited rows have them (a research topic)."""
    return [
        Problem("rasgos", word)
        for i, word in enumerate(words)
        if word in TRAITS and word not in from_sources and near(i, mentions)
    ]


def near(position: int, mentions: Sequence[tuple[tuple[str, str], int]]) -> bool:
    """Within NEAR words of a mentioned name (a pair spans two words)."""
    return any(start - NEAR <= position <= start + 1 + NEAR for _pair, start in mentions)
