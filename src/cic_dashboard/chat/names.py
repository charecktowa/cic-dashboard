"""A person or a lab as a visitor writes it ("Sidorov", "Dra. Martínez", "robótica") → the
snapshot's own name, or the candidates when there is more than one.

It never guesses between two names: picking the "closest" one is how a chat ends up giving
one person's work to someone else. Words are compared without accents or capitals, and
titles and particles ("Dra.", "de", "la") are dropped on both sides, so "Dra. de la Cruz"
finds "María de la Cruz López". There is no spelling tolerance: a misspelled name is not
found, and the chat says so.
"""

from collections.abc import Iterable
from dataclasses import dataclass

from cic_dashboard import text
from cic_dashboard.snapshot.store import load

# Never part of who someone is: titles, and the particles of compound surnames.
PERSON_NOISE_TEXT = """
    dr dra doctor doctora mtro mtra maestro maestra ing ingeniero ingeniera lic licenciado
    licenciada prof profa profesor profesora investigador investigadora
    el la los las de del y
"""
LAB_NOISE_TEXT = "laboratorio laboratorios lab labs de del la las el los y en e"
PERSON_NOISE = frozenset(PERSON_NOISE_TEXT.split())
LAB_NOISE = frozenset(LAB_NOISE_TEXT.split())
# More would be a list, not a question back to the visitor.
MAX_CANDIDATES = 8


@dataclass(frozen=True)
class Match:
    """The one name found, or the candidates (none when nothing matched at all)."""

    found: str | None
    candidates: tuple[str, ...] = ()


def name_words(name: str, noise: frozenset[str]) -> frozenset[str]:
    """The words of a name that identify it: no accents, capitals, titles or particles."""
    return frozenset(text.words(name)) - noise


def resolve(query: str, names: Iterable[str], noise: frozenset[str]) -> Match:
    """The only name with exactly the words of `query`; else the only one containing them all.

    Two people with the same words, or several names containing the query's words, come
    back as candidates (in alphabetical order ignoring accents, at most MAX_CANDIDATES).
    """
    wanted = name_words(query, noise)
    if not wanted:
        return Match(None)
    words = [(name, name_words(name, noise)) for name in dict.fromkeys(names)]
    for step in (
        [name for name, have in words if have == wanted],
        [name for name, have in words if wanted <= have],
    ):
        if len(step) == 1:
            return Match(step[0])
        if step:
            return Match(None, tuple(sorted(step, key=reading_order)[:MAX_CANDIDATES]))
    return Match(None)


def reading_order(name: str) -> tuple[str, str]:
    """Alphabetical as a reader expects: "María" next to "Maria", not after "Mazón"."""
    return " ".join(text.words(name)), name


def person(query: str) -> Match:
    """A person of the snapshot (people.parquet)."""
    return resolve(query, load("people")["person"].to_list(), PERSON_NOISE)


def lab(query: str) -> Match:
    """A lab of the snapshot (lab_stats.parquet)."""
    return resolve(query, load("lab_stats")["lab"].to_list(), LAB_NOISE)
