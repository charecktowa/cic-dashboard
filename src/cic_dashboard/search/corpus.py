"""Los títulos como términos: BM25 con índice invertido, variantes léxicas y huecos.

Todo es literal y local: no llama a ningún modelo.
"""

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher

import numpy as np

from cic_dashboard import text

BM25_K1 = 1.5
BM25_B = 0.75
VARIANT_SIMILARITY = 0.82
VARIANT_WEIGHT = 0.65
MAX_TERM_VARIANTS = 4
# Letras iniciales que una variante debe compartir con la palabra de la idea.
PREFIX = 3
# Palabras más cortas suelen ser de relleno ("hacer", "usar"): no merecen un aviso.
MIN_UNCOVERED = 6


@dataclass(frozen=True)
class Corpus:
    """Los títulos partidos en términos, con lo que BM25 necesita; se calcula una sola vez.

    `postings` es un índice invertido: para cada término, la posición de los títulos que lo
    usan. text.terms() no repite términos, así que cada término aparece a lo más una vez por
    título: BM25 solo visita los títulos de los términos de la idea, no el catálogo entero.
    """

    lengths: np.ndarray
    postings: dict[str, np.ndarray]
    document_frequency: Counter[str]
    vocabulary: frozenset[str]

    @property
    def size(self) -> int:
        """Cuántos títulos tiene."""
        return len(self.lengths)

    @classmethod
    def of(cls, titles: list[str]) -> "Corpus":
        documents = [text.terms(title) for title in titles]
        positions: defaultdict[str, list[int]] = defaultdict(list)
        for position, terms in enumerate(documents):
            for term in terms:
                positions[term].append(position)
        return cls(
            lengths=np.asarray([len(terms) for terms in documents], dtype=np.float64),
            postings={term: np.asarray(ids, dtype=np.int64) for term, ids in positions.items()},
            document_frequency=Counter({term: len(ids) for term, ids in positions.items()}),
            vocabulary=frozenset(term for term in positions if " " not in term),
        )


def lexical_variants(query: str, corpus: Corpus) -> dict[str, list[str]]:
    """Busca variantes léxicas cercanas presentes en el catálogo, sin modelo externo."""
    query_terms = text.terms(query)
    if not query_terms or not corpus.size:
        return {}

    vocabulary = corpus.vocabulary
    variants: dict[str, list[str]] = {}
    for term in query_terms:
        if " " in term or term in vocabulary or len(term) < 6:
            continue
        candidates = [
            (SequenceMatcher(None, term, candidate).ratio(), candidate)
            for candidate in vocabulary
            # Mismo comienzo: "deteccion" y "detection" sí; "odontologia" y "ontologia", que
            # se parecen en 82% de sus letras, no.
            if abs(len(term) - len(candidate)) <= 3 and candidate[:PREFIX] == term[:PREFIX]
        ]
        matches = sorted(
            (
                (similarity, candidate)
                for similarity, candidate in candidates
                if similarity >= VARIANT_SIMILARITY
            ),
            key=lambda match: (-match[0], match[1]),
        )[:MAX_TERM_VARIANTS]
        if matches:
            variants[term] = [candidate for _, candidate in matches]
    return variants


def uncovered_words(query: str, corpus: Corpus, variants: dict[str, list[str]]) -> list[str]:
    """Palabras de la idea que ningún título del catálogo menciona, ni con una variante.

    Es literal a propósito: con el embedding de una palabra suelta, las ausentes y las raras
    se parecen igual a los títulos (0.45–0.58 contra 0.51–0.68 de similitud), y ningún umbral
    las separa sin equivocarse con varias.
    """
    return [
        term
        for term in text.terms(query)
        if " " not in term
        and len(term) >= MIN_UNCOVERED
        and not corpus.document_frequency.get(term)
        and term not in variants
    ]


def bm25_scores(query: str, corpus: Corpus) -> np.ndarray:
    """Calcula BM25 y añade coincidencias aproximadas de términos poco comunes."""
    scores = np.zeros(corpus.size, dtype=np.float64)
    query_terms = text.terms(query)
    if not query_terms or not corpus.size:
        return scores

    variants = lexical_variants(query, corpus)
    term_weights = dict.fromkeys(query_terms, 1.0)
    term_weights.update(
        {
            variant: max(term_weights.get(variant, 0.0), VARIANT_WEIGHT)
            for matches in variants.values()
            for variant in matches
        }
    )
    average_length = float(corpus.lengths.mean())
    if average_length == 0:
        return scores

    # La frecuencia del término en un título que lo usa es siempre 1 (ver Corpus).
    length_norm = BM25_K1 * (1 - BM25_B + BM25_B * corpus.lengths / average_length)
    for term, weight in term_weights.items():
        ids = corpus.postings.get(term)
        if ids is None:
            continue
        frequency = len(ids)
        inverse_frequency = math.log1p((corpus.size - frequency + 0.5) / (frequency + 0.5))
        scores[ids] += weight * inverse_frequency * (BM25_K1 + 1) / (1 + length_norm[ids])
    return scores
