"""Titles as terms: BM25 over an inverted index, lexical variants and gaps.

Everything is literal and local: no model is called.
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
# Leading letters a variant must share with the idea's word.
PREFIX = 3
# Shorter words are usually filler ("hacer", "usar"): not worth a notice.
MIN_UNCOVERED = 6


@dataclass(frozen=True)
class Corpus:
    """The titles split into terms, with what BM25 needs; computed once.

    `postings` is an inverted index: for each term, the positions of the titles that use it.
    text.terms() never repeats a term, so each term appears at most once per title: BM25
    only visits the titles of the idea's terms, not the whole catalog.
    """

    lengths: np.ndarray
    postings: dict[str, np.ndarray]
    document_frequency: Counter[str]
    vocabulary: frozenset[str]

    @property
    def size(self) -> int:
        """How many titles it holds."""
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
    """Finds close lexical variants present in the catalog, without an external model."""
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
            # Same start: "deteccion" and "detection" yes; "odontologia" and "ontologia",
            # which share 82% of their letters, no.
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
    """Words of the idea that no catalog title mentions, not even as a variant.

    Literal on purpose: embedded on their own, absent and rare words look equally close to
    the titles (0.45–0.58 against 0.51–0.68 similarity), and no threshold separates them
    without getting several wrong.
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
    """Computes BM25 and adds approximate matches for uncommon terms."""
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

    # A term's frequency in a title that uses it is always 1 (see Corpus).
    length_norm = BM25_K1 * (1 - BM25_B + BM25_B * corpus.lengths / average_length)
    for term, weight in term_weights.items():
        ids = corpus.postings.get(term)
        if ids is None:
            continue
        frequency = len(ids)
        inverse_frequency = math.log1p((corpus.size - frequency + 0.5) / (frequency + 0.5))
        scores[ids] += weight * inverse_frequency * (BM25_K1 + 1) / (1 + length_norm[ids])
    return scores
