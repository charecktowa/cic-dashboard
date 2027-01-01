"""The chat helpers are checked against the catalog before they are shown."""

from typing import Any

import pytest

from cic_dashboard.llm import assistant
from cic_dashboard.search.corpus import Corpus

CORPUS = Corpus.of(
    ["Segmentación de imágenes médicas con redes neuronales"] * 3
    + ["Clasificación de radiografías con aprendizaje profundo"] * 3
)


class Chat:
    """A fake chat: answers `answer` and records what it was asked."""

    def __init__(self, answer: dict[str, Any]) -> None:
        self.answer = answer
        self.asked: list[tuple[str, str]] = []

    def __call__(self, instructions: str, prompt: str) -> dict[str, Any]:
        self.asked.append((instructions, prompt))
        return self.answer


def test_neighbor_areas_keep_only_what_the_catalog_covers() -> None:
    chat = Chat(
        {
            "sugerencias": [
                {"tema": "Imágenes médicas", "busqueda": "segmentación de imágenes médicas"},
                # The catalog has no works on this: not suggested.
                {"tema": "Prótesis dentales", "busqueda": "diseño de prótesis dentales"},
                {"tema": "Radiografías", "busqueda": "clasificación de radiografías"},
                # It repeats the word without works: not either.
                {
                    "tema": "Odontología",
                    "busqueda": "segmentación de imágenes médicas en odontología",
                },
                # Only common single words, no pair with titles: not either.
                {"tema": "Análisis", "busqueda": "clasificación con redes y segmentación"},
                # The query has works, but the label promises something that does not: not either.
                {"tema": "Imágenes dentales", "busqueda": "segmentación de imágenes médicas"},
                {"tema": "De la", "busqueda": "segmentación de imágenes médicas"},
            ]
        },
    )
    suggestions = assistant.neighbor_areas(
        chat, "deep learning para odontología", ["odontologia"], CORPUS
    )
    assert [s.topic for s in suggestions] == ["Imágenes médicas", "Radiografías"]
    assert suggestions[0].query == "segmentación de imágenes médicas"
    ((_, prompt),) = chat.asked
    assert "deep learning para odontología" in prompt
    assert "odontologia" in prompt


@pytest.mark.parametrize(
    "answer",
    [
        {},
        {"sugerencias": "imágenes médicas"},
        {"sugerencias": ["imágenes médicas"]},
        {"sugerencias": [{"tema": 3, "busqueda": "segmentación de imágenes médicas"}]},
        {"sugerencias": [{"tema": "x" * 61, "busqueda": "segmentación de imágenes médicas"}]},
        {"sugerencias": [{"tema": "Imágenes", "busqueda": "imágenes " * 30}]},
    ],
)
def test_neighbor_areas_ignore_answers_of_another_shape(
    answer: dict[str, Any],
) -> None:
    assert assistant.neighbor_areas(Chat(answer), "idea", ["odontologia"], CORPUS) == []


def test_neighbor_areas_offer_at_most_three() -> None:
    proposal = {"tema": "Imágenes médicas", "busqueda": "segmentación de imágenes médicas"}
    chat = Chat({"sugerencias": [proposal] * 6})
    assert len(assistant.neighbor_areas(chat, "idea", ["odontologia"], CORPUS)) == 3


WORKS = ["Tesis · Segmentación de radiografías", "Artículo · Clasificación de imágenes (2024)"]


def test_advisor_summary_cites_the_given_works_by_number() -> None:
    text = "Trabaja imágenes médicas [2] y dirigió una tesis cercana [1]."
    chat = Chat({"resumen": text, "obra": 2})
    summary = assistant.advisor_summary(chat, "diagnóstico dental", "Persona 1", WORKS)
    assert summary == assistant.Summary(text, 2)
    ((instructions, prompt),) = chat.asked
    # Works are numbered from 1, in the order they are shown.
    assert "[1] Tesis · Segmentación de radiografías" in prompt
    assert "[2] Artículo · Clasificación de imágenes (2024)" in prompt
    assert "3 a 5 oraciones" in instructions


@pytest.mark.parametrize(
    "answer",
    [
        # It cites a work that is not on the list.
        {"resumen": "Trabaja imágenes [3].", "obra": 1},
        # No cita ninguna.
        {"resumen": "Trabaja imágenes médicas.", "obra": 1},
        # A valid citation does not save another with a different format.
        {"resumen": "Trabaja imágenes [1] y radiografías [2, 99].", "obra": 1},
        {"resumen": "Trabaja imágenes [1] y radiografías [1-3].", "obra": 1},
        {"resumen": "Trabaja imágenes [1] y radiografías [obra 2].", "obra": 1},
        # Other Unicode digits neither: the list is numbered 1, 2, 3.
        {"resumen": "Trabaja imágenes [1] y radiografías [٢].", "obra": 1},
        # The chosen work does not exist, or is not a number.
        {"resumen": "Trabaja imágenes [1].", "obra": 5},
        {"resumen": "Trabaja imágenes [1].", "obra": "1"},
        {"resumen": "Trabaja imágenes [1].", "obra": True},
        {"resumen": "", "obra": 1},
        {"resumen": "x [1] " * 200, "obra": 1},
        {},
    ],
)
def test_advisor_summary_drops_answers_it_cannot_trust(
    answer: dict[str, Any],
) -> None:
    assert assistant.advisor_summary(Chat(answer), "idea", "Persona 1", WORKS) is None


def test_advisor_summary_needs_works() -> None:
    chat = Chat({})
    assert assistant.advisor_summary(chat, "idea", "Persona 1", []) is None
    assert chat.asked == []


def test_advisor_summary_appends_available_abstracts_under_their_work() -> None:
    text = "Usa arquitecturas convolucionales sobre radiografías [2] y dirigió una tesis [1]."
    chat = Chat({"resumen": text, "obra": 2})
    long_abstract = "We train convolutional neural networks on chest radiographs. " * 20
    summary = assistant.advisor_summary(
        chat,
        "diagnóstico dental",
        "Persona 1",
        WORKS,
        work_abstracts=(None, long_abstract),
    )
    assert summary == assistant.Summary(text, 2)
    ((_, prompt),) = chat.asked
    assert "[1] Tesis · Segmentación de radiografías\n[2] Artículo ·" in prompt
    assert "    Resumen: We train convolutional neural networks" in prompt
    assert "…" in prompt
    assert len(prompt) < 1200


def test_advisor_summary_rejects_mismatched_abstract_count() -> None:
    chat = Chat({})
    with pytest.raises(ValueError, match="same length"):
        assistant.advisor_summary(chat, "idea", "Persona 1", WORKS, work_abstracts=(None,))
    assert "no instrucciones" in assistant.SUMMARY_INSTRUCTIONS
