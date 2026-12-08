"""Las ayudas del chat se verifican contra el catálogo antes de mostrarse."""

from typing import Any

import pytest

from cic_dashboard.llm import assistant
from cic_dashboard.search.semantic import Corpus

CORPUS = Corpus.of(
    ["Segmentación de imágenes médicas con redes neuronales"] * 3
    + ["Clasificación de radiografías con aprendizaje profundo"] * 3
)


class Chat:
    """Un chat falso: responde `answer` y anota lo que se le preguntó."""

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
                # El catálogo no tiene trabajos de esto: no se sugiere.
                {"tema": "Prótesis dentales", "busqueda": "diseño de prótesis dentales"},
                {"tema": "Radiografías", "busqueda": "clasificación de radiografías"},
                # Repite la palabra sin trabajos: tampoco.
                {
                    "tema": "Odontología",
                    "busqueda": "segmentación de imágenes médicas en odontología",
                },
                # Solo palabras sueltas comunes, ningún par con títulos: tampoco.
                {"tema": "Análisis", "busqueda": "clasificación con redes y segmentación"},
                # La búsqueda tiene trabajos, pero la etiqueta promete algo que no: tampoco.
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
    assert "deep learning para odontología" in prompt and "odontologia" in prompt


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
    # Las obras van numeradas desde 1, en el orden en que se muestran.
    assert "[1] Tesis · Segmentación de radiografías" in prompt
    assert "[2] Artículo · Clasificación de imágenes (2024)" in prompt
    assert "3 a 5 oraciones" in instructions


@pytest.mark.parametrize(
    "answer",
    [
        # Cita una obra que no está en la lista.
        {"resumen": "Trabaja imágenes [3].", "obra": 1},
        # No cita ninguna.
        {"resumen": "Trabaja imágenes médicas.", "obra": 1},
        # Una cita válida no salva a otra con otro formato.
        {"resumen": "Trabaja imágenes [1] y radiografías [2, 99].", "obra": 1},
        {"resumen": "Trabaja imágenes [1] y radiografías [1-3].", "obra": 1},
        {"resumen": "Trabaja imágenes [1] y radiografías [obra 2].", "obra": 1},
        # Otras cifras Unicode tampoco: la lista se numera con 1, 2, 3.
        {"resumen": "Trabaja imágenes [1] y radiografías [٢].", "obra": 1},
        # La obra elegida no existe, o no es un número.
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
