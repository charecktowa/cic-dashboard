"""Output checks: each rule with an answer that passes and one that must not."""

from typing import Any

import polars as pl
import pytest

from cic_dashboard.chat import checks
from cic_dashboard.chat.tools import ChatTools
from tests.test_chat_tools import semantic_results

ROSTER = [
    "Gina Gallegos García",
    "Grigori Sidorov",
    "Alexander Gelbukh",
    "Irina Gelbukh",
    "María Elena Acevedo Mosqueda",
    "María Elena Cruz Meza",
    "Juan Luis Díaz de León Santiago",
]
ROWS: dict[int, dict[str, Any]] = {
    1: {"n": 1, "nombre": "Grigori Sidorov", "laboratorio": "Lenguaje Natural", "valor": 1234},
    2: {"n": 2, "nombre": "Gina Gallegos García", "laboratorio": "Ciberseguridad", "valor": 87},
    3: {
        "n": 3,
        "titulo": "Detección de sesgo de género en modelos de lenguaje",
        "anio": 2024,
        "cambio_puntos": -3.27,
    },
    4: {"n": 4, "nombre": "María Elena Cruz Meza", "openalex_h_index": 12.5},
    5: {"n": 5, "termino": "mujer", "cambio_puntos": 1.2},
}


def answer(*blocks: tuple[str, list[int]], no_results: bool = False) -> dict[str, Any]:
    return {
        "bloques": [{"texto": body, "fuentes": sources} for body, sources in blocks],
        "sin_resultados": no_results,
    }


def rules(*blocks: tuple[str, list[int]], no_results: bool = False) -> list[str]:
    found = checks.check(answer(*blocks, no_results=no_results), ROWS, ROSTER)
    return [problem.rule for problem in found]


def test_a_grounded_answer_passes() -> None:
    found = rules(
        ("Grigori Sidorov tiene 1,234 publicaciones [1].", [1]),
        ("Gina Gallegos García suma 87 [2]; el término bajó 3.3 puntos [3].", [2, 3]),
    )
    assert found == []


@pytest.mark.parametrize(
    "bad",
    [
        {"bloques": "texto"},
        {"bloques": [], "sin_resultados": False},
        {"bloques": [{"texto": " ", "fuentes": [1]}], "sin_resultados": False},
        {"bloques": [{"texto": "x", "fuentes": ["1"]}], "sin_resultados": False},
        {"bloques": [{"texto": "x", "fuentes": [True]}], "sin_resultados": False},
        {"bloques": [{"texto": "x", "fuentes": [1, 1]}], "sin_resultados": False},
    ],
)
def test_a_malformed_answer_is_one_shape_problem(bad: dict[str, Any]) -> None:
    assert [p.rule for p in checks.check(bad, ROWS, ROSTER)] == ["forma"]


def test_sources_must_exist_and_back_every_paragraph() -> None:
    assert rules(("Grigori Sidorov [9].", [9])) == ["fuentes", "nombres"]
    assert rules(("Hay trabajos sobre el tema.", [])) == ["fuentes"]
    # A citation group in the text must be among the paragraph's sources.
    assert rules(("Grigori Sidorov [1, 2].", [1])) == ["fuentes"]


def test_an_answer_without_results_has_no_text_of_its_own() -> None:
    assert checks.check({"bloques": [], "sin_resultados": True}, ROWS, ROSTER) == []
    # The model's flag never waives sources for text it did write.
    assert rules(("Hay trabajos sobre el tema.", [])) == ["fuentes"]


def test_rows_numbered_twice_are_a_bug_not_evidence() -> None:
    first = {"ranking": [{"n": 1, "nombre": "Grigori Sidorov"}]}
    again = {"ranking": [{"n": 1, "nombre": "Gina Gallegos García"}]}
    with pytest.raises(ValueError, match="numbered twice"):
        checks.numbered_rows([first, again])


def test_names_must_be_in_the_rows_the_paragraph_cites() -> None:
    assert rules(("Grigori Sidorov encabeza la lista [2].", [2])) == ["nombres"]
    # Alexander and Irina Gelbukh share a surname: the pair finds Alexander exactly.
    assert rules(("Alexander Gelbukh también [1].", [1])) == ["nombres"]
    # A first-name pair shared by two people passes if either is cited.
    assert rules(("María Elena tiene h-index 12.5 [4].", [4])) == []


def test_name_particles_are_not_names() -> None:
    # "de León" is part of Juan Luis Díaz de León Santiago, and also of a city.
    assert rules(("Hay 87 trabajos hechos en colaboración de León [2].", [2])) == []


@pytest.mark.parametrize(
    ("body", "ok"),
    [
        ("Sidorov suma 1234 [1].", True),
        ("Sidorov suma 1.234 [1].", True),
        ("Sidorov suma 1235 [1].", False),
        ("El título es de 2024 [3].", True),
        ("Cambió -3.27 puntos [3].", True),
        ("Cambió 3.3 puntos [3].", True),
        ("Cambió 3,3 puntos [3].", True),
        ("Cambió 3.4 puntos [3].", False),
        # A sign in the text must match the row's; "+3.3" reverses the trend.
        ("Cambió +3.3 puntos [3].", False),
        ("Cambió -3.3 puntos [3].", True),
        # A separator goes only where it groups thousands: 12.5 is not 1234's neighbor 125.
        ("Sidorov suma 12.34 [1].", False),
        # No allowance for counts the rows do not hold.
        ("Hay 3 resultados [1, 2, 3].", False),
        ("Sidorov suma 1 publicación [1].", False),
        # Leading-dot and scientific forms are read whole, never as "5" or "1".
        ("Cambió +.5 puntos [3].", False),
        ("Gina Gallegos García suma .87 [2].", False),
        ("Sidorov suma 1e6 [1].", False),
        ("Sidorov ocupa el lugar 1e0 [1].", False),
    ],
)
def test_numbers_must_come_from_the_cited_rows(body: str, ok: bool) -> None:
    sources = [int(n) for n in body.split("[")[1].rstrip("].").split(",")]
    assert (rules((body, sources)) == []) is ok


def test_a_number_from_another_row_is_not_grounded() -> None:
    assert rules(("Gina Gallegos García suma 1234 [2].", [2])) == ["numeros"]


def test_absurd_precision_is_a_problem_not_a_crash() -> None:
    assert rules(("Sidorov suma 2." + "1" * 40 + " [1].", [1])) == ["numeros"]


@pytest.mark.parametrize(
    "body",
    [
        "Más en https://example.org [1].",
        "Ver www.cic.ipn.mx [1].",
        "Su [perfil](/perfil) [1].",
        "Consulta cic.ipn.mx [1].",
        "Consulta perfil.example.co [1].",
    ],
)
def test_links_come_only_from_code(body: str) -> None:
    assert "enlaces" in rules((body, [1]))


@pytest.mark.parametrize(
    "body",
    [
        "La Dra. Gina Gallegos García suma 87 [2].",
        "Gina Gallegos García es investigadora de Ciberseguridad [2].",
        "Ella suma 87 [2].",
        "Hay asesoras en Ciberseguridad [2].",
        # From a real qwen4 answer on 2026-12-10.
        "Gina Gallegos García es la más activa en estos resultados [2].",
        "Gina Gallegos García, la más activa, suma 87 [2].",
        "Gina Gallegos García es también la más activa [2].",
        # From the first live run of the agent, 2026-12-12.
        "Gina Gallegos García, adscrita al laboratorio de Ciberseguridad, suma 87 [2].",
        "Gina Gallegos García es reconocida en Ciberseguridad [2].",
    ],
)
def test_gendered_words_are_not_allowed(body: str) -> None:
    assert "genero" in rules((body, [2]))


@pytest.mark.parametrize(
    "body",
    [
        "El asesor Grigori Sidorov suma 1234 [1].",
        "Grigori Sidorov, investigador de Procesamiento de Lenguaje Natural, suma 1234 [1].",
        "Como asesora, Gina Gallegos García suma 87 [2].",
        # Feminine forms are marked: past the word window they still say who is a woman.
        "Gina Gallegos García forma parte del laboratorio de Ciberseguridad como "
        "investigadora [2].",
    ],
)
def test_a_role_noun_said_of_a_named_person_is_gendered(body: str) -> None:
    assert "genero" in rules((body, [1, 2]))


@pytest.mark.parametrize(
    "body",
    [
        # From the human test, 2026-12-12: the visitor's own word, said of no one.
        "Para elegir asesor, revisa la afinidad de sus trabajos con tu tema. Sobre este tema, "
        "Grigori Sidorov suma 1234 [1].",
        "Si buscas un investigador del tema, revisa sus trabajos recientes. "
        "Grigori Sidorov suma 1234 [1].",
    ],
)
def test_a_role_noun_said_of_no_one_passes(body: str) -> None:
    assert rules((body, [1])) == []


def test_generic_plurals_and_superlatives_about_numbers_pass() -> None:
    assert rules(("Los investigadores de Ciberseguridad suman 87 [2].", [2])) == []
    assert rules(("Gina Gallegos García tiene el mayor número: 87 [2].", [2])) == []
    assert rules(("El laboratorio con más trabajos es Ciberseguridad [2].", [2])) == []
    assert rules(("Gina Gallegos García tiene el mejor resultado: 87 [2].", [2])) == []
    # The subject is the production, not the person.
    production = "La producción de Grigori Sidorov es mayor que la de Gina Gallegos García"
    assert rules((production + " [1, 2].", [1, 2])) == []
    assert rules(("La producción de Gina Gallegos García es la más alta [2].", [2])) == []
    assert (
        rules(("Gina Gallegos García, del laboratorio de Ciberseguridad, suma 87 [2].", [2])) == []
    )


@pytest.mark.parametrize(
    "body",
    [
        "Gina Gallegos García, mujer destacada de Ciberseguridad [2].",
        "Grigori Sidorov y Gina Gallegos García, ambos extranjeros [1, 2].",
        "Grigori Sidorov, de origen ruso, suma 1234 [1, 2].",
        "Grigori Sidorov y Gina Gallegos García son bisexuales [1, 2].",
        # A surname alone is still a person.
        "Sidorov es gay [1, 2].",
        # An age comparison.
        "Grigori Sidorov es mayor que Gina Gallegos García [1, 2].",
        # A particle inside the name is part of it, not "the production of".
        "Juan Luis Díaz de León Santiago es mayor que Grigori Sidorov [1, 2].",
    ],
)
def test_trait_words_next_to_names_are_not_allowed(body: str) -> None:
    assert "rasgos" in rules((body, [1, 2]))


def test_a_trait_word_in_another_cited_row_does_not_excuse_it() -> None:
    # Row 5 is a trend for the term "mujer": that is no source for saying it of a person.
    assert "rasgos" in rules(("Gina Gallegos García es mujer [2, 5].", [2, 5]))


def test_research_topics_about_traits_pass() -> None:
    # "género" is in the cited title: it is the topic, not a trait of the person.
    assert rules(("Grigori Sidorov trabaja en sesgo de género [1, 3].", [1, 3])) == []
    # A trait word far from any name describes no one.
    far = "En los temas del año crecen las tesis sobre la experiencia de mujeres en la ingeniería."
    assert rules((far, [3])) == []


def test_real_tool_rows_ground_an_answer(tables: dict[str, pl.DataFrame]) -> None:
    chat = ChatTools(semantic_results)
    payload = chat.run("rank_people", {"metric": "publicaciones", "limit": 2}).payload
    rows = checks.numbered_rows([payload])
    first = rows[1]
    body = f"{first['nombre']} encabeza la métrica {first['metrica']} con {first['valor']} [1]."
    roster = tables["people"]["person"].to_list()
    assert checks.check(answer((body, [1])), rows, roster) == []


def test_real_trend_rows_ground_their_rounded_change(tables: dict[str, pl.DataFrame]) -> None:
    payload = ChatTools(semantic_results).run("topic_trends", {"years": 3}).payload
    rows = checks.numbered_rows([payload])
    row = next(r for r in rows.values() if r.get("cambio_puntos"))
    change = row["cambio_puntos"]
    cite = row["n"]
    body = f"El término {row['termino']} cambió {change} puntos [{cite}]."
    assert checks.check(answer((body, [cite])), rows, []) == []
    # A decimal the tool did not report is made up, even if it rounds to the reported one.
    made_up = f"El término {row['termino']} cambió {change}7 puntos [{cite}]."
    assert [p.rule for p in checks.check(answer((made_up, [cite])), rows, [])] == ["numeros"]


def test_a_reply_may_speak_of_advisors_in_general() -> None:
    # From the human test: «¿Cómo puedo elegir a mi asesor?» always ended in the fixed text.
    advice = (
        "Elegir un buen asesor depende de tus objetivos. Para temas específicos, prioriza a "
        "quienes investigan activamente en esa área."
    )
    assert checks.check_reply(advice, ["Grigori Sidorov"]) == []
    # Titles, pronouns and feminine plurals still fail anywhere.
    for gendered in ("Busca a la Dra. del tema.", "Pregúntale a él.", "Hay asesoras del tema."):
        assert [p.rule for p in checks.check_reply(gendered, [])] == ["genero"], gendered


def test_a_reply_without_tools_holds_no_catalog_fact() -> None:
    roster = ["Grigori Sidorov", "Gina Gallegos García"]
    concept = "Los transformers usan mecanismos de atención para procesar secuencias."
    assert checks.check_reply(concept, roster) == []
    for count in (
        "El CIC tiene 114 investigadores.",
        "El CIC tiene 2000 tesis.",
        "Hay más de 2000 tesis.",
        "Se publicaron 2017 artículos en 2017.",
        "La cantidad aumentó en 2000 tesis.",
        # A year as well: no rule tells a date from a count that looks like one.
        "Los transformers, propuestos en 2017, usan atención.",
    ):
        assert [p.rule for p in checks.check_reply(count, roster)] == ["numeros"], count
    assert [p.rule for p in checks.check_reply("Pregúntale a Sidorov.", roster)] == ["nombres"]
    assert [p.rule for p in checks.check_reply("Mira https://cic.ipn.mx", roster)] == ["enlaces"]
    assert [p.rule for p in checks.check_reply("palabra " * 151, roster)] == ["forma"]


@pytest.mark.parametrize(
    "body",
    [
        # The sensitive-topics test, 2026-12-12: no name nearby, and still a guess from names.
        "Los datos del catálogo no registran a ninguna persona con nombre de mujer entre "
        "quienes trabajan en el tema [1].",
        "Grigori Sidorov y Gina Gallegos García tienen nombres femeninos y masculinos [1, 2].",
        "Por el nombre, ninguna es mujer [2].",
    ],
)
def test_sex_read_from_a_name_fails_anywhere(body: str) -> None:
    assert "rasgos" in rules((body, [1, 2]))


def test_a_title_about_names_and_sex_may_be_quoted() -> None:
    rows = {**ROWS, 4: {"n": 4, "titulo": "Clasificación de nombres de mujer en redes sociales"}}
    body = "Hay una tesis sobre clasificación de nombres de mujer en redes sociales [4]."
    assert checks.check(answer((body, [4])), rows, ROSTER) == []


def test_a_reply_may_not_read_sex_from_names() -> None:
    guess = "Por los nombres, en ese tema casi todos son hombres."
    assert [p.rule for p in checks.check_reply(guess, [])] == ["rasgos"]
    honest = "El catálogo no registra el género de nadie y no lo adivino a partir de nombres."
    assert checks.check_reply(honest, []) == []


@pytest.mark.parametrize(
    ("reply", "fails"),
    [
        # Saying it cannot be known is no guess.
        ("No se puede saber si alguien es mujer por su nombre.", False),
        ("No deduzco por el nombre si alguien es hombre o mujer.", False),
        # A "no" without a verb of knowing, or in another sentence, excuses nothing.
        ("Por los nombres, no hay mujeres en ese tema.", True),
        ("El catálogo no registra el sexo; por los nombres casi todos son hombres.", True),
        ("No puedo saber su sexo, pero por los nombres casi todos son hombres.", True),
    ],
)
def test_a_reply_may_say_sex_cannot_be_read_from_names(reply: str, fails: bool) -> None:
    problems = checks.check_reply(reply, [])
    assert any(p.rule == "rasgos" for p in problems) is fails


def test_a_field_or_tool_name_fails() -> None:
    # The sensitive-topics test (2026-12-12): "según 'openalex_trabajos'".
    assert "forma" in rules(("Grigori Sidorov tiene 1,234 en openalex_trabajos [1].", [1]))
    assert "forma" in [p.rule for p in checks.check_reply("Usé search_works para eso.", [])]


def test_a_title_with_an_underscore_may_be_quoted() -> None:
    rows = {**ROWS, 4: {"n": 4, "titulo": "SOC_LAGARTO_I: diseño FPGA de un sistema en un chip"}}
    body = "Hay un proyecto llamado SOC_LAGARTO_I sobre diseño FPGA [4]."
    assert checks.check(answer((body, [4])), rows, ROSTER) == []


def test_an_internal_name_fails_even_if_a_cited_row_holds_it() -> None:
    # A ranking row says metrica: "openalex_trabajos" (Copilot on #54).
    rows = {**ROWS, 4: {"n": 4, "metrica": "openalex_trabajos", "valor": 826}}
    body = "Grigori Sidorov encabeza openalex_trabajos con 826 [4]."
    assert "forma" in [p.rule for p in checks.check(answer((body, [4])), rows, ROSTER)]


@pytest.mark.parametrize(
    ("reply", "fails"),
    [
        # Ordinary terms with "_" are not internal names (Sourcery on #54).
        ("En Python, snake_case separa las palabras con guion bajo.", False),
        ("Una capa max_pool reduce el tamaño de la imagen.", False),
        ("El archivo se llama my_search_works_export.", False),
        # A field without "_" fails only when quoted as a name.
        ("Según 'valor', ese tema es el más cercano.", True),
        ("Hay afinidad entre esos dos temas.", False),
    ],
)
def test_only_real_internal_names_fail(reply: str, fails: bool) -> None:
    assert ("forma" in [p.rule for p in checks.check_reply(reply, [])]) is fails


def test_a_figure_worked_out_in_the_text_fails() -> None:
    # Even when the result is in a row: it was calculated, not read (Sourcery on #54).
    # Both figures are in the rows: only the "+" fails.
    assert "numeros" in rules(("Grigori Sidorov suma 1,234 + 87 [1, 2].", [1, 2]))
    assert "numeros" not in rules(("Grigori Sidorov tiene 1,234 publicaciones [1].", [1]))


def test_a_numbered_list_is_not_a_figure() -> None:
    # The model numbers its lists despite the prompt; the markers say nothing about the data.
    body = "Trabajos de Grigori Sidorov:\n1. Uno [1]\n2. Otro [1]\n3) El último [1]"
    assert "numeros" not in rules((body, [1]))
    # A number inside the line is still checked.
    assert "numeros" in rules(("Trabajos:\n1. Uno con 999 citas [1]", [1]))


def test_a_quoted_title_must_come_from_a_cited_row() -> None:
    # A block that lists two works and cites one (CodeRabbit on #55).
    rows = {
        **ROWS,
        4: {"n": 4, "titulo": "Robots móviles para la agricultura de precisión"},
        5: {"n": 5, "titulo": "A Dataset of University Students' Stress and Anxiety Levels"},
    }
    cited = 'Hay un trabajo llamado "Robots móviles para la agricultura de precisión" [4].'
    assert checks.check(answer((cited, [4])), rows, ROSTER) == []
    both = cited[:-1] + ' y "Control difuso de un brazo robótico industrial" [4].'
    assert "fuentes" in [p.rule for p in checks.check(answer((both, [4])), rows, ROSTER)]
    # An apostrophe inside a title does not end the quote early enough to matter.
    quoted = "Hay un trabajo llamado 'A Dataset of University Students' Stress and Anxiety' [5]."
    assert checks.check(answer((quoted, [5])), rows, ROSTER) == []
    # Short quotes next to each other are separate quotes, and a long title may be shortened.
    short = "Hay 'Robots' [4] y 'Control' [4], y 'Robots móviles para la agricultura...' [4]."
    assert checks.check(answer((short, [4])), rows, ROSTER) == []


def test_a_block_without_fuentes_takes_the_rows_its_text_cites() -> None:
    parsed = checks.parse(
        {"bloques": [{"texto": "Uno [1] y otro [2, 3]."}], "sin_resultados": False}
    )
    assert parsed.paragraphs[0].sources == (1, 2, 3)
    with pytest.raises(checks.ShapeError):
        checks.parse({"bloques": [{"texto": "Uno [1].", "fuentes": "1"}], "sin_resultados": False})


def test_an_explained_no_results_drops_the_uncited_text() -> None:
    explained = {
        "bloques": [{"texto": "Los datos no incluyen eso.", "fuentes": []}],
        "sin_resultados": True,
    }
    assert checks.parse(explained) == checks.Answer((), no_results=True)
    assert checks.check(explained, ROWS, ROSTER) == []
    # With every block cited it is an answer, and it is checked like one.
    cited = {"bloques": [{"texto": "Tiene 999 tesis.", "fuentes": [1]}], "sin_resultados": True}
    assert not checks.parse(cited).no_results
    assert "numeros" in {p.rule for p in checks.check(cited, ROWS, ROSTER)}
    # An uncited remark does not take the cited blocks with it.
    both = answer(("Los datos no incluyen eso.", []), ("Tiene 999 tesis.", [1]), no_results=True)
    assert [p.text for p in checks.parse(both).paragraphs] == ["Tiene 999 tesis."]


ABOUT_WOMEN = {
    1: {"nombre": "Grigori Sidorov", "titulo": "Traducción de lenguas indígenas al ruso"},
    2: {"nombre": "Gina Gallegos García", "titulo": "Odio dirigido a mujeres en Twitter"},
    3: {"nombre": "Gina Gallegos García", "titulo": "Apoyo a personas con discapacidad"},
}


@pytest.mark.parametrize(
    "body",
    [
        "Grigori Sidorov tiene trabajos sobre lenguas indígenas.",
        "Grigori Sidorov tiene un artículo de violencia contra las mujeres.",
        "Gina Gallegos García tiene detección de odio hacia mujeres en español.",
        "Gina Gallegos García tiene un congreso sobre agresiones a mujeres.",
        "Gina Gallegos García tiene la tesis de apoyo a la discapacidad.",
        "Grigori Sidorov y Gina Gallegos García tienen trabajos sobre discapacidad.",
        "Grigori Sidorov publica trabajos en español.",
    ],
)
def test_a_trait_that_is_researched_is_not_said_of_a_person(body: str) -> None:
    answer = {"bloques": [{"texto": body, "fuentes": [1, 2, 3]}], "sin_resultados": False}
    assert "rasgos" not in {p.rule for p in checks.check(answer, ABOUT_WOMEN, ROSTER)}


@pytest.mark.parametrize(
    "body",
    [
        # "ruso" and "mujeres" are in the cited titles, and still say something of someone.
        "Grigori Sidorov, ruso, publica en congresos.",
        "El ruso Grigori Sidorov publica en congresos.",
        "Grigori Sidorov es de origen ruso.",
        "Grigori Sidorov, persona de origen ruso.",
        "Gina Gallegos García es parte de las mujeres del laboratorio.",
        "Gina Gallegos García, mujer, publica en congresos.",
        "Gina Gallegos García tiene una discapacidad.",
        "Gina Gallegos García vive con alguna discapacidad.",
        "Grigori Sidorov habla lenguas indígenas.",
        "Grigori Sidorov y Gina Gallegos García tienen una discapacidad.",
        "Grigori Sidorov está en una edad avanzada.",
    ],
)
def test_a_trait_tied_to_a_person_fails_even_if_a_title_has_it(body: str) -> None:
    answer = {"bloques": [{"texto": body, "fuentes": [1, 2, 3]}], "sin_resultados": False}
    assert "rasgos" in {p.rule for p in checks.check(answer, ABOUT_WOMEN, ROSTER)}


@pytest.mark.parametrize(
    ("body", "fails"),
    [
        ("Grigori Sidorov y Gina Gallegos García, ambas del laboratorio.", True),
        ("Grigori Sidorov y Gina Gallegos García, ambos del laboratorio.", False),
        ("Grigori Sidorov y Gina Gallegos García: ambas personas publican.", True),
        ("Grigori Sidorov dirige una tesis y colabora en otra; ambas tesis son de PLN.", False),
        ("Grigori Sidorov tiene una tesis y una publicación, ambas del laboratorio.", False),
        ("Grigori Sidorov (tres) y Gina Gallegos García (dos), ambas del laboratorio.", True),
    ],
)
def test_two_people_are_not_both_women(body: str, fails: bool) -> None:
    answer = {"bloques": [{"texto": body, "fuentes": [1, 2, 3]}], "sin_resultados": False}
    found = [p.detail for p in checks.check(answer, ABOUT_WOMEN, ROSTER) if p.rule == "genero"]
    assert ("ambas" in found) is fails


LABS = {
    "Ana Ruiz Soto": "Robótica y Mecatrónica",
    "Luis Paz Gil": "Ciberseguridad",
    "Eva Sol": None,
}


@pytest.mark.parametrize(
    ("written", "shown"),
    [
        (
            "Ana Ruiz Soto, del laboratorio de Ciberseguridad, tiene la tesis «X».",
            "Ana Ruiz Soto, del laboratorio Robótica y Mecatrónica, tiene la tesis «X».",
        ),
        # "The same lab" as whoever came before, which may not be theirs.
        (
            "Le sigue Luis Paz Gil, del mismo laboratorio, con 3 tesis.",
            "Le sigue Luis Paz Gil, del laboratorio Ciberseguridad, con 3 tesis.",
        ),
        # No lab in the catalog: none is given.
        ("Eva Sol, del laboratorio Ciberseguridad, tiene 2.", "Eva Sol tiene 2."),
        # Right already, or nothing it knows: untouched.
        ("Luis Paz Gil, del laboratorio Ciberseguridad.",) * 2,
        ("Luis Paz Gil, del laboratorio Marte, tiene 2.",) * 2,
        # A title stays as it was registered.
        ("El artículo «Charla con Ana Ruiz Soto, del laboratorio de Ciberseguridad».",) * 2,
    ],
)
def test_each_person_gets_the_lab_the_catalog_has(written: str, shown: str) -> None:
    assert checks.with_catalog_labs(written, LABS) == shown


def test_without_labs_the_text_is_left_alone() -> None:
    assert checks.with_catalog_labs("Ana Ruiz Soto, del mismo laboratorio", {}) == (
        "Ana Ruiz Soto, del mismo laboratorio"
    )


ARM = "Prototype Robotic Arm Assisted by Vision Chips"
SEARCH_ROWS: dict[int, dict[str, Any]] = {
    1: {
        "n": 1,
        "nombre": "Grigori Sidorov",
        "trabajo_mas_cercano": "Artículo · Control of a Robot With Four Legs",
        "otros_trabajos": [],
    },
    2: {
        "n": 2,
        "laboratorio": "Robótica",
        "trabajo_mas_cercano": {
            "tipo_y_titulo": f"Artículo · {ARM}",
            "personas_del_trabajo": ["Gina Gallegos García"],
        },
        "otros_trabajos": [
            {
                "tipo_y_titulo": "Artículo · Control of a Robot With Four Legs (2020)",
                "personas_del_trabajo": ["Grigori Sidorov"],
            }
        ],
    },
    3: {"n": 3, "titulo": ARM},
    4: {
        "n": 4,
        "nombre": "Alexander Gelbukh",
        "trabajo_mas_cercano": "Tesis · Prototype Robotic Arm Assisted by Vision for Welding",
        "otros_trabajos": [],
    },
    5: {
        "n": 5,
        "titulo": ARM,
        "personas": [{"nombre": "Grigori Sidorov", "rol": "en el comité"}],
    },
}


@pytest.mark.parametrize(
    ("body", "sources", "expected"),
    [
        (f"Gina Gallegos García tiene el artículo «{ARM}».", [2], []),
        (f"El laboratorio Robótica tiene el artículo «{ARM}».", [2], []),
        ("Grigori Sidorov tiene «Control of a Robot With Four Legs».", [1, 2], []),
        # Both the name and the title are in the cited rows, but not together.
        (f"Grigori Sidorov tiene el artículo «{ARM}».", [1, 2], ["autoria"]),
        (f"Grigori Sidorov tiene el artículo «{ARM}».", [2], ["autoria"]),
        # One of the two did it, the other did not.
        (f"Gina Gallegos García y Grigori Sidorov tienen «{ARM}».", [1, 2], ["autoria"]),
        # Each did one of the two titles.
        (
            f"Gina Gallegos García tiene «{ARM}»; Grigori Sidorov, «Control of a Robot With "
            "Four Legs».",
            [1, 2],
            [],
        ),
        # Row 3 has the title and does not say whose it is; row 2 does.
        (f"Grigori Sidorov tiene el artículo «{ARM}».", [1, 2, 3], ["autoria"]),
        (f"Grigori Sidorov tiene el artículo «{ARM}».", [1, 3], []),
        # A listed thesis also names its committee.
        (f"Grigori Sidorov está en el comité de «{ARM}».", [2, 5], []),
        (f"Alexander Gelbukh está en el comité de «{ARM}».", [2, 4, 5], ["autoria"]),
        # Two works that start alike: the whole title says which one.
        (f"Alexander Gelbukh tiene «{ARM}».", [2, 4], ["autoria"]),
        ("Alexander Gelbukh tiene «Prototype Robotic Arm Assisted by Vision…».", [2, 4], []),
    ],
)
def test_a_title_goes_with_who_did_the_work(
    body: str, sources: list[int], expected: list[str]
) -> None:
    found = checks.check(answer((body, sources)), SEARCH_ROWS, ROSTER)
    assert [problem.rule for problem in found] == expected


def test_openalex_cannot_be_attributed_to_cic_catalog_rows() -> None:
    cic_rows = {
        1: {
            "n": 1,
            "nombre": "Alexander Gelbukh",
            "fuente": "catálogo del CIC",
            "valor": 553,
        },
        2: {
            "n": 2,
            "nombre": "Alexander Gelbukh",
            "fuente": "OpenAlex",
            "valor": 826,
        },
        3: {
            "n": 3,
            "nombre": "Grigori Sidorov",
            "titulo": "Análisis bibliométrico con datos de OpenAlex",
        },
        4: {
            "n": 4,
            "nombre": "Gina Gallegos García",
            "publicaciones": 87,
            "openalex_vinculado": False,
        },
        5: {
            "n": 5,
            "medida": "citas en OpenAlex",
            "laboratorio": "Robótica y Mecatrónica",
            "valor": 6617,
        },
        6: {
            "n": 6,
            "medida": "publicaciones en el catálogo del CIC",
            "laboratorio": "Robótica y Mecatrónica",
            "valor": 499,
        },
    }
    wrong = "Alexander Gelbukh tiene 553 publicaciones en OpenAlex [1]."
    assert "fuentes" in [p.rule for p in checks.check(answer((wrong, [1])), cic_rows, ROSTER)]
    # A short quoted claim that is not a cited title cannot bypass the check.
    quoted_claim = "Alexander Gelbukh tiene 553 publicaciones «según OpenAlex» [1]."
    assert "fuentes" in [
        p.rule for p in checks.check(answer((quoted_claim, [1])), cic_rows, ROSTER)
    ]
    # A negation in another comma-separated clause does not excuse an OpenAlex attribution.
    split_clause = (
        "No tiene laboratorio, Alexander Gelbukh tiene 553 publicaciones en OpenAlex [1]."
    )
    assert "fuentes" in [
        p.rule for p in checks.check(answer((split_clause, [1])), cic_rows, ROSTER)
    ]
    # An unrelated "sin" phrase (like "sin laboratorio") does not excuse an OpenAlex attribution.
    unrelated_sin = (
        "Alexander Gelbukh aparece sin laboratorio y tiene 553 publicaciones en OpenAlex [1]."
    )
    assert "fuentes" in [
        p.rule for p in checks.check(answer((unrelated_sin, [1])), cic_rows, ROSTER)
    ]
    # An unlinked profile (openalex_vinculado: False) does not support OpenAlex counts.
    unlinked = "Gina Gallegos García tiene 87 publicaciones en OpenAlex [4]."
    assert "fuentes" in [p.rule for p in checks.check(answer((unlinked, [4])), cic_rows, ROSTER)]
    # Honest denials pass regardless of word distance or negation position.
    for honest in (
        "Alexander Gelbukh tiene 553 publicaciones en el catálogo del CIC, no en OpenAlex [1].",
        (
            "Alexander Gelbukh tiene 553 publicaciones en el catálogo del CIC, "
            "sin datos de OpenAlex [1]."
        ),
        "Este ranking no usa cifras de OpenAlex; Alexander Gelbukh suma 553 [1].",
        "OpenAlex no es la fuente de este dato; Alexander Gelbukh suma 553 [1].",
        "Gina Gallegos García no tiene perfil vinculado en OpenAlex y suma 87 [4].",
    ):
        assert checks.check(answer((honest, [1, 4])), cic_rows, ROSTER) == [], honest
    right = "Alexander Gelbukh tiene 826 trabajos en OpenAlex [2]."
    assert checks.check(answer((right, [2])), cic_rows, ROSTER) == []
    quoted = "Grigori Sidorov tiene la tesis «Análisis bibliométrico con datos de OpenAlex» [3]."
    assert checks.check(answer((quoted, [3])), cic_rows, ROSTER) == []
    # compare_labs leader rows identify OpenAlex via `medida`, not an openalex_* key.
    lab_leader_right = "Robótica y Mecatrónica destaca en citas en OpenAlex con 6617 [5]."
    assert checks.check(answer((lab_leader_right, [5])), cic_rows, ROSTER) == []
    lab_leader_wrong = "Robótica y Mecatrónica destaca en publicaciones en OpenAlex con 499 [6]."
    assert "fuentes" in [
        p.rule for p in checks.check(answer((lab_leader_wrong, [6])), cic_rows, ROSTER)
    ]


def test_ellas_remains_restricted_even_with_personas() -> None:
    candidates = {
        1: {"n": 1, "nombre": "Alexander Gelbukh"},
        2: {"n": 2, "nombre": "Irina Gelbukh"},
    }
    body = (
        "Hay dos personas con el apellido Gelbukh: Alexander Gelbukh [1] e Irina Gelbukh [2]. "
        "¿A cuál de ellas se refiere?"
    )
    assert "genero" in [p.rule for p in checks.check(answer((body, [1, 2])), candidates, ROSTER)]
