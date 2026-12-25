"""Retrieval and recommendation keep the works as explicit evidence."""

from functools import partial

import polars as pl
import pytest

from cic_dashboard.search import index as index_module
from cic_dashboard.search.corpus import Corpus, bm25_scores, lexical_variants, uncovered_words
from cic_dashboard.search.index import validate_index
from cic_dashboard.search.ranking import apply_rerank, hybrid_rank_titles, rank_titles
from cic_dashboard.search.recommend import recommend

# The ranking math with short hand-made vectors: the width check is for the model's own.
prepare_index = partial(index_module.prepare_index, expected_width=2)


def index_frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "title_id": ["a", "a", "b", "c", "d"],
            "title": [
                "Seguridad con malware",
                "Seguridad con malware",
                "Detección de software malicioso",
                "Robótica móvil",
                "Título sin asesor",
            ],
            "source": ["Tesis", "Tesis", "Artículo", "Proyecto", "Tesis"],
            "model": ["qwen3.7-text-embedding"] * 5,
            "dimension": [1024] * 5,
            "person": ["Asesora A", "Asesor B", "Asesora A", "Asesor C", None],
            "lab": ["Ciberseguridad", "Ciberseguridad", "Ciberseguridad", "Robótica", "Ciencias"],
            "embedding": [
                [1.0, 0.0],
                [1.0, 0.0],
                [0.8, 0.6],
                [0.0, 1.0],
                [-1.0, 0.0],
            ],
        }
    )


def test_rank_titles_deduplicates_shared_titles_and_uses_cosine() -> None:
    ranked = rank_titles(prepare_index(index_frame()), [1.0, 0.0])
    assert ranked["title_id"].to_list() == ["a", "b", "c", "d"]
    assert ranked["score"][0] == pytest.approx(1.0)
    assert ranked["rank"].to_list() == [1, 2, 3, 4]


def test_recommend_keeps_co_advisors_when_there_is_room() -> None:
    index = prepare_index(index_frame())
    ranked = rank_titles(index, [1.0, 0.0])
    people = recommend(index, ranked, group_by="person", limit=5)
    rows = {row["person"]: row for row in people.iter_rows(named=True)}
    assert set(rows) == {"Asesora A", "Asesor B", "Asesor C"}
    # "Seguridad con malware" belongs to both people: it backs one, and Asesora A comes in
    # through her other work. Asesor B only has that one, and comes in because there is room.
    assert rows["Asesor B"]["evidence_title"] == "Seguridad con malware"
    assert rows["Asesora A"]["evidence_title"] == "Detección de software malicioso"
    assert rows["Asesora A"]["evidence_count"] == 2
    assert rows["Asesor B"]["evidence_count"] == 1
    assert rows["Asesora A"]["lab"] == "Ciberseguridad"
    assert "lab" in recommend(index, ranked.head(0), group_by="person").columns


SHARED = "Aplicaciones de aprendizaje profundo"


def shared_work_frame() -> pl.DataFrame:
    """A generic three-person project on top; each person has another work further down."""
    rows = [
        ("p", SHARED, "Proyecto", "Colaboradora", "Colaborador", [1.0, 0.0]),
        ("p", SHARED, "Proyecto", "Responsable", "Responsable técnico", [1.0, 0.0]),
        ("p", SHARED, "Proyecto", "Otro colaborador", "Colaborador", [1.0, 0.0]),
        ("t1", "Segmentación de radiografías", "Tesis", "Colaboradora", "Director 1", [0.9, 0.1]),
        ("t2", "Clasificación de imágenes", "Tesis", "Otro colaborador", "Director 1", [0.8, 0.2]),
        ("t3", "Diagnóstico por visión", "Artículo", "Tercera persona", "Autor", [0.7, 0.3]),
    ]
    columns = ["title_id", "title", "source", "person", "role", "embedding"]
    return pl.DataFrame(rows, schema=columns, orient="row").with_columns(
        lab=pl.col("person"),
        model=pl.lit("qwen3.7-text-embedding"),
        dimension=pl.lit(1024),
    )


def test_one_work_backs_one_person_the_most_direct_role() -> None:
    index = prepare_index(shared_work_frame())
    people = recommend(index, rank_titles(index, [1.0, 0.0]), group_by="person", limit=3)
    # The project is represented by its technical lead; the other two people come in through
    # their thesis, and the project does not take all three places.
    evidence = dict(people.select("person", "evidence_title").iter_rows())
    assert evidence == {
        "Responsable": SHARED,
        "Colaboradora": "Segmentación de radiografías",
        "Otro colaborador": "Clasificación de imágenes",
    }
    # With two related works (the project and her thesis), Colaboradora ranks above Responsable,
    # who only has the project.
    assert people["person"].to_list() == ["Colaboradora", "Otro colaborador", "Responsable"]
    assert people["affinity"].n_unique() == 3


def test_a_longer_list_with_the_same_pool_keeps_the_first_rows() -> None:
    # P0..P5 have one work each, from closest to farthest. Deep's three works come after them:
    # less close, but together they weigh more than any single one.
    singles = [(f"s{i}", f"Obra {i}", f"P{i}", [1.0, 0.01 * i]) for i in range(6)]
    deep = [(f"d{i}", f"Fondo {i}", "Deep", [1.0, 0.1 + 0.01 * i]) for i in range(3)]
    frame = pl.DataFrame(
        singles + deep, schema=["title_id", "title", "person", "embedding"], orient="row"
    ).with_columns(
        source=pl.lit("Artículo"),
        lab=pl.col("person"),
        model=pl.lit("qwen3.7-text-embedding"),
        dimension=pl.lit(1024),
    )
    index = prepare_index(frame)
    ranked = rank_titles(index, [1.0, 0.0])
    short = recommend(index, ranked, group_by="person", limit=3)
    longer = recommend(index, ranked, group_by="person", limit=6, pool=6)
    assert short["person"].to_list() == ["P0", "P1", "P2"]
    assert longer.head(3).equals(short)
    assert longer["affinity"].is_sorted(descending=True)
    # Raising only the limit lets Deep compete, and it takes the first place.
    assert recommend(index, ranked, group_by="person", limit=6)["person"][0] == "Deep"


def test_one_work_backs_one_lab() -> None:
    index = prepare_index(shared_work_frame())
    labs = recommend(index, rank_titles(index, [1.0, 0.0]), group_by="lab", limit=3)
    # The shared project brings in a single lab, its technical lead's; the
    # other two each come in through their own thesis.
    assert dict(labs.select("lab", "evidence_title").iter_rows()) == {
        "Responsable": SHARED,
        "Colaboradora": "Segmentación de radiografías",
        "Otro colaborador": "Clasificación de imágenes",
    }
    assert labs["evidence_title"].to_list().count(SHARED) == 1
    assert labs["affinity"].to_list()[0] == 100
    assert labs["affinity"].to_list()[1] < 100


def test_recommend_returns_empty_for_unknown_group_or_no_links() -> None:
    index = prepare_index(index_frame())
    ranked = rank_titles(index, [1.0, 0.0])
    assert recommend(index, ranked.head(0), group_by="person").is_empty()
    with pytest.raises(ValueError, match="group_by"):
        recommend(index, ranked, group_by="committee")


def test_rank_titles_checks_vector_dimensions() -> None:
    index = prepare_index(index_frame())
    with pytest.raises(ValueError, match="dimension"):
        rank_titles(index, [1.0, 0.0, 0.0])


def test_validate_index_rejects_a_stale_model() -> None:
    index = index_frame().with_columns(model=pl.lit("otro-modelo"))
    with pytest.raises(ValueError, match="not compatible"):
        validate_index(index)


def test_bm25_matches_acronyms_and_hyphenated_terms() -> None:
    scores = bm25_scores(
        "Aplicaciones de seguridad con Man-in-the-Middle para casos de malware",
        Corpus.of(
            [
                "Detección de software malicioso",
                "Análisis de malware en aplicaciones IoT",
                "Man-in-the-Middle malware detection",
            ]
        ),
    )
    assert scores[2] > scores[1] > scores[0]


def test_lexical_variants_match_spanish_and_english_forms() -> None:
    titles = [
        "Clasificación automática de hipertrofia adenoidea en imágenes médicas",
        "A Hybrid Approach for Adenoid Hypertrophy Detection in X-Ray Images",
        *(f"Detección de aplicaciones con redes neuronales {index}" for index in range(40)),
    ]
    corpus = Corpus.of(titles)
    variants = lexical_variants("detección de adenoides", corpus)
    assert variants["adenoides"] == ["adenoidea", "adenoid"]
    scores = bm25_scores("detección de adenoides", corpus)
    assert scores[0] > scores[2]
    assert scores[1] > scores[2]


def test_hybrid_ranking_promotes_literal_match_without_losing_semantic_rank() -> None:
    index = pl.DataFrame(
        {
            "title_id": ["semantic", "exact", "unrelated"],
            "title": [
                "Detección de software malicioso",
                "Man-in-the-Middle malware detection",
                "Robótica móvil",
            ],
            "source": ["Tesis", "Artículo", "Proyecto"],
            "person": ["Asesora A", "Asesor B", "Asesor C"],
            "lab": ["Ciberseguridad", "Ciberseguridad", "Robótica"],
            "embedding": [[1.0, 0.0], [0.8, 0.6], [0.0, 1.0]],
            "model": ["qwen3.7-text-embedding"] * 3,
            "dimension": [1024] * 3,
        }
    )
    ranked = hybrid_rank_titles(
        prepare_index(index),
        "Aplicaciones de seguridad con Man-in-the-Middle para casos de malware",
        [1.0, 0.0],
    )
    assert ranked["title_id"].to_list()[0] == "exact"
    assert ranked["bm25_score"][0] > 0
    assert ranked["semantic_score"][0] < 1


def test_hybrid_ranking_uses_semantic_results_when_bm25_has_no_hits() -> None:
    index = prepare_index(index_frame())
    ranked = hybrid_rank_titles(index, "privacy healthcare", [0.0, 1.0])
    assert ranked["title_id"][0] == "c"
    assert ranked["bm25_score"].sum() == 0


def test_apply_rerank_reorders_candidates_and_keeps_hybrid_tail() -> None:
    ranked = pl.DataFrame(
        {
            "title_id": ["a", "b", "c"],
            "title": ["Título A", "Título B", "Título C"],
            "rank": [1, 2, 3],
            "score": [0.03, 0.02, 0.01],
        }
    )

    result = apply_rerank(ranked, [(1, 0.9), (0, 0.4)])

    assert result["title_id"].to_list() == ["b", "a", "c"]
    assert result["rank"].to_list() == [1, 2, 3]
    assert result["rerank_score"].to_list() == [0.9, 0.4, None]
    # Affinity follows the reranker inside the window and the hybrid ranking outside.
    assert result["score"].to_list() == [0.9, 0.4, 0.01]


def test_apply_rerank_orders_by_relevance_even_if_unsorted() -> None:
    ranked = pl.DataFrame(
        {"title_id": ["a", "b"], "title": ["A", "B"], "rank": [1, 2], "score": [0.03, 0.02]}
    )
    assert apply_rerank(ranked, [(0, 0.2), (1, 0.7)])["title_id"].to_list() == ["b", "a"]


def test_recommend_follows_the_reranked_order() -> None:
    index = prepare_index(index_frame())
    ranked = rank_titles(index, [1.0, 0.0])
    # By similarity, "Seguridad con malware" (Ciberseguridad) comes first; the reranker
    # prefers "Robótica móvil" and its lab must move up.
    robotics = ranked["title_id"].to_list().index("c")
    window = [(robotics, 0.95)] + [
        (i, 0.5 - i / 100) for i in range(ranked.height) if i != robotics
    ]
    reranked = apply_rerank(ranked, window)
    labs = recommend(index, reranked, group_by="lab")
    assert labs["lab"].to_list()[0] == "Robótica"
    assert labs["affinity"].to_list()[0] == 100
    people = recommend(index, reranked, group_by="person")
    assert people["person"].to_list()[0] == "Asesor C"


def test_prepare_index_rejects_vectors_of_different_lengths() -> None:
    index = index_frame().with_columns(
        embedding=pl.Series([[1.0, 0.0], [1.0, 0.0], [0.8, 0.6, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    )
    with pytest.raises(ValueError, match="same dimension"):
        prepare_index(index)


def test_prepare_index_keeps_links_without_vectors() -> None:
    index = prepare_index(index_frame())
    # Links do not carry the vectors: those live once, normalized.
    assert "embedding" not in index.links.columns
    assert index.links.height == 5
    assert index.unit_vectors.shape == (4, 2)
    assert index.unit_vectors.dtype.name == "float32"
    assert (abs((index.unit_vectors**2).sum(axis=1) - 1) < 1e-6).all()


def test_lexical_variants_need_the_same_beginning() -> None:
    corpus = Corpus.of(
        ["Alineación de ontologías", "Una ontologia de dominio", "Ontological engineering"]
        + ["Detection of fake news", "Deteccion de rostros"] * 3
    )
    variants = lexical_variants("odontologia y deteccions", corpus)
    # Similar letters, but another word: not a variant.
    assert "odontologia" not in variants
    assert set(variants["deteccions"]) >= {"detection", "deteccion"}


def test_uncovered_words_are_the_ones_no_title_mentions() -> None:
    corpus = Corpus.of(["Detección de malware con aprendizaje profundo", "Deep learning"] * 3)
    idea = "deep learning para odontología y detección de malwares, quiero algo"
    variants = lexical_variants(idea, corpus)
    # "malwares" has the variant "malware"; "quiero" and "algo" are filler.
    assert uncovered_words(idea, corpus, variants) == ["odontologia"]


def test_a_lab_keeps_its_most_direct_member_of_a_work() -> None:
    rows = [
        ("w", "Obra compartida", "Proyecto", "Colab X", "Colaborador", "X", [1.0, 0.0]),
        ("w", "Obra compartida", "Proyecto", "Resp X", "Responsable técnico", "X", [1.0, 0.0]),
        ("w", "Obra compartida", "Proyecto", "Autor Y", "Autor", "Y", [1.0, 0.0]),
    ]
    columns = ["title_id", "title", "source", "person", "role", "lab", "embedding"]
    frame = pl.DataFrame(rows, schema=columns, orient="row").with_columns(
        model=pl.lit("qwen3.7-text-embedding"), dimension=pl.lit(1024)
    )
    index = prepare_index(frame)
    labs = recommend(index, rank_titles(index, [1.0, 0.0]), group_by="lab", limit=1)
    # X's technical lead is the most direct role: X represents the work, not Y.
    assert labs["lab"].to_list() == ["X"]
    # Everyone who took part is named, the other lab's author too: it is also their work.
    everyone = ["Resp X", "Autor Y", "Colab X"]
    assert labs["evidence_people"].to_list() == [everyone]
    assert labs["related_people"].to_list() == [[everyone]]


def depth_frame() -> pl.DataFrame:
    """One person with a single very close work and another with three slightly less close."""
    rows = [
        ("u", "Detección de cáncer de mama", "Artículo", "Una obra", [1.0, 0.0]),
        ("d1", "Mamografías con redes profundas", "Tesis", "De fondo", [0.97, 0.243]),
        ("d2", "Clasificación de tumores", "Tesis", "De fondo", [0.95, 0.312]),
        ("d3", "Segmentación de lesiones", "Proyecto", "De fondo", [0.93, 0.367]),
    ]
    columns = ["title_id", "title", "source", "person", "embedding"]
    return pl.DataFrame(rows, schema=columns, orient="row").with_columns(
        lab=pl.col("person"), model=pl.lit("qwen3.7-text-embedding"), dimension=pl.lit(1024)
    )


def test_depth_puts_who_works_the_topic_above_a_single_close_work() -> None:
    index = prepare_index(depth_frame())
    people = recommend(index, rank_titles(index, [1.0, 0.0]), group_by="person")
    # "Una obra" has the most similar title, but "De fondo" has three related works.
    assert people["person"].to_list() == ["De fondo", "Una obra"]
    related = people.filter(pl.col("person") == "De fondo")["related"][0].to_list()
    assert related == [
        "Tesis · Mamografías con redes profundas",
        "Tesis · Clasificación de tumores",
        "Proyecto · Segmentación de lesiones",
    ]


def test_depth_does_not_let_weak_works_beat_a_very_close_one() -> None:
    ranked = pl.DataFrame(
        {
            "title_id": ["fuerte", "flojo1", "flojo2"],
            "title": ["Muy afín", "Algo afín", "Algo afín 2"],
            "rank": [1, 2, 3],
            "score": [0.95, 0.5, 0.49],
        }
    )
    frame = pl.DataFrame(
        {
            "title_id": ["fuerte", "flojo1", "flojo2"],
            "title": ["Muy afín", "Algo afín", "Algo afín 2"],
            "source": ["Tesis"] * 3,
            "person": ["Una obra", "Dos flojas", "Dos flojas"],
            "lab": ["A", "B", "B"],
            "embedding": [[1.0, 0.0]] * 3,
            "model": ["qwen3.7-text-embedding"] * 3,
            "dimension": [1024] * 3,
        }
    )
    people = recommend(prepare_index(frame), ranked, group_by="person")
    # 0.95 against 0.50 + 0.49 / 2: the very close work stays on top.
    assert people["person"].to_list() == ["Una obra", "Dos flojas"]


def test_one_work_on_the_topic_beats_several_that_only_touch_it() -> None:
    # The reranker's real scores for «personas sordas»: an app for deaf people against three
    # works on voices. As they are, the three add up to more (1.27 against 0.88).
    titles = ["App para personas sordas", "Voces uno", "Voces dos", "Voces tres"]
    ids = ["app", "v1", "v2", "v3"]
    frame = pl.DataFrame(
        {
            "title_id": ids,
            "title": titles,
            "source": ["Proyecto"] * 4,
            "person": ["Una obra", "Tres vagas", "Tres vagas", "Tres vagas"],
            "lab": ["A", "B", "B", "B"],
            "embedding": [[1.0, 0.0]] * 4,
            "model": ["qwen3.7-text-embedding"] * 4,
            "dimension": [1024] * 4,
        }
    )
    ranked = pl.DataFrame(
        {"title_id": ids, "title": titles, "rank": [1, 2, 3, 4], "score": [0.88, 0.73, 0.72, 0.71]}
    )
    people = recommend(prepare_index(frame), ranked, group_by="person")
    assert people["person"].to_list() == ["Una obra", "Tres vagas"]


def test_a_title_opposite_to_the_idea_adds_no_depth() -> None:
    frame = index_frame().with_columns(person=pl.col("person").fill_null("Persona opuesta"))
    index = prepare_index(frame)
    people = recommend(index, rank_titles(index, [1.0, 0.0]), group_by="person", limit=10)
    scores = dict(people.select("person", "score").iter_rows())
    # Their only title has cosine -1: an even power must not turn it into a perfect one.
    assert scores["Persona opuesta"] == 0


def test_related_works_are_at_most_five() -> None:
    rows = [(f"t{i}", f"Título {i}", "Artículo", "Prolífica", [1.0, i / 100]) for i in range(8)]
    frame = pl.DataFrame(
        rows, schema=["title_id", "title", "source", "person", "embedding"], orient="row"
    ).with_columns(lab=pl.lit("L"), model=pl.lit("qwen3.7-text-embedding"), dimension=pl.lit(1024))
    index = prepare_index(frame)
    people = recommend(index, rank_titles(index, [1.0, 0.0]), group_by="person")
    assert people["evidence_count"][0] == 8
    assert len(people["related"][0]) == 5


def test_a_work_listed_twice_counts_once() -> None:
    rows = [
        ("a", "SISTEMA PARA DETECTAR CÁNCER.", "Proyecto", "Repetida", [1.0, 0.0]),
        ("b", "Sistema para detectar cancer", "Proyecto", "Repetida", [0.99, 0.141]),
        ("b2", "Sistema para-detectar cancer", "Congreso", "Repetida", [0.98, 0.199]),
        ("c", "Otra obra afín", "Tesis", "Repetida", [0.9, 0.436]),
        # Two different works, slightly less close than the repeated project.
        ("r1", "Clasificación de tumores", "Tesis", "Rival", [0.995, 0.0999]),
        ("r2", "Mamografías con redes profundas", "Artículo", "Rival", [0.97, 0.243]),
    ]
    frame = pl.DataFrame(
        rows, schema=["title_id", "title", "source", "person", "embedding"], orient="row"
    ).with_columns(
        lab=pl.col("person"), model=pl.lit("qwen3.7-text-embedding"), dimension=pl.lit(1024)
    )
    index = prepare_index(frame)
    people = recommend(index, rank_titles(index, [1.0, 0.0]), group_by="person")
    repeated = people.filter(pl.col("person") == "Repetida").row(0, named=True)
    # The same project spelled three ways (case, accents, hyphen) is one work: two related
    # works, not four.
    assert repeated["evidence_count"] == 2
    assert len(repeated["related"]) == 2
    # And it does not inflate the order: Repetida scores 1.0 + 0.9/2 = 1.45 and Rival
    # 0.995 + 0.97/2 = 1.48.
    # If the copies added up, Repetida would score 1.74 and end up on top.
    assert people["person"].to_list() == ["Rival", "Repetida"]


def test_related_works_show_their_year_when_known() -> None:
    frame = pl.DataFrame(
        {
            "title_id": ["a", "b"],
            "title": ["Detección de tumores", "Clasificación de imágenes"],
            "source": ["Artículo", "Tesis"],
            "person": ["Asesora"] * 2,
            "lab": ["L"] * 2,
            "year": [2024, None],
            "embedding": [[1.0, 0.0], [0.9, 0.436]],
            "model": ["qwen3.7-text-embedding"] * 2,
            "dimension": [1024] * 2,
        },
        schema_overrides={"year": pl.Int32},
    )
    index = prepare_index(frame)
    person = recommend(index, rank_titles(index, [1.0, 0.0]), group_by="person").row(0, named=True)
    # The thesis has no year in the catalog: no parentheses.
    assert list(person["related"]) == [
        "Artículo · Detección de tumores (2024)",
        "Tesis · Clasificación de imágenes",
    ]


def test_prepare_index_rejects_vectors_narrower_than_the_model() -> None:
    # Caught when the index is loaded, before a search pays to embed an idea it cannot use.
    narrow = index_frame()
    with pytest.raises(ValueError, match="model.s dimension"):
        index_module.prepare_index(narrow)
