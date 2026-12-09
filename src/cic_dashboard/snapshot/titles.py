"""Presentable titles: the catalog's quotes and footnote marks removed on read."""

import polars as pl

# Un par de comillas que envuelve todo el título, a veces con un punto después:
# «"Robot de dos ruedas".» o «“Robot de dos ruedas”».
WRAPPING_QUOTES = r'^["“”](.*)["“”]\.?$'
# Si la primera comilla de adentro cierra, las de afuera no eran pareja: «"A" contra "B"».
CLOSES_FIRST = r'^[^"“”]*(?:”|[^\s"“”]")'
# Una llamada a nota al pie al final, como «Merger *», «CNNs*» o «"Título"*». Tras una
# sola letra es parte del nombre (el algoritmo A*) y se queda.
FOOTNOTE_MARK = r'(?:\s+|([\p{L}\p{N}]{2}|["”]))\*+$'


def tidy_title(column: str = "title") -> pl.Expr:
    """El título sin las comillas que lo envuelven ni una llamada a nota al pie al final.

    Se limpia al leer y no en la exportación: `title_id` es un hash del título tal cual, así que
    cambiarlo en la instantánea obligaría a volver a calcular sus embeddings. Las comillas
    de adentro, como en «el método "Density Functional Theory"», se quedan.
    """

    def without_footnote(title: pl.Expr) -> pl.Expr:
        return title.str.replace(FOOTNOTE_MARK, "${1}").str.strip_chars()

    # La nota puede ir fuera de las comillas («"Título" *») o dentro («"Merger *"»).
    title = without_footnote(pl.col(column).str.strip_chars())
    inner = title.str.replace(WRAPPING_QUOTES, "${1}").str.strip_chars()
    paired = title.str.contains(WRAPPING_QUOTES) & ~inner.str.contains(CLOSES_FIRST)
    unwrapped = pl.when(paired & (inner != "")).then(inner).otherwise(title)
    return without_footnote(unwrapped).alias(column)


def tidy_titles(frame: pl.DataFrame) -> pl.DataFrame:
    """La tabla con su columna `title`, si la tiene, pasada por tidy_title()."""
    return frame.with_columns(tidy_title()) if "title" in frame.columns else frame
