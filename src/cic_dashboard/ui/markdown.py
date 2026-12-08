"""Third-party text made safe for st.markdown."""

# Characters Markdown would interpret inside a name or a title.
# "$" too: st.markdown renders $…$ as LaTeX.
MARKDOWN_SPECIAL = str.maketrans({c: f"\\{c}" for c in "\\`*_{}[]<>()#+-.!|~$"})
DOI_PREFIX = "https://doi.org/"


def md_escape(value: object) -> str:
    """Text from the catalog or OpenAlex, safe to embed in `st.markdown`.

    Without escaping, a title such as "*Deep* [learning](https://…)" would render as
    formatting or as a link. Every third-party string that goes into Markdown passes here.
    """
    return str(value).translate(MARKDOWN_SPECIAL)


def doi_link(doi: str | None) -> str | None:
    """A Markdown "[DOI](…)" link, only for a real https://doi.org/ address.

    The DOI comes from OpenAlex: anything else (another scheme or host) is not linked.
    """
    if not doi or not doi.startswith(DOI_PREFIX) or any(c.isspace() or c in "<>" for c in doi):
        return None
    # Angle brackets: DOIs such as 10.1016/0031-3203(95)00098-4 carry parentheses.
    return f"[DOI](<{doi}>)"
