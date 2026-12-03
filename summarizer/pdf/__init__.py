"""Printable PDFs of summaries and transcripts, shared by every interface.

``markup.py`` turns the Markdown into Typst, ``diagrams.py`` has Pele draw its
Mermaid diagrams as SVG, ``template.typ`` lays it out with the paper, margins
and fonts of the ``pdf:`` block of summarizer.yaml (checked by ``settings.py``),
and the ``typst`` package compiles it in process: no LaTeX, browser or system
library involved.
All of it comes with the optional extra: ``pip install "martino-summarize[pdf]"``
(Pele only where its JavaScript engine has wheels; elsewhere diagrams print as
source).
"""

from __future__ import annotations

import re
import tempfile
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple

from ..exceptions import SummarizerError
from .settings import check_settings

INSTALL_HINT = 'PDF export needs the pdf extra: pip install "martino-summarize[pdf]"'

_TEMPLATE = Path(__file__).with_name("template.typ")
# Saved summaries (CLI, Streamlit history, Telegram .md files) start with this header.
_SAVED_HEADER_RE = re.compile(r"\A# Summary for: (?P<source>[^\n]*)\n+(?:Generated on: (?P<date>[^\n]*)\n+)?")


class PdfExportError(SummarizerError):
    """No PDF could be made: the pdf extra is missing or Typst rejected the document."""


@lru_cache(maxsize=1)
def pdf_available() -> bool:
    try:
        import markdown_it  # noqa: F401
        import typst  # noqa: F401
    except ImportError:
        return False
    return True


def render_pdf(
    text: str,
    *,
    kind: str = "summary",
    title: Optional[str] = None,
    source: Optional[str] = None,
    style: Optional[str] = None,
    model: Optional[str] = None,
    generated_at: Optional[datetime] = None,
    settings: Optional[Mapping[str, Any]] = None,
) -> bytes:
    """Lay out a summary (Markdown) or a transcript (plain text) as a PDF.

    The title is ``title``, else the one the summary opens with (see
    ``markup._take_title``), else the source. ``style`` is the summary style
    shown above the title. ``settings`` is the pdf: block of summarizer.yaml.
    """
    if not pdf_available():
        raise PdfExportError(INSTALL_HINT)
    import typst

    document = typst_document(
        text,
        kind=kind,
        title=title,
        source=source,
        style=style,
        model=model,
        generated_at=generated_at,
        settings=settings,
    )
    # An empty root: even a converter bug could not make Typst read a file.
    with tempfile.TemporaryDirectory(prefix="summarize-pdf-") as root:
        try:
            return typst.compile(document.encode("utf-8", "replace"), root=root, font_paths=_fonts())
        except typst.TypstError as exc:
            raise PdfExportError(f"Could not lay out the PDF: {exc.message}") from exc


def typst_document(
    text: str,
    *,
    kind: str = "summary",
    title: Optional[str] = None,
    source: Optional[str] = None,
    style: Optional[str] = None,
    model: Optional[str] = None,
    generated_at: Optional[datetime] = None,
    settings: Optional[Mapping[str, Any]] = None,
) -> str:
    """The Typst source that ``render_pdf`` compiles (needs the pdf extra)."""
    if kind not in ("summary", "transcript"):
        raise ValueError(f"Unknown PDF kind: {kind}")
    from .markup import content, summary_to_typst, transcript_to_typst, typst_value

    checked = typst_value(check_settings(settings))  # before Pele draws anything, to fail fast

    if kind == "transcript":
        heading, body = None, transcript_to_typst(text)
    else:
        heading, body = summary_to_typst(text)

    source = (source or "").strip() or None
    source_url = source if source and source.lower().startswith(("http://", "https://")) else None
    title = (title or "").strip() or heading
    title_url = None
    meta = []
    if title is None and source:
        title, title_url = _display_source(source), source_url
    elif source:
        meta.append({"label": "Source", "value": _display_source(source), "url": source_url})
    meta.append({"label": "Date", "value": f"{generated_at or datetime.now():%Y-%m-%d %H:%M}", "url": None})
    if model:
        meta.append({"label": "Model", "value": model, "url": None})

    header = {
        "kind": typst_value(kind),
        "kicker": typst_value(style or kind.capitalize()),
        "title": content(title or kind.capitalize()),
        "title-url": typst_value(title_url),
        "meta": typst_value(meta),
    }
    arguments = ", ".join(f"{key}: {value}" for key, value in header.items())
    return f"#let settings = {checked}\n{_template()}\n#show: summary-doc.with({arguments})\n\n{body}\n"


def parse_saved_summary(text: str) -> Tuple[str, Optional[str], Optional[datetime]]:
    """Split a saved summary into (body, source, generated_at)."""
    text = (text or "").replace("\r\n", "\n")
    match = _SAVED_HEADER_RE.match(text)
    if not match:
        return text, None, None
    generated_at = None
    if match["date"]:
        try:
            generated_at = datetime.strptime(match["date"].strip(), "%Y-%m-%d %H:%M:%S")
        except ValueError:
            pass
    return text[match.end():], match["source"].strip() or None, generated_at


def _display_source(source: str) -> str:
    if re.match(r"https?://", source, re.IGNORECASE):
        return re.sub(r"^https?://(www\.)?", "", source, flags=re.IGNORECASE).rstrip("/")
    return re.split(r"[\\/]", source.rstrip("\\/"))[-1] or source


@lru_cache(maxsize=1)
def _template() -> str:
    return _TEMPLATE.read_text(encoding="utf-8")


@lru_cache(maxsize=1)
def _fonts():
    """Scanning system fonts costs ~100 ms, so it happens once per process."""
    import typst

    return typst.Fonts()
