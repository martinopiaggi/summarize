"""Printable PDFs: Markdown → Typst conversion, rendering, CLI and HTTP API."""

import base64
import json
import re
import sys
import zlib
from datetime import datetime
from unittest.mock import patch

import pytest

import summarizer.pdf as pdf_module
from summarizer.pdf import INSTALL_HINT, PdfExportError, parse_saved_summary

needs_typst = pytest.mark.skipif(not pdf_module.pdf_available(), reason="pdf extra not installed")


@pytest.fixture
def markup():
    """The Markdown converter, which needs markdown-it-py from the pdf extra."""
    return pytest.importorskip("summarizer.pdf.markup")

# Typst syntax a summary might contain, by accident or by prompt injection.
HOSTILE = (
    '#read("secret.txt") $x^2$ @ref <label> // not a comment /* nor this */ '
    '] [ \\ #import "@preview/x:1.0.0": * ")#read("secret.txt")#(" `#eval("1")`'
)

RICH = """00:00:00 - https://www.youtube.com/watch?v=abc&t=0

**TITLE**
Inside the "Monkey" Mind

**IDEAS**
- A *point* with **bold** and https://example.com/a_(b).
  - nested
- two

3. three
4. four

| Metric | Value |
|:-------|------:|
| weeks | 4,680 |

> A quote.

```python
print("hi")
```

```mermaid
graph LR
  A --> B
```

---

Text with `code`, [a link](https://example.com), ~~strike~~, 你好, مرحبا, 🐒 and <br> a break.
"""


# ── conversion ───────────────────────────────────────────────────────────────


def test_string_literals_escape_everything_typst_could_read_as_syntax(markup):
    assert markup.string('a"b\\c\nd\te\x1b') == '"a\\"b\\\\c\\nd\\te\\u{1b}"'
    assert markup.typst_value({"label": "x", "url": None}) == '(label: "x", url: none)'
    assert markup.typst_value(["a"]) == '("a", )'
    assert markup.typst_value([]) == "()" and markup.typst_value({}) == "(:)"
    with pytest.raises(ValueError):
        markup.typst_value({"bad key": 1})


def test_structure_becomes_typst_elements(markup):
    title, body = markup.summary_to_typst(RICH)
    assert title == 'Inside the "Monkey" Mind'
    assert "#chunk(" not in body  # a lone chunk header says nothing
    assert '#block(sticky: true)[#strong[#"IDEAS"]]' in body
    assert "#list(tight: true, " in body and "#enum(tight: true, start: 3, " in body
    assert '#link("https://example.com/a_(b)")#"."' in body  # sentence period left out
    assert "align: (left, right,)" in body and "table.header(" in body
    assert '#quote(block: true)[#"A quote."]' in body
    assert '#raw(block: true, lang: "python", "print(\\"hi\\")")' in body
    assert "#mermaid(" in body and "#line(length: 100%)" in body
    assert '#raw("code")' in body and '#strike[#"strike"]' in body
    assert body.count("#linebreak()") >= 1  # <br> and single newlines break lines


def test_straight_quotes_become_smart_quotes(markup):
    _, body = markup.summary_to_typst("He said \"hi\" and it's fine.")
    assert body == '#"He said "#smartquote()#"hi"#smartquote()#" and it"#smartquote(double: false)#"s fine."'


def test_titles_come_only_from_unambiguous_openings(markup):
    title_of = lambda text: markup.summary_to_typst(text)[0]  # noqa: E731
    assert title_of("# Heading\n\nBody") == "Heading"
    assert title_of("**TITLE**\n\nOn the next paragraph\n\nBody") == "On the next paragraph"
    assert title_of("**Title:** Same line\n\nBody") == "Same line"
    assert title_of("**A bold opening line**\n\nBody") == "A bold opening line"
    assert title_of("**What is a question?**\n\nAn answer.") is None  # Q&A style
    assert title_of("## A section\n\nBody") is None
    long_line = "word " * 40
    title, body = markup.summary_to_typst(f"**TITLE**\n\n{long_line}")
    assert title is None and "TITLE" in body and long_line.strip() in body  # nothing dropped
    two_parts = "00:00:00 - https://youtu.be/x&t=0\n\n# One\n\n00:10:00 - https://youtu.be/x&t=600\n\n# Two"
    title, body = markup.summary_to_typst(two_parts)
    assert title is None and body.count("#chunk(") == 2
    assert '"https://youtu.be/x?t=600"' in body  # the pipeline's "&t=" on a query-less URL


def test_an_answer_cut_off_inside_a_fence_does_not_swallow_the_next(markup, monkeypatch):
    # A chunk whose answer hit the token limit mid-diagram, as in real summaries.
    monkeypatch.setattr(markup, "mermaid_svg", lambda code: None)
    summary = (
        "00:00:00 - https://youtu.be/x&t=0\n\n```mermaid\ngraph TD\n  A --> B\n  P\n\n"
        "00:10:00 - https://youtu.be/x&t=600\n\nSecond part.\n\n```python\nprint(1)\n```"
    )
    _, body = markup.summary_to_typst(summary)
    assert body.count("#chunk(") == 2 and '#"Second part."' in body
    assert '#raw(block: true, lang: "python", "print(1)")' in body


def test_chunk_headers_are_only_top_level_timestamps(markup):
    _, body = markup.summary_to_typst("Intro\n\n- 00:12:00\n- item\n\n> 00:13:00")
    assert "#chunk(" not in body and '#"00:12:00"' in body


def test_only_web_links_are_clickable(markup):
    _, body = markup.summary_to_typst("[a](file:///etc/passwd) [b](javascript:alert(1)) [c](https://ok.example)")
    assert body.count("#link(") == 1 and '#link("https://ok.example")' in body


def test_mermaid_link_draws_the_same_diagram_on_mermaid_live(markup):
    code = "graph TD\n  A[Start] --> B[End]"
    _, body = markup.summary_to_typst(f"```mermaid\n{code}\n```")
    url = body.split('url: "')[1].split('"')[0]
    assert url.startswith("https://mermaid.live/view#pako:")
    packed = url.split("pako:")[1]
    state = json.loads(zlib.decompress(base64.urlsafe_b64decode(packed + "=" * (-len(packed) % 4))))
    assert state == {"code": code, "mermaid": "{}"}


def test_pele_css_becomes_plain_values_typst_can_draw():
    from summarizer.pdf.diagrams import resolve_css

    svg = (
        '<svg style="--_bg:var(--pele-bg,#fff);--_a:var(--pele-surface-alt,#e6e6e6);'
        'font-family:var(--pele-font,sans-serif)">'
        '<rect fill="var(--_a)"/><rect fill="color-mix(in srgb,var(--_a) 50%,var(--_bg))"/>'
        '<text fill="var(--undeclared)">x</text></svg>'
    )
    resolved = resolve_css(svg)
    assert "var(" not in resolved and "color-mix" not in resolved
    assert '<rect fill="#e6e6e6"/>' in resolved and '<rect fill="#f2f2f2"/>' in resolved  # 50% with white
    assert "font-family:sans-serif" in resolved  # which Typst draws in the font of the text around
    assert '<text fill="currentColor">' in resolved


def test_diagrams_print_as_source_without_pele_or_when_it_fails(monkeypatch):
    import types

    from summarizer.pdf import diagrams

    monkeypatch.setitem(sys.modules, "mermaidx", None)  # not installed on this platform
    assert diagrams.mermaid_svg("graph LR\n  A --> B") is None

    def syntax_error(code, backend):
        raise RuntimeError("Pele rendering failed: PeleError: Parse error on line 2:\n  subclass A\n--^")

    monkeypatch.setitem(sys.modules, "mermaidx", types.SimpleNamespace(render=syntax_error))
    assert diagrams.mermaid_svg("graph LR\n  subclass A") is None


def test_drawn_diagrams_reach_the_template(markup, monkeypatch):
    fence = "```mermaid\ngraph LR\n  A --> B\n```"
    monkeypatch.setattr(markup, "mermaid_svg", lambda code: '<svg id="d"/>')
    assert markup.summary_to_typst(fence)[1].endswith('svg: "<svg id=\\"d\\"/>")')
    monkeypatch.setattr(markup, "mermaid_svg", lambda code: None)
    assert markup.summary_to_typst(fence)[1].endswith("svg: none)")


def test_transcript_lines_keep_their_timestamps_apart(markup):
    body = markup.transcript_to_typst("00:00:01 Hello there\n\nno stamp\n")
    assert body == '#stamp("00:00:01")#"Hello there"\n\n#"no stamp"'


def test_document_header_shows_source_style_and_model(markup):
    doc = pdf_module.typst_document(
        "Body",
        source="https://www.youtube.com/watch?v=abc",
        style="Distill Wisdom",
        model="openai/gpt-oss-120b",
        generated_at=datetime(2026, 1, 2, 3, 4),
    )
    header = doc.rsplit("#show: summary-doc.with(", 1)[1].split("\n")[0]
    # No title of its own: the source becomes the title and links to the video.
    assert '[#"youtube.com/watch?v=abc"]' in header
    assert 'title-url: "https://www.youtube.com/watch?v=abc"' in header
    assert 'kicker: "Distill Wisdom"' in header and '"2026-01-02 03:04"' in header
    assert '"openai/gpt-oss-120b"' in header
    with pytest.raises(ValueError):
        pdf_module.typst_document("x", kind="poster")


def test_saved_summary_header_is_split_off():
    body, source, when = parse_saved_summary(
        "# Summary for: https://youtu.be/abc\r\n\r\nGenerated on: 2026-01-02 03:04:05\r\n\r\nThe summary"
    )
    assert (body, source, when) == ("The summary", "https://youtu.be/abc", datetime(2026, 1, 2, 3, 4, 5))
    assert parse_saved_summary("# A title\n\ntext") == ("# A title\n\ntext", None, None)


# ── rendering ────────────────────────────────────────────────────────────────


@needs_typst
def test_rich_summary_and_transcript_render():
    pdf = pdf_module.render_pdf(RICH, source="https://youtu.be/abc", style="Distill Wisdom", model="m")
    assert pdf.startswith(b"%PDF-")
    transcript = pdf_module.render_pdf("00:00:01 Hello\n00:00:05 World", kind="transcript", source="clip.mp4")
    assert transcript.startswith(b"%PDF-")


@needs_typst
def test_summary_text_cannot_run_typst_code(tmp_path, monkeypatch):
    # Were the text evaluated, Typst would fail to read the file (the root is an
    # empty temporary folder) or choke on the unbalanced brackets.
    (tmp_path / "secret.txt").write_text("TOP SECRET", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    for text in (HOSTILE, f"# {HOSTILE}\n\n- {HOSTILE}\n\n| {HOSTILE} |\n|---|\n| x |"):
        pdf = pdf_module.render_pdf(text, title=HOSTILE, source=HOSTILE, style=HOSTILE, model=HOSTILE)
        assert pdf.startswith(b"%PDF-") and b"TOP SECRET" not in pdf


@needs_typst
def test_pdf_title_metadata_uses_the_summary_title():
    pdf = pdf_module.render_pdf("# Main title\n\n## Part one\n\nText", source="https://youtu.be/abc")
    assert b"Main title" in pdf and b"/Outlines" in pdf  # heading bookmarks


@needs_typst
def test_pele_draws_mermaid_into_the_pdf():
    pytest.importorskip("mermaidx")
    from summarizer.pdf.diagrams import mermaid_svg

    svg = mermaid_svg("graph LR\n  A[#import x and #read y] -->|// not a comment| B[Done]")
    assert svg.startswith("<svg") and "<text" in svg
    assert "var(" not in svg and "<foreignObject" not in svg
    assert mermaid_svg("graph TD\n  subclass A,B animal") is None  # a syntax error prints as source
    # The SVG text holds Typst syntax, yet it only reaches Typst as a string literal.
    pdf = pdf_module.render_pdf("```mermaid\ngraph LR\n  A[#import x and #read y] -->|// not a comment| B[Done]\n```")
    assert pdf.startswith(b"%PDF-")


def test_missing_extra_is_reported_with_the_install_command(monkeypatch):
    monkeypatch.setattr(pdf_module, "pdf_available", lambda: False)
    with pytest.raises(PdfExportError, match="pdf extra"):
        pdf_module.render_pdf("x")


# ── pdf: settings in summarizer.yaml ─────────────────────────────────────────


def test_settings_default_to_the_built_in_look(markup):
    from summarizer.pdf.settings import DEFAULTS

    assert pdf_module.check_settings(None) == pdf_module.check_settings({}) == DEFAULTS
    assert pdf_module.typst_document("Body").startswith(
        '#let settings = (paper: "a4", margin: (top: 2.2cm, bottom: 2.5cm, left: 2.3cm, right: 2.3cm), '
        'font: "Libertinus Serif", mono-font: "DejaVu Sans Mono", font-size: 10.5pt, line-spacing: 0.62em, '
        "justify: true)\n"
    )


@needs_typst
def test_settings_take_the_spellings_people_write():
    layout = pdf_module.check_settings(
        {
            "paper": "Letter",
            "margin": {"x": "2cm", "left": "3 cm", "y": "1in"},
            "font_size": "12pt",
            "font": "libertinus serif",
            "justify": False,
        }
    )
    assert layout["paper"] == "us-letter" and layout["font-size"] == "12pt"
    assert layout["margin"] == {"top": "1in", "bottom": "1in", "left": "3cm", "right": "2cm"}  # left beats x
    assert layout["font"] == "Libertinus Serif" and layout["justify"] is False
    assert set(pdf_module.check_settings({"margin": "1.5cm"})["margin"].values()) == {"1.5cm"}


@needs_typst
@pytest.mark.parametrize(
    "settings, message",
    [
        ("big", "pdf: must hold settings"),
        ({"fontsize": "11pt"}, "pdf.fontsize: is not a setting (did you mean font-size?)"),
        ({"mainfont": "Inter"}, "pdf.mainfont: is not a setting (did you mean font?)"),  # Pandoc's name
        ({"font-size": 11}, "pdf.font-size: 11 needs a unit, e.g. 11pt"),
        ({"font-size": "0pt"}, "pdf.font-size: must be more than 0"),
        ({"line-spacing": "1.5"}, 'pdf.line-spacing: "1.5" is not a length'),
        ({"margin": {"middle": "1cm"}}, "pdf.margin.middle: is not a side"),
        ({"margin": {"x": "2,5cm"}}, 'pdf.margin.x: "2,5cm" is not a length'),
        ({"paper": "a44"}, 'pdf.paper: Typst has no paper called "a44"'),
        ({"paper": 'a4") #read("x'}, "pdf.paper: Typst has no paper called"),
        ({"font": "Libertinus"}, 'pdf.font: no font called "Libertinus" on this machine (did you mean Libertinus Serif?)'),
        ({"justify": "yes"}, 'pdf.justify: "yes" is not true or false'),
    ],
)
def test_a_wrong_setting_is_named_with_its_fix(settings, message):
    with pytest.raises(PdfExportError) as error:
        pdf_module.check_settings(settings)
    assert str(error.value).startswith("summarizer.yaml ") and message in str(error.value)


def _page_size(pdf: bytes) -> list:
    return [float(n) for n in re.search(rb"/MediaBox\s*\[([^\]]+)\]", pdf)[1].split()][2:]


@needs_typst
def test_settings_reach_the_page():
    pdf = pdf_module.render_pdf("# Title\n\nText", settings={"paper": "us-letter", "font": "DejaVu Sans Mono"})
    assert _page_size(pdf) == [612, 792]
    assert b"DejaVuSansMono" in pdf and b"Libertinus" not in pdf


@needs_typst
def test_drawn_diagrams_take_the_font_of_the_text():
    pytest.importorskip("mermaidx")
    pdf = pdf_module.render_pdf(
        "```mermaid\ngraph LR\n  A[Start] --> B[Done]\n```", settings={"font": "DejaVu Sans Mono"}
    )
    assert b"DejaVuSansMono" in pdf and b"Libertinus" not in pdf


# ── CLI ──────────────────────────────────────────────────────────────────────


def _run_cli(monkeypatch, *argv):
    from summarizer.__main__ import cli

    monkeypatch.setattr(sys, "argv", ["summarizer", *argv])
    cli()


def _summarize_args(tmp_path, *extra):
    return (
        "--no-config", "--base-url", "https://llm.example/v1", "--model", "m",
        "--source", "https://youtu.be/abc", "--output-dir", str(tmp_path), *extra,
    )


@needs_typst
def test_cli_saves_a_pdf_summary(tmp_path, monkeypatch):
    with patch("summarizer.__main__.main", return_value="# Title\n\nBody") as core:
        _run_cli(monkeypatch, *_summarize_args(tmp_path, "-f", "pdf"))
    core.assert_called_once()
    [saved] = tmp_path.glob("abc_*.pdf")
    assert saved.read_bytes().startswith(b"%PDF-")


def test_cli_refuses_pdf_before_summarizing_without_the_extra(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("summarizer.__main__.pdf_available", lambda: False)
    with patch("summarizer.__main__.main") as core, pytest.raises(SystemExit) as exit_info:
        _run_cli(monkeypatch, *_summarize_args(tmp_path, "-f", "pdf"))
    assert exit_info.value.code == 1 and not core.called
    assert INSTALL_HINT in capsys.readouterr().out


def test_cli_keeps_the_summary_as_markdown_when_layout_fails(tmp_path, monkeypatch):
    monkeypatch.setattr("summarizer.__main__.pdf_available", lambda: True)
    with patch("summarizer.__main__.main", return_value="Body"), patch(
        "summarizer.__main__.render_pdf", side_effect=PdfExportError("boom")
    ), pytest.raises(SystemExit) as exit_info:
        _run_cli(monkeypatch, *_summarize_args(tmp_path, "-f", "pdf"))
    assert exit_info.value.code == 1  # the requested PDF does not exist
    [saved] = tmp_path.glob("abc_*.md")
    from summarizer.output import split_saved_meta
    text, meta = split_saved_meta(saved.read_text(encoding="utf-8"))
    assert text.endswith("Body") and meta["mode"] == "transcript"


def test_cli_checks_the_pdf_settings_before_summarizing(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "summarizer.yaml").write_text("pdf:\n  font-size: 11\n", encoding="utf-8")
    monkeypatch.setattr("summarizer.__main__.pdf_available", lambda: True)
    args = [arg for arg in _summarize_args(tmp_path, "-f", "pdf") if arg != "--no-config"]
    with patch("summarizer.__main__.main") as core, pytest.raises(SystemExit) as exit_info:
        _run_cli(monkeypatch, *args)
    assert exit_info.value.code == 1 and not core.called
    assert "pdf.font-size: 11 needs a unit" in capsys.readouterr().out


@needs_typst
def test_cli_pdf_subcommand_prints_saved_summaries(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # no summarizer.yaml: the built-in layout
    saved = tmp_path / "watch_20260101_120000.md"
    saved.write_text("# Summary for: https://youtu.be/abc\n\nGenerated on: 2026-01-01 12:00:00\n\nBody", encoding="utf-8")
    with pytest.raises(SystemExit) as exit_info:
        _run_cli(monkeypatch, "pdf", str(saved))
    assert exit_info.value.code == 0
    assert saved.with_suffix(".pdf").read_bytes().startswith(b"%PDF-")

    with pytest.raises(SystemExit) as exit_info:
        _run_cli(monkeypatch, "pdf", str(saved), str(tmp_path / "missing.md"))
    assert exit_info.value.code == 1  # one file failed, the other was still printed


@needs_typst
def test_cli_pdf_subcommand_follows_the_pdf_settings(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    config = tmp_path / "summarizer.yaml"
    saved = tmp_path / "talk.md"
    saved.write_text("Body", encoding="utf-8")
    config.write_text("pdf:\n  paper: us-letter\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exit_info:
        _run_cli(monkeypatch, "pdf", str(saved))
    assert exit_info.value.code == 0 and _page_size(saved.with_suffix(".pdf").read_bytes()) == [612, 792]

    config.write_text("pdf:\n  paper: us-leter\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exit_info:
        _run_cli(monkeypatch, "pdf", str(saved), "-o", str(tmp_path / "again.pdf"))
    assert exit_info.value.code == 1 and not (tmp_path / "again.pdf").exists()
    assert 'pdf.paper: Typst has no paper called "us-leter"' in capsys.readouterr().out


def test_cli_pdf_subcommand_output_needs_a_single_input(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exit_info:
        _run_cli(monkeypatch, "pdf", "a.md", "b.md", "-o", str(tmp_path / "x.pdf"))
    assert exit_info.value.code == 1


# ── HTTP API ─────────────────────────────────────────────────────────────────


@pytest.fixture
def client(monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from summarizer.server import app

    monkeypatch.setattr("summarizer.server.load_config_file", lambda: {})  # not the summarizer.yaml of this machine
    return TestClient(app)


@needs_typst
def test_api_returns_a_pdf_named_after_the_source(client):
    response = client.post(
        "/pdf",
        json={
            "markdown": "# Summary for: https://www.youtube.com/watch?v=abc\n\nGenerated on: 2026-01-01 12:00:00\n\nBody",
            "prompt_type": "Summarization",
            "model": "m",
        },
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert response.headers["content-disposition"].startswith('attachment; filename="watch_')
    assert response.content.startswith(b"%PDF-")


def test_api_pdf_errors(client):
    assert client.post("/pdf", json={"markdown": ""}).status_code == 422
    with patch("summarizer.server.pdf_available", return_value=False):
        response = client.post("/pdf", json={"markdown": "x"})
    assert response.status_code == 501 and response.json()["detail"] == INSTALL_HINT
    with patch("summarizer.server.pdf_available", return_value=True), patch(
        "summarizer.server.render_pdf", side_effect=PdfExportError("Could not lay out the PDF: oops")
    ):
        response = client.post("/pdf", json={"markdown": "x"})
    assert response.status_code == 500 and "oops" in response.json()["detail"]


@needs_typst
def test_api_pdf_follows_the_pdf_settings_of_the_server(client, monkeypatch):
    monkeypatch.setattr("summarizer.server.load_config_file", lambda: {"pdf": {"paper": "us-letter"}})
    response = client.post("/pdf", json={"markdown": "Body"})
    assert response.status_code == 200 and _page_size(response.content) == [612, 792]

    monkeypatch.setattr("summarizer.server.load_config_file", lambda: {"pdf": {"fontsize": "11pt"}})
    response = client.post("/pdf", json={"markdown": "Body"})
    assert response.status_code == 500 and "did you mean font-size?" in response.json()["detail"]
