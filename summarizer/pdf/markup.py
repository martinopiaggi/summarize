"""Turn summary Markdown (or a plain transcript) into Typst markup.

User text never becomes Typst syntax: every piece of it is emitted as a
string literal (``#"..."``), so nothing in a summary can run Typst code.
Structure becomes calls to Typst's own elements (heading, list, table...)
plus three helpers defined by ``template.typ``: ``chunk``, ``mermaid`` and
``stamp``.
"""

from __future__ import annotations

import base64
import json
import re
import zlib
from typing import Any, Iterable, List, Optional, Tuple

from markdown_it import MarkdownIt
from markdown_it.tree import SyntaxTreeNode

from .diagrams import mermaid_svg
from .settings import Length

# The pipeline's chunk headers: "00:23:34 - https://youtu.be/...&t=1414" or "00:23:34".
_CHUNK_RE = re.compile(r"^(\d{1,2}:\d{2}:\d{2})(?:\s+-\s+(https?://\S+))?$")
_TRANSCRIPT_LINE_RE = re.compile(r"^(\d{1,2}:\d{2}:\d{2})\s+(.*)$")
_URL_RE = re.compile(r"https?://[^\s<>\"'`]+")
_QUOTE_RE = re.compile(r"(\"|')")
_TITLE_LABEL_RE = re.compile(r"title:?", re.IGNORECASE)
_TITLE_MAX_CHARS = 160
_QUESTION_MARKS = ("?", "\uff1f", "\u061f")
_URL_TRAILERS = ".,;:!?*_~"
_LINK_SCHEMES = ("http://", "https://", "mailto:")
_BREAK_TAG_RE = re.compile(r"^<br\s*/?>$", re.IGNORECASE)
_TAG_RE = re.compile(r"<[^>]*>")
_ESCAPE_RE = re.compile(r'[\\"\x00-\x1f\x7f]')
_ESCAPES = {"\\": "\\\\", '"': '\\"', "\n": "\\n", "\r": "\\r", "\t": "\\t"}
_ALIGNMENTS = {"text-align:left": "left", "text-align:center": "center", "text-align:right": "right"}
_KEY_RE = re.compile(r"^[a-z][a-z-]*$")

# LLM output often relies on single newlines, so they are kept as line breaks.
_PARSER = MarkdownIt("commonmark", {"html": True}).enable(["table", "strikethrough"])


def string(text: str) -> str:
    """A Typst string literal: the only form in which user text enters a document."""
    escaped = _ESCAPE_RE.sub(lambda m: _ESCAPES.get(m.group(), f"\\u{{{ord(m.group()):x}}}"), text)
    return f'"{escaped}"'


def content(text: str) -> str:
    """A Typst content block holding ``text`` as prose (with typographic quotes)."""
    return f"[{_prose(text)}]"


def typst_value(value: Any) -> str:
    """Serialize None, bools, strings, checked lengths, lists and dicts as Typst literals."""
    if value is None:
        return "none"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, Length):
        return str(value)
    if isinstance(value, str):
        return string(value)
    if isinstance(value, (list, tuple)):
        return "(" + "".join(f"{typst_value(item)}, " for item in value) + ")"
    if isinstance(value, dict):
        if not value:
            return "(:)"
        if not all(_KEY_RE.match(key) for key in value):
            raise ValueError(f"Not a Typst identifier among {list(value)}")
        return "(" + ", ".join(f"{key}: {typst_value(item)}" for key, item in value.items()) + ")"
    raise TypeError(f"Cannot pass {type(value).__name__} to Typst")


def summary_to_typst(markdown: str) -> Tuple[Optional[str], str]:
    """Convert a summary into (title, body); the title is None when it has none.

    The pipeline joins one LLM answer per chunk, each under a timestamp
    header. Every answer is parsed on its own, so one cut off inside a code
    fence cannot swallow the next. A lone header says nothing and is dropped.
    """
    parts = _split_at_chunk_headers(markdown or "")
    if sum(1 for header, _ in parts if header) <= 1:
        blocks = _parse("\n\n".join(text for _, text in parts))
        return _take_title(blocks), _blocks(blocks)
    rendered = []
    for header, text in parts:
        if header:
            time, url = header
            rendered.append(f"#chunk({string(time)}, url: {typst_value(url)})")
        rendered.append(_blocks(_parse(text)))  # every part has its own title
    return None, "\n\n".join(part for part in rendered if part)


def transcript_to_typst(transcript: str) -> str:
    """One paragraph per transcript line, with its timestamp set apart."""
    paragraphs = []
    for line in (transcript or "").splitlines():
        line = line.strip()
        if not line:
            continue
        timed = _TRANSCRIPT_LINE_RE.match(line)
        if timed:
            paragraphs.append(f"#stamp({string(timed[1])})" + _text(timed[2]))
        else:
            paragraphs.append(_text(line))
    return "\n\n".join(paragraphs)


def _split_at_chunk_headers(markdown: str) -> List[Tuple[Optional[Tuple[str, Optional[str]]], str]]:
    """[(header, text)] at each chunk header the pipeline writes between blank lines."""
    lines = markdown.replace("\r\n", "\n").split("\n")
    parts: List[Tuple[Optional[Tuple[str, Optional[str]]], List[str]]] = [(None, [])]
    for index, line in enumerate(lines):
        match = _CHUNK_RE.match(line.strip())
        alone = (index == 0 or not lines[index - 1].strip()) and (index + 1 == len(lines) or not lines[index + 1].strip())
        if match and alone:
            url = match[2]
            if url and "?" not in url and "&" in url:
                url = url.replace("&", "?", 1)  # the pipeline appends "&t=" even to youtu.be/ID
            parts.append(((match[1], url), []))
        else:
            parts[-1][1].append(line)
    return [(header, "\n".join(text)) for header, text in parts]


def _parse(markdown: str) -> List[SyntaxTreeNode]:
    return list(SyntaxTreeNode(_PARSER.parse(markdown)).children)


def _take_title(blocks: List[SyntaxTreeNode]) -> Optional[str]:
    """Remove and return the title a summary opens with, if any.

    That is a ``# Heading``, a bold line on its own that is not a question
    (the Summarization style), or the ``**TITLE**`` label of styles such as
    Distill Wisdom, followed by the title on its line or the next paragraph.
    """
    if not blocks:
        return None
    first = blocks[0]
    if first.type == "heading" and first.tag == "h1":
        del blocks[0]
        return _plain_text(first.children[0].children).strip() or None
    if first.type != "paragraph":
        return None
    inline = _meaningful(first.children[0].children)
    if not inline or inline[0].type != "strong":
        return None
    label = _plain_text(inline[0].children).strip()
    if _TITLE_LABEL_RE.fullmatch(label):
        title, used = _plain_text(inline[1:]).strip(" :\n"), 1
        if not title and len(blocks) > 1 and blocks[1].type == "paragraph":
            title, used = _plain_text(blocks[1].children[0].children).strip(), 2
    elif len(inline) == 1 and not label.endswith(_QUESTION_MARKS):
        title, used = label, 1
    else:
        return None
    if not title or len(title) > _TITLE_MAX_CHARS:
        return None  # too long for a title: it stays in the body
    del blocks[:used]
    return title


# ── blocks ──────────────────────────────────────────────────────────────────


def _blocks(nodes: Iterable[SyntaxTreeNode], tight: bool = False) -> str:
    rendered = (_block(node) for node in nodes)
    return ("\n" if tight else "\n\n").join(part for part in rendered if part)


def _block(node: SyntaxTreeNode) -> str:
    kind = node.type
    if kind == "paragraph":
        return _paragraph(node)
    if kind == "heading":
        return f"#heading(level: {node.tag[1]})[{_inline(node.children[0].children)}]"
    if kind in ("bullet_list", "ordered_list"):
        return _list(node)
    if kind == "blockquote":
        return f"#quote(block: true)[{_blocks(node.children)}]"
    if kind == "fence":
        return _fence(node)
    if kind == "code_block":
        return f"#raw(block: true, {string(node.content.rstrip(chr(10)))})"
    if kind == "hr":
        return "#line(length: 100%)"
    if kind == "table":
        return _table(node)
    if kind == "html_block":
        lines = _TAG_RE.sub("", node.content).strip().splitlines()
        return "#linebreak()".join(_text(line) for line in lines)
    return _text(node.content)


def _paragraph(node: SyntaxTreeNode) -> str:
    inline = node.children[0].children
    body = _inline(inline)
    meaningful = _meaningful(inline)
    if len(meaningful) == 1 and meaningful[0].type == "strong":
        # A bold line alone ("**IDEAS**", a question) labels what follows: keep them together.
        return f"#block(sticky: true)[{body}]"
    return body


def _list(node: SyntaxTreeNode) -> str:
    tight = any(child.hidden for item in node.children for child in item.children)
    args = [f"tight: {typst_value(tight)}"]
    start = node.attrs.get("start")
    if node.type == "ordered_list" and start not in (None, 1):
        args.append(f"start: {int(start)}")
    args += [f"[{_blocks(item.children, tight)}]" for item in node.children]
    function = "enum" if node.type == "ordered_list" else "list"
    return f"#{function}({', '.join(args)})"


def _fence(node: SyntaxTreeNode) -> str:
    info = (node.info or "").split()
    lang = re.sub(r"[^\w+#.-]", "", info[0].lower())[:30] if info else ""
    code = node.content.rstrip("\n")
    if lang == "mermaid":
        svg = typst_value(mermaid_svg(code))
        return f"#mermaid({string(code)}, url: {string(_mermaid_live_url(code))}, svg: {svg})"
    lang_arg = f", lang: {string(lang)}" if lang else ""
    return f"#raw(block: true{lang_arg}, {string(code)})"


def _table(node: SyntaxTreeNode) -> str:
    header: List[SyntaxTreeNode] = []
    rows: List[List[SyntaxTreeNode]] = []
    for section in node.children:
        for row in section.children:
            if section.type == "thead":
                header = list(row.children)
            else:
                rows.append(list(row.children))
    columns = max([len(header)] + [len(row) for row in rows]) or 1
    align = [_ALIGNMENTS.get(str(cell.attrs.get("style", "")), "start") for cell in header]
    align += ["start"] * (columns - len(align))

    def cells(row: List[SyntaxTreeNode]) -> List[str]:
        rendered = [f"[{_inline(cell.children[0].children)}]" if cell.children else "[]" for cell in row]
        return rendered + ["[]"] * (columns - len(rendered))

    parts = [f"columns: {columns}", f"align: ({', '.join(align)},)"]
    if header:
        parts.append(f"table.header({', '.join(cells(header))})")
    for row in rows:
        parts += cells(row)
    return f"#table({', '.join(parts)})"


# ── inline ──────────────────────────────────────────────────────────────────


def _inline(nodes: Iterable[SyntaxTreeNode], autolink: bool = True) -> str:
    out: List[str] = []
    pending: List[str] = []  # adjacent text, joined so URLs are found whole
    for node in nodes:
        if node.type == "text":
            pending.append(node.content)
            continue
        if pending:
            out.append(_text("".join(pending), autolink))
            pending = []
        out.append(_inline_node(node, autolink))
    if pending:
        out.append(_text("".join(pending), autolink))
    return "".join(out)


def _inline_node(node: SyntaxTreeNode, autolink: bool) -> str:
    kind = node.type
    if kind in ("softbreak", "hardbreak"):
        return "#linebreak()"
    if kind == "strong":
        return f"#strong[{_inline(node.children, autolink)}]"
    if kind == "em":
        return f"#emph[{_inline(node.children, autolink)}]"
    if kind == "s":
        return f"#strike[{_inline(node.children, autolink)}]"
    if kind == "code_inline":
        return f"#raw({string(node.content)})"
    if kind == "link":
        return _link(str(node.attrs.get("href", "")), _inline(node.children, autolink=False))
    if kind == "image":
        alt = _plain_text(node.children) or str(node.attrs.get("src", ""))
        return _link(str(node.attrs.get("src", "")), f"#emph[{_text(alt, autolink=False)}]")
    if kind == "html_inline":
        return "#linebreak()" if _BREAK_TAG_RE.match(node.content.strip()) else ""
    if node.children:
        return _inline(node.children, autolink)
    return _text(node.content, autolink)


def _mermaid_live_url(code: str) -> str:
    """A mermaid.live link that draws the diagram.

    The diagram travels in the URL fragment, which browsers never send to a
    server; the encoding is mermaid.live's own (zlib, then URL-safe base64).
    """
    state = json.dumps({"code": code, "mermaid": "{}"})
    packed = base64.urlsafe_b64encode(zlib.compress(state.encode("utf-8"), 9)).decode("ascii").rstrip("=")
    return f"https://mermaid.live/view#pako:{packed}"


def _link(href: str, body: str) -> str:
    if not href.lower().startswith(_LINK_SCHEMES):
        return body  # relative or exotic targets mean nothing on paper
    return f"#link({string(href)})[{body}]" if body else f"#link({string(href)})"


def _text(content: str, autolink: bool = True) -> str:
    if not content:
        return ""
    if not autolink:
        return _prose(content)
    out: List[str] = []
    last = 0
    for match in _URL_RE.finditer(content):
        url = _trim_url(match.group())
        out.append(_prose(content[last : match.start()]))
        out.append(f"#link({string(url)})")
        last = match.start() + len(url)
    out.append(_prose(content[last:]))
    return "".join(out)


def _prose(content: str) -> str:
    """Text whose straight quotes Typst turns into typographic ones."""
    out = []
    for piece in _QUOTE_RE.split(content):
        if piece == '"':
            out.append("#smartquote()")
        elif piece == "'":
            out.append("#smartquote(double: false)")
        elif piece:
            out.append("#" + string(piece))
    return "".join(out)


def _trim_url(url: str) -> str:
    """Drop sentence punctuation and unbalanced closing brackets after a URL."""
    while True:
        trimmed = url.rstrip(_URL_TRAILERS)
        for opener, closer in ("()", "[]"):
            if trimmed.endswith(closer) and trimmed.count(closer) > trimmed.count(opener):
                trimmed = trimmed[:-1]
        if trimmed == url:
            return url
        url = trimmed


def _meaningful(nodes: Iterable[SyntaxTreeNode]) -> List[SyntaxTreeNode]:
    return [node for node in nodes if not (node.type == "text" and not node.content.strip())]


def _plain_text(nodes: Iterable[SyntaxTreeNode]) -> str:
    parts = []
    for node in nodes:
        if node.type in ("softbreak", "hardbreak"):
            parts.append(" ")
        elif node.children:
            parts.append(_plain_text(node.children))
        else:
            parts.append(node.content)
    return "".join(parts)
