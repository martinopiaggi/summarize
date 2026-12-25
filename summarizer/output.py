"""Collision-safe files for finished summaries."""

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

# Last line of a saved summary. A comment, so Markdown viewers and the PDF export hide it.
_META_RE = re.compile(r"\s*<!-- summarize: (\{[^\n]*\}) -->\s*\Z")
_SAVED_META = {"style": str, "model": str, "mode": str, "incomplete": bool}


def saved_markdown(source, summary, meta):
    created = meta.get("generated_at") or datetime.now()
    source = re.sub(r"[\r\n]+", " ", source)
    header = f"# Summary for: {source}\n\nGenerated on: {created:%Y-%m-%d %H:%M:%S}\n\n"
    fields = {key: meta[key] for key, kind in _SAVED_META.items() if isinstance(meta.get(key), kind)}
    if not fields:
        return header + summary
    comment = json.dumps(fields, ensure_ascii=False).replace("-", "\\u002d").replace(">", "\\u003e")
    return f"{header}{summary}\n\n<!-- summarize: {comment} -->\n"


def split_saved_meta(text: str) -> tuple:
    """(text without its metadata comment, metadata)."""
    match = _META_RE.search(text)
    if not match:
        return text, {}
    try:
        saved = json.loads(match[1])
    except ValueError:
        return text, {}
    meta = {key: saved[key] for key, kind in _SAVED_META.items() if isinstance(saved.get(key), kind)}
    return text[: match.start()], meta


def save_output(output_dir: str | Path, source: str, content: str | bytes, extension: str) -> Path:
    """Write ``content`` to a new file named after ``source``; never overwrites one.

    ``extension`` includes the dot. The name ends in ``_<date>_<time>`` and carries
    a short hash of the whole source, because many URLs share a last path segment
    (every YouTube link is ``watch``). A counter separates runs in the same second.
    """
    data = content.encode("utf-8") if isinstance(content, str) else content
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)

    name = re.split(r"[\\/]", re.split(r"[?#]", source)[0])[-1]
    slug = re.sub(r"[^\w.-]+", "_", name).strip("._")[:50] or "summary"
    source_id = hashlib.sha256(source.encode("utf-8", "surrogatepass")).hexdigest()[:8]
    stem = f"{slug}_{source_id}"
    timestamp = f"{datetime.now():%Y%m%d_%H%M%S}"

    attempt = 1
    while True:
        counter = f"-{attempt}" if attempt > 1 else ""
        path = directory / f"{stem}{counter}_{timestamp}{extension}"
        try:
            file = path.open("xb")
        except FileExistsError:
            attempt += 1
            continue
        try:
            with file:
                file.write(data)
        except OSError:
            path.unlink(missing_ok=True)  # do not leave a truncated summary behind
            raise
        return path
