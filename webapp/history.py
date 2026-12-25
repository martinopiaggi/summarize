"""Sidebar history: in-memory list + on-disk archive of summaries."""

import json
import re
from datetime import datetime
from pathlib import Path

from summarizer.pdf import parse_saved_summary

HISTORY_LIMIT = 10

# Last line of a saved summary. A comment, so Markdown viewers and the PDF export hide it.
_META_RE = re.compile(r"\s*<!-- summarize: (\{[^\n]*\}) -->\s*\Z")
_SAVED_META = {"style": str, "model": str, "mode": str, "incomplete": bool}


def _extract_label(text: str, source: str) -> str:
    """Extract a short display label from summary content, falling back to source domain."""
    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            continue
        # Skip timestamps (00:00:00 ...), URLs, code fences
        if len(stripped) > 2 and stripped[:2].isdigit() and ":" in stripped[:8]:
            continue
        if stripped.startswith("http"):
            continue
        if stripped.startswith("```"):
            continue
        # Skip ASCII art (low letter ratio)
        alpha = sum(1 for c in stripped if c.isalpha())
        if len(stripped) > 5 and alpha < len(stripped) * 0.4:
            continue
        # Strip markdown formatting
        label = stripped.replace("**", "").strip()
        label = label.lstrip("#-|>*~`").strip()
        # Skip short all-caps section labels (TITLE, IDEAS, STEPS, etc.)
        if label.isupper() and len(label) < 20:
            continue
        if label:
            return label
    # Fall back to domain name from source URL
    if source.startswith("http"):
        try:
            return source.split("/")[2].split(".")[-2]
        except (IndexError, ValueError):
            pass
    return ""


def history_item(source: str, summary: str, meta: dict, fallback_label: str, transcript=None) -> dict:
    """One result. ``provider`` is the short button label; the source is kept in full."""
    label = (_extract_label(summary, source) or fallback_label).strip()
    if len(label) > 30:
        label = label[:29].rstrip() + "…"
    generated_at = meta.get("generated_at")
    return {
        "source": source,
        "provider": label,
        "prompt_type": meta.get("style") or "",
        "summary": summary,
        "timestamp": f"{generated_at:%b %d %H:%M}" if generated_at else "",
        "transcript": transcript,
        "meta": meta,
    }


def _split_saved_meta(text: str) -> tuple:
    """(text without its metadata comment, metadata)."""
    match = _META_RE.search(text)
    if not match:
        return text, {}
    try:
        saved = json.loads(match[1])
    except ValueError:
        return text, {}
    meta = {key: saved[key] for key, kind in _SAVED_META.items() if isinstance(saved.get(key), kind)}
    return text[:match.start()], meta


def load_history_from_disk(output_dir: str) -> list:
    """Load summary history from the output directory."""
    output_path = Path(output_dir)
    if not output_path.exists():
        return []

    md_files = sorted(
        output_path.glob("*.md"),
        key=lambda f: f.stat().st_mtime,
        reverse=True,
    )

    history = []
    for f in md_files[:HISTORY_LIMIT]:
        try:
            text, meta = _split_saved_meta(f.read_text(encoding="utf-8"))
            modified = datetime.fromtimestamp(f.stat().st_mtime)
        except (OSError, UnicodeError):
            continue
        summary, source, generated_at = parse_saved_summary(text)
        source = source or f.stem
        meta.update(source=source, generated_at=generated_at or modified)
        history.append(history_item(source, summary.strip(), meta, f.stem.rsplit("_", 2)[0]))
    return history


def save_summary_to_disk(source: str, summary: str, output_dir: str, meta: dict):
    """Save summary to the output directory (CLI format plus a metadata comment)."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    ts = meta["generated_at"]
    clean_source = source.split("?")[0].split("/")[-1]
    if not clean_source:
        clean_source = "summary"
    filename = f"{clean_source}_{ts.strftime('%Y%m%d_%H%M%S')}.md"

    header = f"# Summary for: {source}\n\nGenerated on: {ts.strftime('%Y-%m-%d %H:%M:%S')}\n\n"
    saved = json.dumps({key: meta[key] for key in _SAVED_META if meta.get(key)}, ensure_ascii=False)
    # "--" and ">" could end the comment early.
    saved = saved.replace("--", "-\\u002d").replace(">", "\\u003e")
    (output_path / filename).write_text(
        f"{header}{summary}\n\n<!-- summarize: {saved} -->\n", encoding="utf-8"
    )
