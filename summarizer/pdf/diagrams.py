"""Mermaid diagrams drawn as SVG for the PDF.

Pele, Obsidian's Mermaid renderer, draws them without a browser: mermaidx
runs it in an embedded QuickJS engine. Pele styles its SVG with CSS
variables and color-mix(), which Typst's SVG renderer does not understand,
so they are replaced here by the plain values they stand for.
"""

from __future__ import annotations

import logging
import re
from typing import Dict, Optional

logger = logging.getLogger(__name__)

# Pele's fonts are left to their generic fallbacks (sans-serif, monospace):
# Typst draws those in the font of the text around the image, so diagrams
# follow the font chosen in summarizer.yaml. The accent matches the print
# template; every other color keeps Pele's default.
_OVERRIDES = {"--pele-accent": "#9d332b"}
_DECLARATION_RE = re.compile(r"(--[\w-]+)\s*:\s*([^;\"]+)")
_VAR_RE = re.compile(r"var\(\s*(--[\w-]+)\s*(?:,\s*([^()]*))?\)")
_HEX = r"#(?:[0-9a-fA-F]{6}|[0-9a-fA-F]{3})\b"
_MIX_RE = re.compile(rf"color-mix\(\s*in srgb\s*,\s*({_HEX})\s+(\d+(?:\.\d+)?)%\s*,\s*({_HEX})\s*\)")
_MAX_DEPTH = 8


def mermaid_svg(code: str) -> Optional[str]:
    """The diagram as SVG Typst can draw, or None when it has to print as source."""
    try:
        import mermaidx
    except ImportError:  # the pdf extra skips mermaidx where its engine has no wheel
        return None
    try:
        svg = mermaidx.render(code, backend="js:pele").svg()
    except Exception as exc:  # a syntax error or an unsupported diagram: print the source
        # Pele reports "Parse error on line 5:" and then the line itself.
        lines = [line.strip() for line in str(exc).splitlines() if line.strip()]
        logger.info("Mermaid diagram printed as source: %s", " ".join(lines[:2]) or type(exc).__name__)
        return None
    return resolve_css(svg)


def resolve_css(svg: str) -> str:
    """Replace CSS variables and color-mix() with the values they compute to."""
    declared: Dict[str, str] = {}
    for name, value in _DECLARATION_RE.findall(svg):
        declared.setdefault(name, value.strip())  # Pele declares each variable once, on the root
    declared.update(_OVERRIDES)

    def substitute(text: str, depth: int) -> str:
        def value_of(match: re.Match) -> str:
            name, fallback = match.group(1), match.group(2)
            value = declared.get(name, fallback)
            if value is None or depth >= _MAX_DEPTH:
                return "currentColor"
            return substitute(value.strip(), depth + 1)

        return _VAR_RE.sub(value_of, text)

    return _MIX_RE.sub(_mix, substitute(svg, 0))


def _mix(match: re.Match) -> str:
    first, share, second = _rgb(match.group(1)), float(match.group(2)) / 100, _rgb(match.group(3))
    return "#" + "".join(f"{round(a * share + b * (1 - share)):02x}" for a, b in zip(first, second))


def _rgb(color: str) -> tuple:
    digits = color.lstrip("#")
    if len(digits) == 3:
        digits = "".join(digit * 2 for digit in digits)
    return tuple(int(digits[i : i + 2], 16) for i in (0, 2, 4))
