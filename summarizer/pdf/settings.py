"""Page and type settings of printed PDFs: the optional ``pdf:`` block of summarizer.yaml.

Every value set there is checked here, so a typo is reported by name instead
of quietly printing something else, and only checked values reach the Typst
template. The defaults need no check, so they work without Typst installed.
"""

from __future__ import annotations

import difflib
import re
from functools import lru_cache
from typing import Any, Callable, Dict, Iterable, Mapping, Optional


class Length(str):
    """A length that passed the checks below (``2.5cm``), so it is written into Typst as is."""


# The built-in look. Each key of the pdf: block replaces one of these.
DEFAULTS: Dict[str, Any] = {
    "paper": "a4",
    "margin": {"top": Length("2.2cm"), "bottom": Length("2.5cm"), "left": Length("2.3cm"), "right": Length("2.3cm")},
    "font": "Libertinus Serif",
    "mono-font": "DejaVu Sans Mono",
    "font-size": Length("10.5pt"),
    "line-spacing": Length("0.62em"),
    "justify": True,
}
_SIDES = ("top", "bottom", "left", "right")
_AXES = {"x": ("left", "right"), "y": ("top", "bottom")}
_ABSOLUTE = ("pt", "mm", "cm", "in")
_LENGTH_RE = re.compile(r"(\d+(?:\.\d+)?)\s*([a-z]+)")
_PAPER_RE = re.compile(r"[a-z0-9-]+")
_PAPER_ALIASES = {"letter": "us-letter", "legal": "us-legal"}
# Pandoc's names for the same settings, to point its users to ours.
_PANDOC_NAMES = {
    "papersize": "paper",
    "geometry": "margin",
    "mainfont": "font",
    "monofont": "mono-font",
    "fontsize": "font-size",
    "linestretch": "line-spacing",
}


def check_settings(settings: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """The layout of a PDF: the defaults, with the pdf: block of summarizer.yaml on top.

    Raises PdfExportError naming the setting to fix.
    """
    if settings is None:
        settings = {}
    if not isinstance(settings, Mapping):
        raise _invalid("pdf", "must hold settings, such as font-size: 11pt")
    layout = {**DEFAULTS, "margin": dict(DEFAULTS["margin"])}
    for key, value in settings.items():
        name = str(key).replace("_", "-")
        if name not in _CHECKS:
            hint = f" (did you mean {_PANDOC_NAMES[name]}?)" if name in _PANDOC_NAMES else _did_you_mean(name, _CHECKS)
            raise _invalid(f"pdf.{name}", "is not a setting" + hint)
        layout[name] = _CHECKS[name](value)
    return layout


def _paper(value: Any) -> str:
    name = str(value).strip().lower()
    name = _PAPER_ALIASES.get(name, name)
    if not _PAPER_RE.fullmatch(name) or not _typst_has_paper(name):
        raise _invalid("pdf.paper", f'Typst has no paper called "{value}"; try a4, a5 or us-letter')
    return name


@lru_cache(maxsize=32)
def _typst_has_paper(name: str) -> bool:
    """Asking Typst keeps its long list of paper names out of this file."""
    import typst

    try:
        typst.compile(f'#set page(paper: "{name}")'.encode(), format="svg", ignore_system_fonts=True)
    except typst.TypstError:
        return False
    return True


def _margin(value: Any) -> Dict[str, Length]:
    if not isinstance(value, Mapping):
        return dict.fromkeys(_SIDES, _length("pdf.margin", value, _ABSOLUTE, "2cm"))
    unknown = [key for key in value if key not in _SIDES and key not in _AXES]
    if unknown:
        raise _invalid(f"pdf.margin.{unknown[0]}", "is not a side; use top, bottom, left, right, x or y")
    margin = dict(DEFAULTS["margin"])
    for key in ("x", "y", *_SIDES):  # the axes first, so that a side named on its own wins
        if key in value:
            length = _length(f"pdf.margin.{key}", value[key], _ABSOLUTE, "2cm")
            margin.update(dict.fromkeys(_AXES.get(key, (key,)), length))
    return margin


def _font(setting: str, value: Any) -> str:
    installed = _installed_fonts()
    family = installed.get(value.strip().lower()) if isinstance(value, str) else None
    if family is None:
        suggestion = _did_you_mean(str(value), installed.values())
        raise _invalid(setting, f'no font called "{value}" on this machine{suggestion}')
    return family


@lru_cache(maxsize=1)
def _installed_fonts() -> Dict[str, str]:
    """Typst's fonts by lowercase name, since Typst ignores case when it looks one up."""
    from . import _fonts

    return {family.lower(): family for family in _fonts().families()}


def _length(setting: str, value: Any, units: Iterable[str], example: str, positive: bool = False) -> Length:
    units = tuple(units)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        raise _invalid(setting, f"{value} needs a unit, e.g. {example}")
    match = _LENGTH_RE.fullmatch(value.strip().lower()) if isinstance(value, str) else None
    if match is None or match[2] not in units:
        raise _invalid(setting, f'"{value}" is not a length in {", ".join(units)}, e.g. {example}')
    if positive and float(match[1]) == 0:
        raise _invalid(setting, f"must be more than 0, e.g. {example}")
    return Length(match[1] + match[2])


def _switch(setting: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise _invalid(setting, f'"{value}" is not true or false')
    return value


def _did_you_mean(word: str, choices: Iterable[str]) -> str:
    by_lowercase = {choice.lower(): choice for choice in choices}
    close = difflib.get_close_matches(word.lower(), list(by_lowercase), n=1)
    return f" (did you mean {by_lowercase[close[0]]}?)" if close else ""


def _invalid(setting: str, problem: str) -> Exception:
    from . import PdfExportError

    return PdfExportError(f"summarizer.yaml {setting}: {problem}")


_CHECKS: Dict[str, Callable[[Any], Any]] = {
    "paper": _paper,
    "margin": _margin,
    "font": lambda value: _font("pdf.font", value),
    "mono-font": lambda value: _font("pdf.mono-font", value),
    "font-size": lambda value: _length("pdf.font-size", value, _ABSOLUTE, "11pt", positive=True),
    "line-spacing": lambda value: _length("pdf.line-spacing", value, (*_ABSOLUTE, "em"), "0.8em"),
    "justify": lambda value: _switch("pdf.justify", value),
}
