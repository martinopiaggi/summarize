"""Shared utilities for CLI and HTTP API.

This module contains config building and output formatting logic used by both
the command-line interface and the FastAPI server, ensuring they stay in sync.
"""

import json
from datetime import datetime
from pathlib import Path
from urllib.parse import unquote, urlsplit
from typing import Any, Dict, List

from .config import DEFAULT_CONFIG
from .downloaders import is_youtube_url
from .handlers import shared_link_type
from .output import saved_markdown


# ──────────────────────────────────────────────────────────────────────────────
# Validation constants
# ──────────────────────────────────────────────────────────────────────────────

SOURCE_TYPES: List[str] = [
    "YouTube Video",
    "Video URL",
    "Google Drive Video Link",
    "Dropbox Video Link",
    "Local File",
    "TXT",
]

OUTPUT_FORMATS: List[str] = ["markdown", "json", "html"]

TRANSCRIPTION_METHODS: List[str] = ["Cloud Whisper", "Local Whisper"]

WHISPER_MODELS: List[str] = ["tiny", "base", "small", "medium", "large"]

DEFAULT_MAX_UPLOAD_MB: int = 500
TEXT_EXTENSIONS = frozenset({
    ".txt", ".md", ".vtt", ".srt", ".csv", ".log", ".rst", ".html", ".xml", ".json"
})


# Extensions that never hold video. Containers such as .mp4, .webm and .ogg may, so they are left out.
AUDIO_ONLY_EXTENSIONS = frozenset({
    ".aac", ".aif", ".aiff", ".flac", ".m4a", ".mp3", ".oga", ".opus", ".wav", ".wma"
})


def has_no_video(source: str, source_type: str) -> bool:
    """Whether a source is known to be text or audio, which a video endpoint cannot use."""
    if source_type == "TXT":
        return True
    if source_type == "Local File":
        return Path(source).suffix.lower() in AUDIO_ONLY_EXTENSIONS | TEXT_EXTENSIONS
    if source_type in ("Video URL", "Dropbox Video Link", "Google Drive Video Link"):
        try:
            return Path(unquote(urlsplit(source).path)).suffix.lower() in AUDIO_ONLY_EXTENSIONS
        except ValueError:  # malformed URL: the pipeline reports it
            return False
    return False


def url_source_type(url: str) -> str:
    if is_youtube_url(url):
        return "YouTube Video"
    return shared_link_type(url) or "Video URL"


# ──────────────────────────────────────────────────────────────────────────────
# Output formatting
# ──────────────────────────────────────────────────────────────────────────────

def format_output(summary: str, source: str, format_type: str, metadata: dict) -> str:
    """Format summary in the requested output format.

    Args:
        summary: The summary text
        source: Source URL or filename
        format_type: 'markdown', 'json', or 'html'
        metadata: Additional metadata dict with keys like prompt_type, model

    Returns:
        Formatted output string
    """
    if format_type == "json":
        output = {
            "source": source,
            "generated_at": datetime.now().isoformat(),
            "prompt_type": metadata.get("prompt_type", ""),
            "model": metadata.get("model", ""),
            "summary": summary,
            **{k: metadata[k] for k in ("mode", "incomplete", "sections") if k in metadata},
        }
        return json.dumps(output, indent=2, ensure_ascii=False)

    elif format_type == "html":
        escaped_summary = (
            summary.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        )
        lines = escaped_summary.split("\n")
        html_lines = []
        for line in lines:
            if line.startswith("# "):
                html_lines.append(f"<h1>{line[2:]}</h1>")
            elif line.startswith("## "):
                html_lines.append(f"<h2>{line[3:]}</h2>")
            elif line.startswith("### "):
                html_lines.append(f"<h3>{line[4:]}</h3>")
            elif line.startswith("- "):
                html_lines.append(f"<li>{line[2:]}</li>")
            elif line.strip():
                html_lines.append(f"<p>{line}</p>")
            else:
                html_lines.append("")
        body = "\n".join(html_lines)
        return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Summary: {source}</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
               max-width: 800px; margin: 0 auto; padding: 2rem; line-height: 1.6; }}
        h1, h2, h3 {{ color: #333; }}
        li {{ margin: 0.5rem 0; }}
        .meta {{ color: #666; font-size: 0.9rem; border-bottom: 1px solid #eee; padding-bottom: 1rem; margin-bottom: 2rem; }}
    </style>
</head>
<body>
    <div class="meta">
        <strong>Source:</strong> <a href="{source}">{source}</a><br>
        <strong>Generated:</strong> {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    </div>
    {body}
</body>
</html>"""

    else:  # markdown (default)
        return saved_markdown(source, summary, metadata if "mode" in metadata else {})


def get_file_extension(format_type: str) -> str:
    """Get file extension for output format."""
    extensions = {"markdown": ".md", "json": ".json", "html": ".html", "pdf": ".pdf"}
    return extensions.get(format_type, ".md")


# ──────────────────────────────────────────────────────────────────────────────
# Runtime config building
# ──────────────────────────────────────────────────────────────────────────────

def build_runtime_config(
    merged: Dict[str, Any],
    source: str,
    type_of_source: str,
    verbose: bool = False,
    force_download: bool = False,
) -> Dict[str, Any]:
    """Build the final runtime config dict passed to core.main().

    Args:
        merged: The merged config from merge_configs(file_config, overrides)
        source: URL or file path to process
        type_of_source: Source type string
        verbose: Enable verbose output
        force_download: Force audio download instead of captions

    Returns:
        Runtime configuration dictionary
    """
    config = {key: merged.get(key, default) for key, default in DEFAULT_CONFIG.items()}
    config.update(
        cache_scope="local",
        cache_source_id=None,
        source_url_or_path=source,
        type_of_source=type_of_source,
        use_youtube_captions=not force_download and type_of_source == "YouTube Video",
        verbose=verbose,
        jev_provider_config=merged.get("jev_provider_config"),
    )
    if merged.get("api_key"):
        config["api_key"] = merged["api_key"]

    return config


# ──────────────────────────────────────────────────────────────────────────────
# Config redaction helpers
# ──────────────────────────────────────────────────────────────────────────────

def redact_provider_config(provider_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Return a copy of provider config with sensitive keys redacted."""
    return {
        key: "***REDACTED***" if key in ("api_key", "api-key") else value
        for key, value in (provider_cfg or {}).items()
    }


def redact_config_response(file_config: Dict[str, Any]) -> Dict[str, Any]:
    """Redact credentials in both provider overrides and shared defaults."""
    result: Dict[str, Any] = {}
    for key, value in file_config.items():
        if key == "providers" and isinstance(value, dict):
            result[key] = {
                name: redact_provider_config(cfg)
                for name, cfg in value.items()
            }
        elif key == "defaults" and isinstance(value, dict):
            result[key] = redact_provider_config(value)
        else:
            result[key] = value
    return result
