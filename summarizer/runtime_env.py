"""Environment-driven defaults for Docker and headless deployments."""

import os
from typing import Any, Dict

_TRUTHY = frozenset({"1", "true", "yes", "on"})

_CONFIG_KEY_ALIASES = {
    "parallel_calls": "parallel_api_calls",
    "max_tokens": "max_output_tokens",
    "cobalt_url": "cobalt_base_url",
    "transcription": "transcription_method",
}


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in _TRUTHY


def normalize_config_key(key: Any) -> str:
    """Map a YAML key (kebab-case, snake_case or alias) to the name used in code."""
    normalized = str(key).replace("-", "_")
    return _CONFIG_KEY_ALIASES.get(normalized, normalized)


def normalize_config_section(section: dict | None) -> dict:
    if not isinstance(section, dict):
        return {}
    return {normalize_config_key(key): value for key, value in section.items()}


def fill_env_defaults(defaults: Dict[str, Any]) -> Dict[str, Any]:
    result = dict(defaults)
    if cobalt_url := os.environ.get("COBALT_BASE_URL"):
        result.setdefault("cobalt_base_url", cobalt_url)
    if _env_truthy("SUMMARIZER_KEEP_HISTORY"):
        result.setdefault("keep_history", True)
    if _env_truthy("SUMMARIZER_CACHE_PERSIST"):
        result.setdefault("cache_transcript_persist", True)
    cache_dir = os.environ.get("SUMMARIZER_CACHE_DIR", "").strip()
    if cache_dir:
        result.setdefault("cache_transcript_dir", cache_dir)
    return result
