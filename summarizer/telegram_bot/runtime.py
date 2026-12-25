"""Build pipeline configs for the bot through the shared merge path.

Layers, later wins: built-in defaults < summarizer.yaml < chat settings <
per-job overrides (e.g. visual off for audio). Same functions as the CLI and
HTTP API. A Restyle starts from the original job's config instead.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from ..api_utils import build_runtime_config
from ..config_file import load_config_file, merge_configs
from ..exceptions import ConfigurationError
from ..prompts import get_available_prompts
from ..runtime_env import normalize_config_section


def load_file_config(path: Path) -> Dict[str, Any]:
    return load_config_file(Path(path)) or {}


def providers_of(file_config: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    providers = file_config.get("providers") or {}
    return providers if isinstance(providers, dict) else {}


def chat_overrides(
    file_config: Dict[str, Any], chat: Dict[str, Any], extra: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Chat settings as merge_configs overrides, skipping stale values.

    A provider or style removed from summarizer.yaml after a chat picked it
    silently falls back to the default instead of breaking every job.
    """
    overrides: Dict[str, Any] = {}
    if chat.get("provider") in providers_of(file_config):
        overrides["provider"] = chat["provider"]
    if chat.get("prompt_type") in get_available_prompts():
        overrides["prompt_type"] = chat["prompt_type"]
    for key in ("output_language", "language"):
        if chat.get(key):
            overrides[key] = chat[key]
    if chat.get("visual") is not None:
        overrides["visual"] = bool(chat["visual"])
    overrides.update(extra or {})
    return overrides


def effective_config(
    file_config: Dict[str, Any], chat: Dict[str, Any], extra: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """The merged settings the next job in this chat would use."""
    return merge_configs(file_config, chat_overrides(file_config, chat, extra))


def build_job_config(
    file_config: Dict[str, Any],
    chat: Dict[str, Any],
    source: str,
    source_type: str,
    extra: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Return ``(runtime_config, merged)`` for one job."""
    merged = effective_config(file_config, chat, extra)
    if not merged.get("base_url") or not merged.get("model"):
        raise ConfigurationError(
            "No LLM provider is configured. Add providers and default_provider to "
            "summarizer.yaml (an admin can send the file to the bot)."
        )
    config = build_runtime_config(
        merged=merged,
        source=source,
        type_of_source=source_type,
        verbose=False,
        force_download=bool(chat.get("force_download")),
    )
    return config, merged


def job_provider(file_config: Dict[str, Any], chat: Dict[str, Any]) -> Optional[str]:
    """Name of the provider a job in this chat uses."""
    return chat_overrides(file_config, chat).get("provider") or file_config.get("default_provider")


def without_credentials(config: Dict[str, Any]) -> Dict[str, Any]:
    """Copy of a runtime config that is safe to keep with a result."""
    clean = {key: value for key, value in config.items() if key != "api_key"}
    if clean.get("jev_provider_config"):
        clean["jev_provider_config"] = {
            key: value for key, value in clean["jev_provider_config"].items() if key != "api_key"
        }
    return clean


def build_restyle_config(
    file_config: Dict[str, Any],
    original: Dict[str, Any],
    provider: Optional[str],
    source: str,
    prompt_type: str,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Return ``(runtime_config, merged)`` repeating a job in another style.

    Everything but the style comes from the original job. API keys were not
    kept, so they are read again, but only for the endpoint they were set for.
    """
    providers = providers_of(file_config)
    known = provider in providers
    merged = merge_configs(file_config, {"provider": provider} if known else {})
    config = {
        **original,
        "source_url_or_path": source,
        "prompt_type": prompt_type,
        "refresh": False,
        # The same style again can only mean "give me another answer".
        "regenerate": prompt_type == original.get("prompt_type"),
    }
    if (known or not provider) and merged.get("api_key") and _endpoint(merged) == _endpoint(config):
        config["api_key"] = merged["api_key"]
    jev = config.get("jev_provider_config")
    if jev:
        current = normalize_config_section(providers.get(config.get("jev_provider")))
        if current.get("api_key") and _endpoint(current) == _endpoint(jev):
            config["jev_provider_config"] = {**jev, "api_key": current["api_key"]}
    return config, merged


def _endpoint(config: Dict[str, Any]) -> Tuple[Any, str]:
    """Where a config's API key is sent; LiteLLM picks the vendor from the model."""
    base_url = config.get("base_url")
    return base_url, str(config.get("model") or "").split("/")[0] if base_url == "litellm" else ""
