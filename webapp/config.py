from pathlib import Path

from summarizer.config_file import load_config_file, update_config_file
from summarizer.runtime_env import fill_env_defaults, normalize_config_section

CONFIG_PATH = Path.cwd() / "summarizer.yaml"


def load_config():
    config = load_config_file(CONFIG_PATH)
    if not CONFIG_PATH.exists():
        config = {
            "default_provider": "gemini",
            "providers": {
                "gemini": {
                    "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
                    "model": "gemini-3.5-flash-lite",
                }
            },
        }
    config["defaults"] = fill_env_defaults(normalize_config_section(config.get("defaults")))
    config["providers"] = {
        name: normalize_config_section(settings)
        for name, settings in (config.get("providers") or {}).items()
    }
    return config


def load_pdf_settings():
    return load_config_file(CONFIG_PATH).get("pdf")


def load_config_raw():
    return CONFIG_PATH.read_text(encoding="utf-8") if CONFIG_PATH.exists() else ""


def save_config_raw(content: str):
    """Save config to the config path."""
    try:
        CONFIG_PATH.write_text(content, encoding="utf-8")
    except OSError as e:
        raise OSError(f"Cannot save config {CONFIG_PATH}: {e}")


def save_defaults(updates):
    """Set simple keys in the ``defaults:`` block of summarizer.yaml, keeping its comments.

    See :func:`summarizer.config_file.update_config_file` (shared with the
    Telegram bot). Returns False when there is no config file to update.
    """
    # Without a config file the app runs on built-in providers; writing one would hide them.
    if not CONFIG_PATH.exists():
        return False
    update_config_file(CONFIG_PATH, updates, section="defaults")
    return True
