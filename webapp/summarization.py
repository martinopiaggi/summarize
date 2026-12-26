from summarizer.api_utils import build_runtime_config, has_no_video, url_source_type
from summarizer.config_file import merge_configs
from summarizer.jev import enabled
from summarizer.prompts import load_prompt_template
from summarizer.progress import clear_progress_callback, set_progress_callback

_STATUS_ICONS = {
    "INFO": "\u2139",      # ℹ
    "SUCCESS": "\u2713",   # ✓
    "ERROR": "\u2717",     # ✗
    "WARNING": "\u26a0",   # ⚠
    "PROCESSING": "\u27f3",  # ⟳
}


def may_have_video(source: str, source_type: str | None = None) -> bool:
    if source_type is None:
        try:
            source_type = url_source_type(source) if source.startswith(("http://", "https://")) else "Local File"
        except ValueError:  # Malformed URLs are not known audio sources.
            return True
    return not has_no_video(source, source_type)


def source_settings(sidebar, source, source_type):
    """Apply the same mode override before previewing or resolving the JEV provider."""
    settings = sidebar.copy()
    if not may_have_video(source, source_type):
        settings["visual"] = False
    if settings.get("use_jev_prefiltering"):
        prompt = settings.get("prompt_type")
        settings["use_jev_prefiltering"] = enabled(settings, load_prompt_template(prompt) if prompt else "")
    return settings


def job_config(source, source_type, force_download, sidebar, file_config):
    merged = merge_configs(file_config, source_settings(sidebar, source, source_type))
    return build_runtime_config(
        merged, source, source_type, verbose=sidebar["verbose"], force_download=force_download
    )


def run_summarization(config, status):
    from summarizer.core import main

    def report(message, state):
        icon = _STATUS_ICONS.get(state, "\u2022")
        status.write(f"`{icon}` {message}")

    run_config = config.copy()
    set_progress_callback(report)
    try:
        summary = main(run_config)
        # The transcript lookup and the result need these; the API key stays behind.
        for key in ("cache_scope", "incomplete"):
            if key in run_config:
                config[key] = run_config[key]
        return summary
    finally:
        clear_progress_callback()
