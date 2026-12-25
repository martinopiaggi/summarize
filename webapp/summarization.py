from pathlib import PurePath

from summarizer.api_utils import TEXT_EXTENSIONS, build_runtime_config
from summarizer.config_file import merge_configs
from summarizer.progress import clear_progress_callback, set_progress_callback

_STATUS_ICONS = {
    "INFO": "\u2139",      # ℹ
    "SUCCESS": "\u2713",   # ✓
    "ERROR": "\u2717",     # ✗
    "WARNING": "\u26a0",   # ⚠
    "PROCESSING": "\u27f3",  # ⟳
}


AUDIO_EXTENSIONS = frozenset({".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".opus"})


def may_have_video(source: str) -> bool:
    """False for sources visual mode cannot use: text files and known audio."""
    if source.startswith("http"):
        # A page such as /watch.html can hold a video, so only audio is ruled out.
        return PurePath(source.split("?")[0].split("#")[0]).suffix.lower() not in AUDIO_EXTENSIONS
    return PurePath(source).suffix.lower() not in AUDIO_EXTENSIONS | TEXT_EXTENSIONS


def job_config(source, source_type, force_download, sidebar, file_config):
    merged = merge_configs(file_config, sidebar)
    config = build_runtime_config(
        merged, source, source_type, verbose=sidebar["verbose"], force_download=force_download
    )
    if source_type == "TXT" or not may_have_video(source):
        config["visual"] = False
    return config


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
