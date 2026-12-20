from summarizer.api_utils import build_runtime_config
from summarizer.config_file import merge_configs
from summarizer.progress import clear_progress_callback, set_progress_callback

_STATUS_ICONS = {
    "INFO": "\u2139",      # ℹ
    "SUCCESS": "\u2713",   # ✓
    "ERROR": "\u2717",     # ✗
    "WARNING": "\u26a0",   # ⚠
    "PROCESSING": "\u27f3",  # ⟳
}


def job_config(source, source_type, force_download, sidebar, file_config):
    merged = merge_configs(file_config, sidebar)
    return build_runtime_config(
        merged, source, source_type, verbose=sidebar["verbose"], force_download=force_download
    )


def run_summarization(config, status):
    from summarizer.core import main

    def report(message, state):
        icon = _STATUS_ICONS.get(state, "\u2022")
        status.write(f"`{icon}` {message}")

    set_progress_callback(report)
    try:
        return main(config.copy())
    finally:
        clear_progress_callback()
