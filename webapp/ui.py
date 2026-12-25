"""Top-level Streamlit page: sidebar controls, URL/FILE tabs, summary display.

This module composes everything in :mod:`webapp`. ``main()`` is the
Streamlit entry point called by ``app.py``.
"""

import hashlib
import os
import tempfile
import traceback
from datetime import datetime
from html import escape
from pathlib import Path

import streamlit as st
import yaml

from summarizer.api_utils import TEXT_EXTENSIONS, TRANSCRIPTION_METHODS, WHISPER_MODELS, url_source_type
from summarizer.config import DEFAULT_CONFIG, parse_speed, validate_limits
from summarizer.exceptions import ConfigurationError
from summarizer.transcript_cache import get_cached_transcript
from summarizer.pdf import INSTALL_HINT, PdfExportError, check_settings, pdf_available, render_pdf
from summarizer.prompts import get_available_prompts
from summarizer.jev import enabled, supports_systemone
from summarizer.openai_responses import uses_responses
from summarizer.sidecars import SIDECAR_CHOICES, SIDECAR_ORDERS, SIDECARS

from webapp.clipboard import copy_to_clipboard, paste_from_clipboard_button
from webapp.config import (
    load_config,
    load_config_raw,
    load_pdf_settings,
    save_config_raw,
    save_defaults,
)
from webapp.history import HISTORY_LIMIT, history_item, save_summary_to_disk
from webapp.jobs import SummarizeJob
from webapp.mermaid import render_summary_with_mermaid
from webapp.state import (
    cache_scope,
    clear_uploaded_file_state,
    get_uploaded_file_state,
    init_session_state,
    remember_uploaded_bytes,
    remember_uploaded_file,
    upload_source_id,
)
from webapp.summarization import job_config, may_have_video, run_summarization
from webapp.theme import get_custom_css
from webapp.tinypaste import TinypastePublishError, publish_to_tinypaste

LANGUAGES = [
    ("auto", "Automatic"),
    ("en", "English"),
    ("es", "Spanish"),
    ("fr", "French"),
    ("de", "German"),
    ("it", "Italian"),
    ("pt", "Portuguese"),
    ("zh", "Chinese"),
    ("ja", "Japanese"),
    ("ko", "Korean"),
]

_UPLOAD_TYPES = ["mp4", "mp3", "wav", "m4a", "webm", *sorted(ext[1:] for ext in TEXT_EXTENSIONS)]

# Hidden transport input that the FILE-tab clipboard button writes into.
CLIPBOARD_PASTE_KEY = "clipboard_paste"
# Confirmation of the last paste, kept until the loaded source changes.
CLIPBOARD_NOTICE_KEY = "clipboard_paste_notice"
# Pasted text always enters the pipeline as a plain text source, never a URL.
CLIPBOARD_FILE_NAME = "clipboard.txt"
CLIPBOARD_ORIGIN = "clipboard"

# Bounds OpenAI accepts for a file's expiry.
UPLOAD_TTL_LIMITS = (3600, 2_592_000)

GITHUB_URL = "https://github.com/martinopiaggi/summarize"
DOCS_URL = "https://summarize.martino.im"


def _change_theme():
    st.session_state.theme = st.session_state.theme_selector


def _choice_index(choices, value):
    value = str(value or "").strip().lower()
    return next((i for i, choice in enumerate(choices) if choice.lower() == value), 0)


def _save_sidebar_default(key):
    # Persisted so the choice survives reconnects and applies to the CLI and API too.
    if not save_defaults({key: st.session_state[key]}):
        st.toast("No summarizer.yaml found; this choice lasts for this session only.")


def _remember_choice(key):
    st.session_state["sidebar_choices"][key] = st.session_state[key]


def _sticky(name, default):
    """Widget arguments that keep a manual choice while providers are switched.

    Streamlit forgets a widget once its default changes. Each default gets its
    own key here, so switching back to a provider restores what was chosen.
    """
    key = f"{name}|{default}"
    choices = st.session_state.setdefault("sidebar_choices", {})
    if key not in st.session_state:
        st.session_state[key] = choices.get(key, default)
    return {"key": key, "on_change": _remember_choice, "args": (key,)}


def _hours(seconds):
    return "1 hour" if seconds == 3600 else f"{seconds / 3600:g} hours"


def _upload_retention(settings, visual):
    """Opt-in reuse of OpenAI uploads: seconds, or None where it does not apply."""
    if not (visual and uses_responses(settings)):
        return None
    configured = settings.get("openai_upload_ttl_seconds") or 0
    low, high = UPLOAD_TTL_LIMITS
    if configured and not (type(configured) is int and low <= configured <= high):
        st.error(f"openai-upload-ttl-seconds must be 0 or an integer between {low} and {high}")
        return None
    seconds = configured or low
    keep = st.checkbox(
        f"Keep uploaded video on OpenAI for {_hours(seconds)}",
        help=(
            "Lets you try another style without uploading the video again. Until it "
            "expires, the video stays in the OpenAI project of this API key. "
            "When off, it is deleted right after use."
        ),
        **_sticky("openai_upload_ttl", bool(configured)),
    )
    return seconds if keep else 0


def _mode_note(sidebar, source=""):
    """What a run sends to the model, for the source at hand."""
    if not sidebar.get("visual"):
        return "Transcript mode: the model receives text, not video."
    if not may_have_video(source):
        return "Transcript mode: this source has no video, so the model receives text."
    retention = sidebar.get("openai_upload_ttl_seconds")
    if retention is None:
        return "Video mode: the video itself is sent to the model."
    kept = f"kept there for {_hours(retention)}" if retention else "deleted right after use"
    return f"Video mode: the video is uploaded to OpenAI and {kept}."


def _run_note(sidebar, source=""):
    parts = (sidebar.get("provider"), sidebar.get("prompt_type"), _mode_note(sidebar, source))
    return " · ".join(part for part in parts if part)


def _clear_saved_work():
    from summarizer.reuse import clear_cache

    try:
        clear_cache(cache_scope(), st.session_state.get("cache_settings"))
    except OSError as exc:
        st.error(f"Could not clear the cache: {exc}")
    else:
        st.toast("Saved work cleared.")


def _render_sidebar(providers, default_provider, defaults, prompt_types):
    """Draw the sidebar and return the selections the main panel needs."""
    provider_names = list(providers.keys())

    with st.sidebar:
        # -- Theme Toggle --
        current_theme = st.session_state.theme
        theme_options = ["system", "light", "dark"]
        theme_labels = {
            "system": "Auto",
            "light": "Light",
            "dark": "Dark",
        }
        theme_index = (
            theme_options.index(current_theme) if current_theme in theme_options else 0
        )

        st.radio(
            "Theme",
            options=theme_options,
            index=theme_index,
            format_func=lambda value: theme_labels[value],
            horizontal=True,
            key="theme_selector",
            on_change=_change_theme,
        )

        st.divider()

        # -- Provider --
        default_idx = (
            provider_names.index(default_provider)
            if default_provider in provider_names
            else 0
        )
        selected_provider = st.selectbox("Provider", provider_names, index=default_idx)
        settings = DEFAULT_CONFIG | defaults | providers.get(selected_provider, {})
        try:
            validate_limits(settings)
            default_speed = max(0.01, parse_speed(settings["speed"]))
        except ConfigurationError as exc:
            st.error(str(exc))
            default_speed = DEFAULT_CONFIG["speed"]
        else:
            model_short = str(settings["model"] or "n/a").split("/")[-1]
            chunk_size = settings["chunk_size"]
            chunk_label = f"{chunk_size / 1000:g}k chars" if chunk_size >= 1000 else f"{chunk_size} chars"
            st.markdown(
                f'<div class="slate"><span>{escape(model_short)}</span>'
                f'<span>{chunk_label} · {settings["parallel_api_calls"]} parallel</span></div>',
                unsafe_allow_html=True,
            )
        mode_slot = st.empty()  # filled once the visual setting below is known

        default_prompt = settings["prompt_type"]
        if default_prompt not in prompt_types:
            default_prompt = prompt_types[0]
        prompt_type = st.selectbox("Style", prompt_types, **_sticky("style", default_prompt))

        # -- Language --
        language_codes = [code for code, _ in LANGUAGES]
        language = st.selectbox(
            "Language",
            options=language_codes,
            format_func=lambda x: dict(LANGUAGES)[x],
            **_sticky("language", language_codes[_choice_index(language_codes, settings["language"])]),
        )
        output_language = st.text_input(
            "Output language",
            **_sticky("output_language", str(settings["output_language"] or "auto")),
            placeholder="auto",
            help="Language for the generated summary. Use auto to leave the prompt unchanged.",
        )

        st.divider()

        # -- Settings (less common options) --
        with st.expander("Settings"):
            verbose = st.checkbox(
                "Verbose output",
                **_sticky("verbose", bool(settings.get("verbose", False))),
                help="Show detailed progress messages including fallback attempts.",
            )
            force_download = st.checkbox(
                "Force audio download",
                value=False,
                help="Skip captions and download audio for transcription instead.",
            )
            transcription_method = st.selectbox(
                "Transcription",
                TRANSCRIPTION_METHODS,
                **_sticky(
                    "transcription_method",
                    TRANSCRIPTION_METHODS[
                        _choice_index(TRANSCRIPTION_METHODS, settings["transcription_method"])
                    ],
                ),
                help="Cloud Whisper uses Groq API (free). Local Whisper runs on your machine.",
            )
            whisper_model = st.selectbox(
                "Whisper model",
                WHISPER_MODELS,
                **_sticky(
                    "whisper_model",
                    WHISPER_MODELS[_choice_index(WHISPER_MODELS, settings["whisper_model"])],
                ),
                help="Only used with Local Whisper. tiny=fastest, large=most accurate.",
            )
            speed = st.number_input(
                "Speed",
                min_value=0.01,
                **_sticky("speed", default_speed),
                step=0.01,
                format="%.2f",
                help=(
                    "Playback speed for audio preprocessing or visual-mode video. "
                    "Use any positive value (e.g. 1.0, 2.0, 5.0). Higher values are "
                    "faster but can reduce accuracy."
                ),
            )
            visual = st.checkbox(
                "Visual mode",
                **_sticky("visual", bool(settings["visual"])),
                help=(
                    "Send video directly to a video-capable model instead of "
                    "transcribing audio. Short-window providers use video chunks. "
                    "Text and audio files are always summarized as text."
                ),
            )
            upload_ttl = _upload_retention(settings, visual)
            mode_slot.caption(_mode_note({"visual": visual, "openai_upload_ttl_seconds": upload_ttl}))

            sidecar = st.selectbox(
                "Transcript sidecar",
                SIDECAR_CHOICES,
                index=_choice_index(SIDECAR_CHOICES, settings["sidecar"]),
                format_func=lambda name: SIDECARS[name].LABEL if name in SIDECARS else "None",
                key="sidecar",
                on_change=_save_sidebar_default,
                args=("sidecar",),
                help="External service that fetches the transcript of a video URL. Saved to summarizer.yaml.",
            )
            sidecar_order = st.selectbox(
                "Sidecar order",
                SIDECAR_ORDERS,
                index=_choice_index(SIDECAR_ORDERS, settings["sidecar_order"]),
                format_func=lambda order: {
                    "fallback": "Fallback: when local transcription fails",
                    "first": "First: before local transcription",
                }[order],
                key="sidecar_order",
                on_change=_save_sidebar_default,
                args=("sidecar_order",),
                disabled=sidecar == "none",
            )
            st.button(
                "Clear saved work",
                on_click=_clear_saved_work,
                disabled=st.session_state.get("active_job") is not None,
                use_container_width=True,
                key="clear_saved_work",
                help=(
                    "Forget the media, transcripts and answers this session saved for reuse. "
                    "The history stays."
                ),
            )

        use_jev_prefiltering = st.checkbox(
            "Use JEV prefiltering",
            **_sticky("use_jev_prefiltering", bool(settings["use_jev_prefiltering"])),
            help="Select original passages before summarization. The summary model and style stay unchanged.",
        )
        jev_provider = settings["jev_provider"]
        jev_include = settings["jev_include"]
        jev_exclude = settings["jev_exclude"]
        if use_jev_prefiltering:
            jev_names = [name for name, cfg in providers.items() if supports_systemone(cfg)]
            if jev_names:
                jev_provider = st.selectbox(
                    "JEV provider", jev_names,
                    **_sticky("jev_provider", jev_provider if jev_provider in jev_names else jev_names[0]),
                )
            else:
                st.warning("Need an OpenRouter or TypeSafe provider, e.g. openrouter.")
            jev_include = st.text_area(
                "I want to include only…", max_chars=2000,
                **_sticky("jev_include", str(jev_include or "")),
                placeholder="a particular concept about this video to filter",
                help="Blank: general relevance. Otherwise, select passages about this subject, even if it is not the main topic.",
            )
            jev_exclude = st.text_area(
                "I want to exclude…", max_chars=2000,
                **_sticky("jev_exclude", str(jev_exclude or "")),
                placeholder="Sponsorship and self-promotion",
                help="Blank: no additional exclusions. Exclusions take priority over inclusions, including mixed passages.",
            )
            st.caption("Matching passages are kept in order, targeting 35% of the original text by default. No matches means no LLM call.")
            if not enabled({"use_jev_prefiltering": True, "visual": visual, "prompt_type": prompt_type}):
                st.warning("Visual mode and grammar correction bypass JEV; include/exclude rules will not be applied.")

        # -- YAML editor --
        with st.expander("Edit config"):
            st.caption("Edit summarizer.yaml. Save to update all defaults above.")
            yaml_content = load_config_raw()
            edited_yaml = st.text_area(
                "YAML", yaml_content, height=300, label_visibility="collapsed"
            )
            col_save, col_reset = st.columns(2)
            with col_save:
                if st.button("Save", use_container_width=True):
                    try:
                        yaml.safe_load(edited_yaml)
                        save_config_raw(edited_yaml)
                        st.success("Saved")
                        st.rerun()
                    except yaml.YAMLError:
                        st.error("Invalid YAML")
            with col_reset:
                if st.button("Reload", use_container_width=True):
                    st.rerun()

        # -- History --
        if st.session_state.history:
            st.divider()
            st.markdown("### History")
            for i, item in enumerate(st.session_state.history[:5]):
                if st.button(
                    item["provider"],
                    key=f"hist_{i}",
                    use_container_width=True,
                ):
                    st.session_state.show_history_item = i

    return {
        "provider": selected_provider,
        "prompt_type": prompt_type,
        "language": language,
        "output_language": output_language,
        "verbose": verbose,
        "force_download": force_download,
        "transcription_method": transcription_method,
        "whisper_model": whisper_model,
        "speed": speed,
        "visual": visual,
        "openai_upload_ttl_seconds": upload_ttl,
        "sidecar": sidecar,
        "sidecar_order": sidecar_order,
        "use_jev_prefiltering": use_jev_prefiltering,
        "jev_provider": jev_provider,
        "jev_include": jev_include,
        "jev_exclude": jev_exclude,
    }


def _remove_quietly(path):
    try:
        os.unlink(path)
    except OSError:
        pass


def _start_job(
    source, display_name, source_type, force_download, sidebar, file_config,
    cleanup=None, source_id=None, run_options=None,
):
    """Start the worker. ``run_options`` may set ``regenerate`` or ``refresh`` for this run."""
    if st.session_state.get("active_job") is not None:
        raise RuntimeError("A summarization is already running.")
    config = job_config(source, source_type, force_download, sidebar, file_config)
    config["cache_scope"] = cache_scope()
    st.session_state["cache_settings"] = {
        key: config.get(key) for key in ("output_dir", "cache_transcript_persist", "cache_transcript_dir")
    }
    if source_id:
        config["cache_source_id"] = source_id
    config.update(run_options or {})
    job = SummarizeJob(
        lambda status: run_summarization(config, status),
        context={
            "display_name": display_name,
            "provider": sidebar["provider"],
            "config": config,
            "keep_history": file_config.get("defaults", {}).get("keep_history", False),
            "cleanup": cleanup,
        },
    )
    st.session_state["active_job"] = job
    st.session_state["last_job"] = None
    return job


def _await_job(job, status_ctx):
    """Stream a job's progress into ``status_ctx`` until the job finishes."""
    offset = 0
    while True:
        # Read done first: a finished worker has already appended its last log.
        done = job.done
        for line in job.logs_since(offset):
            status_ctx.write(line)
            offset += 1
        if done:
            return
        # Touch an st command every tick so Streamlit can interrupt this
        # run (e.g. a theme toggle); the job keeps going on its thread.
        status_ctx.update(state="running")
        job.wait(0.5)


def _job_outcome(job):
    """Turn a finished job into its history item and status, saving it to disk if asked."""
    outcome = {"item": None, "error": None, "details": None, "warning": None, "logs": job.logs_since()}
    if job.error is not None:
        outcome.update(error=str(job.error), details=job.traceback_text)
        return outcome
    try:
        _add_result(outcome, job)
    except Exception as exc:  # otherwise the job would stay active and fail on every rerun
        outcome.update(error=str(exc), details=traceback.format_exc())
    return outcome


def _add_result(outcome, job):
    context, config = job.context, job.context["config"]
    source, summary = context["display_name"], job.result
    transcript = None
    if config["cache_transcript"] and not config["visual"]:
        # A refresh must skip the cache while running, not when reading its own transcript.
        lookup = {**config, "refresh": False} if config.get("refresh") else config
        try:
            transcript = get_cached_transcript(lookup)[0]
        except (OSError, UnicodeError):
            pass  # an unreadable cache file must not hide the finished summary
    meta = {
        "source": source,
        "style": config["prompt_type"],
        "model": config.get("model"),
        "mode": "Video" if config["visual"] else "Transcript",
        "generated_at": datetime.now(),
        "incomplete": bool(config.get("incomplete")),
    }
    outcome["item"] = history_item(source, summary, meta, context["provider"], transcript)
    if context["keep_history"]:
        try:
            save_summary_to_disk(source, summary, config["output_dir"], meta)
        except OSError as exc:
            outcome["warning"] = f"The summary is ready, but could not be saved to disk: {exc}"


def _store_job_result(job):
    """Move a finished job into session state.

    Session state access can be interrupted by a rerun. The outcome is built
    once and the job released last, so an interrupted store is simply repeated.
    """
    outcome = job.context.get("outcome")
    if outcome is None:
        outcome = job.context["outcome"] = _job_outcome(job)
    item = outcome["item"]
    if item is not None:
        older = [entry for entry in st.session_state.history if entry is not item]
        st.session_state.history = [item, *older][:HISTORY_LIMIT]
        st.session_state.current_summary = item["summary"]
        st.session_state.current_transcript = item["transcript"]
        st.session_state.current_meta = item["meta"]
        st.session_state.show_history_item = None
    st.session_state["last_job"] = outcome
    st.session_state["active_job"] = None


def _render_last_job(outcome):
    failed = outcome["error"] is not None
    with st.status(
        "Failed" if failed else "Complete",
        state="error" if failed else "complete",
        expanded=failed,
    ):
        for line in outcome["logs"]:
            st.write(line)
        if failed:
            st.error(f"Error: {outcome['error']}")
            with st.expander("Details"):
                st.code(outcome["details"])
    if outcome["warning"]:
        st.warning(outcome["warning"])


def _render_active_job():
    """The only status renderer, used for new, resumed and finished jobs.

    Returns True when a job just finished: the controls drawn before this
    point still show it as running, so the page must be redrawn.
    """
    job = st.session_state.get("active_job")
    if job is None:
        if st.session_state.get("last_job"):
            _render_last_job(st.session_state["last_job"])
        return False
    status_ctx = st.status("Processing...", expanded=False)
    with status_ctx:
        _await_job(job, status_ctx)
    _store_job_result(job)
    return True


def _run_again_options(key, disabled):
    """Buttons that deliberately skip saved work; returns the clicked one's run options."""
    with st.expander("Run again"):
        st.caption("Run reuses matching work saved in this session. These options do not.")
        again_col, refresh_col = st.columns(2)
        with again_col:
            regenerate = st.button(
                "Generate again", key=f"regenerate_{key}", disabled=disabled, use_container_width=True,
                help="Ask the model for a new answer. Keeps the saved media and transcript.",
            )
        with refresh_col:
            refresh = st.button(
                "Refresh source", key=f"refresh_{key}", disabled=disabled, use_container_width=True,
                help="Fetch and process the source again, then ask the model for a new answer.",
            )
    if refresh:
        return {"refresh": True}
    return {"regenerate": True} if regenerate else None


def _render_url_tab(sidebar, file_config):
    col1, col2 = st.columns([4, 1])
    with col1:
        video_url = st.text_input(
            "Video URL",
            placeholder="Paste a video link",
            label_visibility="collapsed",
        )
    with col2:
        url_btn = st.button(
            "Run", type="primary", use_container_width=True, key="run_url",
            disabled=st.session_state.get("active_job") is not None,
        )

    st.caption(_run_note(sidebar, video_url))
    run_options = _run_again_options("url", st.session_state.get("active_job") is not None)
    if (url_btn or run_options) and video_url:
        if not video_url.startswith("http"):
            st.warning("URL must start with http or https")
            return
        source_type = url_source_type(video_url)
        try:
            _start_job(
                video_url, video_url, source_type, sidebar["force_download"], sidebar, file_config,
                run_options=run_options,
            )
        except ConfigurationError as exc:
            st.error(str(exc))
        else:
            st.rerun()  # redraw the controls as busy

    st.markdown(
        '<p class="composer-note">YouTube, X, TikTok, Instagram, Reddit, '
        "Facebook, Drive, Dropbox and local files</p>",
        unsafe_allow_html=True,
    )


def _paste_notice(previous, text: str) -> str:
    """Say what the paste did, especially when it replaced something."""
    characters = f"{len(text):,} characters"
    if previous is None:
        return f"\u2713 Pasted text from clipboard ({characters})."
    if previous["bytes"] == text.encode("utf-8"):
        return (
            f"\u2713 Pasted the same clipboard text again, "
            f"nothing changed ({characters})."
        )
    return f"\u2713 Pasted text replaced {previous['name']} ({characters})."


def _consume_clipboard_paste():
    """Move text pasted from the clipboard into the upload slot.

    The hidden input is only transport: the browser writes into it and
    this callback (which runs before the rerun) stores the text as a
    plain ``.txt`` source, replacing any uploaded file. The widget is
    cleared so the same text can be pasted again; confirmation survives reruns.
    """
    text = st.session_state.get(CLIPBOARD_PASTE_KEY, "")
    if not text.strip():
        return

    previous = get_uploaded_file_state()
    st.session_state.pop("uploaded_file_widget", None)
    remember_uploaded_bytes(
        CLIPBOARD_FILE_NAME, text.encode("utf-8"), origin=CLIPBOARD_ORIGIN
    )
    st.session_state[CLIPBOARD_PASTE_KEY] = ""
    st.session_state[CLIPBOARD_NOTICE_KEY] = _paste_notice(previous, text)


def _render_file_tab(sidebar, file_config):
    # Paste first, full width, so it lines up with the uploader box below
    # instead of floating beside it at a different height. The status line
    # inside the button block carries the paste confirmation across reruns.
    loaded = get_uploaded_file_state()
    if not (loaded and loaded.get("origin") == CLIPBOARD_ORIGIN):
        # Nothing pasted is loaded any more (cleared, or superseded by a
        # file upload): drop the stale confirmation.
        st.session_state.pop(CLIPBOARD_NOTICE_KEY, None)
    paste_from_clipboard_button(
        CLIPBOARD_PASTE_KEY,
        st.session_state.theme,
        notice=st.session_state.get(CLIPBOARD_NOTICE_KEY, ""),
    )

    uploaded = st.file_uploader(
        "Drop a file",
        type=_UPLOAD_TYPES,
        label_visibility="collapsed",
        key="uploaded_file_widget",
    )

    # Paste target the clipboard button writes into; also usable with Ctrl+V
    # when the browser blocks clipboard reads (hence not hidden).
    st.text_area(
        "Pasted text",
        key=CLIPBOARD_PASTE_KEY,
        height=80,
        placeholder="Or paste with Ctrl+V",
        label_visibility="collapsed",
        on_change=_consume_clipboard_paste,
    )

    remember_uploaded_file(uploaded)
    uploaded_state = get_uploaded_file_state()

    if uploaded_state:
        st.caption(f"Ready to run with: {uploaded_state['name']}")
    st.caption(_run_note(sidebar, uploaded_state["name"] if uploaded_state else ""))

    run_disabled = uploaded_state is None or st.session_state.get("active_job") is not None
    run_col, clear_col = st.columns([3, 1])
    with run_col:
        run_clicked = st.button(
            "Run", type="primary", use_container_width=True, key="run_file",
            disabled=run_disabled,
        )
    with clear_col:
        clear_clicked = st.button(
            "Clear", use_container_width=True, key="clear_uploaded_file",
            disabled=uploaded_state is None,
        )
    run_options = _run_again_options("file", run_disabled)

    if clear_clicked:
        clear_uploaded_file_state()
        st.rerun()

    if run_clicked or run_options:
        if not uploaded_state:
            return
        file_ext = Path(uploaded_state["name"]).suffix.lower()
        is_text_file = file_ext in TEXT_EXTENSIONS
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext, mode="wb") as tmp:
                tmp_path = tmp.name
                tmp.write(uploaded_state["bytes"])
            _start_job(
                tmp_path, uploaded_state["name"],
                "TXT" if is_text_file else "Local File", not is_text_file,
                sidebar, file_config, cleanup=lambda: _remove_quietly(tmp_path),
                source_id=upload_source_id(uploaded_state["bytes"]), run_options=run_options,
            )
        except Exception as e:
            if tmp_path:
                _remove_quietly(tmp_path)
            st.error(f"Error: {e}")
        else:
            st.rerun()  # redraw the controls as busy


def _print_pdf_button(content, file_type, meta):
    """Download a printable PDF, laid out only when clicked.

    The pdf settings are checked now: a mistake in them disables the button
    and says why, as a failed click would only report a generic error.
    """
    shown = ("source",) if file_type == "transcript" else ("source", "style", "model")
    # generated_at keeps the original date when an older result is printed.
    meta = {key: meta[key] for key in (*shown, "generated_at") if key in meta}
    settings = None
    problem = None if pdf_available() else INSTALL_HINT
    if problem is None:
        try:
            settings = load_pdf_settings()
            check_settings(settings)
        except PdfExportError as exc:
            problem = str(exc)

    def _layout():
        return render_pdf(content, kind=file_type, settings=settings, **meta)

    st.download_button(
        "Print PDF",
        data=_layout if problem is None else b"",
        file_name=f"{file_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
        mime="application/pdf",
        on_click="ignore",
        disabled=problem is not None,
        help=problem,
        use_container_width=True,
        key=f"print_{file_type}",
    )


def _render_result_actions(content, view, meta=None):
    content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
    published = st.session_state.tinypaste_results.get(view)
    if published is None or published["hash"] != content_hash:
        published = {"hash": content_hash, "url": None, "error": None}
        st.session_state.tinypaste_results[view] = published

    file_type = "summary" if view == "OUTPUT" else "transcript"
    extension = "md" if view == "OUTPUT" else "txt"
    mime = "text/markdown" if view == "OUTPUT" else "text/plain"
    col_dl, col_pdf, col_copy, col_publish = st.columns([1, 1, 1.3, 1])
    with col_dl:
        st.download_button(
            "Download",
            data=content,
            file_name=f"{file_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.{extension}",
            mime=mime,
            use_container_width=True,
            key=f"download_{file_type}",
        )
    with col_pdf:
        _print_pdf_button(content, file_type, meta or {})
    with col_copy:
        copy_to_clipboard(content, st.session_state.theme, key=f"copy_{file_type}")
    with col_publish:
        if st.button(
            "Publish",
            use_container_width=True,
            key=f"publish_tinypaste_{file_type}",
        ):
            try:
                published["url"] = publish_to_tinypaste(content)
                published["error"] = None
            except TinypastePublishError as error:
                published["url"] = None
                published["error"] = str(error)

    if published["url"]:
        url = published["url"]
        st.markdown(f"Published to tinypaste: [{url}]({url})")
    elif published["error"]:
        st.error(published["error"])


def _result_details(meta):
    generated_at = meta.get("generated_at")
    parts = (
        meta.get("style"),
        meta.get("model"),
        f"{meta['mode']} mode" if meta.get("mode") else None,
        f"{generated_at:%Y-%m-%d %H:%M}" if generated_at else None,
    )
    return " · ".join(part for part in parts if part)


def _render_summary_panel():
    display_summary = None
    display_transcript = None
    display_meta = {}
    if st.session_state.show_history_item is not None:
        idx = st.session_state.show_history_item
        if idx < len(st.session_state.history):
            item = st.session_state.history[idx]
            st.info(f"Viewing: {item['source']}")
            display_summary = item["summary"]
            display_transcript = item.get("transcript")
            display_meta = item.get("meta") or {"source": item["source"]}
            if st.button("Close"):
                st.session_state.show_history_item = None
                st.rerun()
    elif st.session_state.current_summary:
        display_summary = st.session_state.current_summary
        display_transcript = st.session_state.current_transcript
        display_meta = st.session_state.get("current_meta") or {}

    if not display_summary:
        return

    st.divider()
    if details := _result_details(display_meta):
        st.caption(details)
    if display_meta.get("incomplete"):
        st.warning("Some sections are missing; each gap is marked [Incomplete: …]. Use Run to try them again.")
    output_tab, transcript_tab = st.tabs(["Summary", "Transcript"])
    with output_tab:
        _render_result_actions(display_summary, "OUTPUT", display_meta)
        render_summary_with_mermaid(display_summary)
    with transcript_tab:
        if display_transcript:
            _render_result_actions(display_transcript, "TRANSCRIPT", display_meta)
            st.text_area(
                "Transcript", display_transcript, height=420, label_visibility="collapsed"
            )
        else:
            st.info("No cached transcript is available for this result.")


def main():
    """Streamlit page entry point."""
    st.set_page_config(
        page_title="Summarize",
        page_icon="S",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    # Re-read config every run so EDIT CONFIG changes apply immediately.
    file_config = load_config()
    init_session_state(file_config["defaults"])
    st.markdown(get_custom_css(st.session_state.theme), unsafe_allow_html=True)

    prompt_types = get_available_prompts()
    sidebar = _render_sidebar(
        file_config["providers"], file_config.get("default_provider"), file_config["defaults"], prompt_types
    )

    # -- Main area --
    st.markdown(
        '<header class="app-head">'
        '<h1 class="app-title">Summarize</h1>'
        '<p class="app-tagline">Turn a long video into a distilled markdown document.</p>'
        "</header>",
        unsafe_allow_html=True,
    )

    tab_url, tab_file = st.tabs(["URL", "File"])
    with tab_url:
        _render_url_tab(sidebar, file_config)
    with tab_file:
        _render_file_tab(sidebar, file_config)

    # Stable location on every run; never create status panels inside tabs.
    with st.container(key="processing_status"):
        job_finished = _render_active_job()
    if job_finished:
        st.rerun()

    _render_summary_panel()

    st.divider()
    st.markdown(
        f'<p class="app-footer">'
        f'<a href="{GITHUB_URL}" target="_blank" rel="noopener noreferrer">GitHub</a>'
        f' · '
        f'<a href="{DOCS_URL}" target="_blank" rel="noopener noreferrer">Docs</a>'
        f"</p>",
        unsafe_allow_html=True,
    )
