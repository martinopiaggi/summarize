"""Whole-page Streamlit behavior: control state, reuse options, upload identity and history."""

import asyncio
import sys
import threading
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import patch

import pytest

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest

from summarizer import reuse, transcript_cache
from summarizer.api_utils import url_source_type
from summarizer.pdf import parse_saved_summary
from webapp.history import load_history_from_disk, save_summary_to_disk
from webapp.state import UPLOADED_FILE_STATE_KEY, upload_source_id
from webapp.summarization import job_config, may_have_video, run_summarization

CONFIG = """
default_provider: gemini
providers:
  gemini:
    base_url: https://generativelanguage.googleapis.com/v1beta/openai
    model: gemini-3.5-flash-lite
  openai-vision:
    base_url: https://api.openai.com/v1
    model: gpt-6.3-astra
    visual-input-mode: upload
    visual: true
    prompt-type: Distill Wisdom
defaults:
  prompt-type: Questions and answers
"""
URL = "https://example.test/a/long/path/that/goes/well/beyond/fifty/characters/video?id=123"


@pytest.fixture
def page(tmp_path, monkeypatch):
    """The real page on a temporary config; ``page.run`` stands in for the pipeline."""
    path = tmp_path / "summarizer.yaml"
    path.write_text(CONFIG, encoding="utf-8")
    monkeypatch.setattr("webapp.config.CONFIG_PATH", path)
    with patch("webapp.ui.run_summarization", return_value="The summary") as run:
        yield SimpleNamespace(run=run, config=path, open=lambda: AppTest.from_string(
            "from webapp.ui import main\nmain()", default_timeout=15
        ).run())


def _box(app, label):
    return next(box for box in app.selectbox if box.label == label)


def _check(app, label):
    return next((box for box in app.checkbox if box.label == label), None)


def _run_url(app, url=URL):
    next(box for box in app.text_input if box.label == "Video URL").set_value(url)
    app.button(key="run_url").click().run()
    assert not app.exception
    return app


def _captions(app):
    return " ".join(caption.value for caption in app.caption)


def test_finished_job_enables_run_and_shows_its_history_button_at_once(page):
    app = _run_url(page.open())

    assert app.session_state.current_summary == "The summary"
    assert app.session_state.active_job is None
    assert app.button(key="run_url").disabled is False
    assert app.button(key="hist_0").label == "The summary"
    assert [status.label for status in app.status] == ["Complete"]


def test_failed_job_enables_run_and_keeps_its_error(page):
    page.run.side_effect = RuntimeError("provider said no")
    app = _run_url(page.open())

    assert app.button(key="run_url").disabled is False
    assert [error.value for error in app.error] == ["Error: provider said no"]
    app.run()
    assert [error.value for error in app.error] == ["Error: provider said no"]

    page.run.side_effect = None
    _run_url(app)
    assert not app.error


def test_a_resumed_job_locks_every_action_until_it_finishes(page):
    import streamlit as st

    release = threading.Event()

    def slow(config, status):
        assert release.wait(10)
        return "Late summary"

    page.run.side_effect = slow
    actions = ("run_url", "run_file", "clear_saved_work")
    app = page.open()
    # Leave the page mid-run, like a user interaction does.
    with patch("webapp.ui._await_job", side_effect=lambda job, status: st.stop()):
        _run_url(app)
        assert all(app.button(key=key).disabled for key in actions)
    release.set()
    app.run()

    assert page.run.call_count == 1
    assert app.session_state.current_summary == "Late summary"
    assert not any(app.button(key=key).disabled for key in actions if key != "run_file")


def test_closing_history_returns_to_the_current_result(page):
    page.run.side_effect = ["First summary", "Second summary"]
    app = _run_url(_run_url(page.open()))

    app.button(key="hist_1").click().run()
    assert any("First summary" in block.value for block in app.markdown)
    next(button for button in app.button if button.label == "Close").click().run()

    assert app.session_state.current_summary == "Second summary"
    assert any("Second summary" in block.value for block in app.markdown)


def test_switching_providers_and_back_keeps_manual_choices(page):
    app = page.open()
    _box(app, "Style").select("Tutorial").run()
    _box(app, "Provider").select("openai-vision").run()
    assert _box(app, "Style").value == "Distill Wisdom"
    assert _check(app, "Visual mode").value is True
    _check(app, "Visual mode").uncheck().run()

    _box(app, "Provider").select("gemini").run()
    assert _box(app, "Style").value == "Tutorial"
    _box(app, "Provider").select("openai-vision").run()
    assert _check(app, "Visual mode").value is False
    assert not app.exception


def test_edited_config_defaults_still_reach_the_controls(page):
    app = page.open()
    page.config.write_text(CONFIG.replace("Questions and answers", "Tutorial"), encoding="utf-8")
    app.run()
    assert _box(app, "Style").value == "Tutorial"


def test_mode_is_shown_and_openai_retention_is_opt_in(page):
    app = page.open()
    keep = "Keep uploaded video on OpenAI for 1 hour"
    assert "Transcript mode" in _captions(app) and _check(app, keep) is None

    _box(app, "Provider").select("openai-vision").run()
    assert _check(app, keep).value is False
    assert "uploaded to OpenAI and deleted right after use" in _captions(app)

    _check(app, keep).check().run()
    assert "uploaded to OpenAI and kept there for 1 hour" in _captions(app)
    with patch("webapp.ui.job_config", side_effect=job_config) as build:
        _run_url(app)
    assert build.call_args.args[3]["openai_upload_ttl_seconds"] == 3600


@pytest.mark.parametrize("ttl, label", [(7200, "Keep uploaded video on OpenAI for 2 hours"), (60, None)])
def test_configured_retention_is_honored_or_rejected(page, ttl, label):
    page.config.write_text(f"{CONFIG}  openai-upload-ttl-seconds: {ttl}\n", encoding="utf-8")
    app = page.open()
    _box(app, "Provider").select("openai-vision").run()
    if label:
        assert _check(app, label).value is True and not app.error
    else:
        assert "openai-upload-ttl-seconds must be" in app.error[0].value


def test_both_tabs_offer_only_the_standard_run_action(page):
    app = _run_url(page.open())
    assert {button.key for button in app.button if button.label == "Run"} == {"run_url", "run_file"}
    assert not any(panel.label == "Run again" for panel in app.expander)
    assert not {"Generate again", "Refresh source"} & {button.label for button in app.button}
    config = page.run.call_args.args[0]
    assert not config.get("regenerate") and not config.get("refresh")
    assert not config.get("cache_source_id")


def test_finished_result_reads_its_transcript(page):
    with patch("webapp.ui.get_cached_transcript", return_value=("00:00:00 words", "key", "memory")):
        app = _run_url(page.open())
    assert app.session_state.current_transcript == "00:00:00 words"


def test_uploads_keep_one_identity_and_sessions_never_share_a_scope(page):
    def upload(app, data):
        app.session_state[UPLOADED_FILE_STATE_KEY] = {
            "name": "clip.mp4", "type": "video/mp4", "bytes": data, "origin": "upload",
        }
        app.run()
        app.button(key="run_file").click().run()
        assert not app.exception
        return page.run.call_args.args[0]

    app = page.open()
    first, again, changed = (upload(app, data) for data in (b"same", b"same", b"other"))
    elsewhere = upload(page.open(), b"same")

    assert first["source_url_or_path"] != again["source_url_or_path"]
    assert first["cache_source_id"] == again["cache_source_id"] == upload_source_id(b"same")
    assert changed["cache_source_id"] != first["cache_source_id"]
    assert first["cache_scope"] == again["cache_scope"] != elsewhere["cache_scope"]


def test_clear_saved_work_only_clears_this_session(page, monkeypatch):
    cleared = []
    monkeypatch.setitem(sys.modules, "summarizer.reuse", SimpleNamespace(clear_cache=lambda scope, settings: cleared.append(scope)))
    app = _run_url(page.open())
    app.button(key="clear_saved_work").click().run()

    assert not app.exception
    assert cleared == [page.run.call_args.args[0]["cache_scope"]]
    assert app.session_state.current_summary == "The summary"


def test_clear_saved_work_covers_all_session_roots(page, tmp_path, monkeypatch):
    monkeypatch.delenv("SUMMARIZER_CACHE_DIR", raising=False)
    generated = []

    def save(config, status):
        async def generate():
            generated.append(config["source_url_or_path"])
            return f"Summary {len(generated)}"

        transcript_cache.put_cached_transcript(config, "A transcript")
        with reuse.job(config):
            return asyncio.run(reuse.analysis(config, "section", generate))

    def configure(root, transcript_dir=None):
        settings = f"{CONFIG}  output-dir: {root}\n  cache-results-persist: true\n  cache-transcript-persist: true\n"
        if transcript_dir:
            settings += f"  cache-transcript-dir: {transcript_dir}\n"
        page.config.write_text(settings, encoding="utf-8")

    def cache_files():
        return set(tmp_path.rglob("*.json")) | set(tmp_path.rglob("*.txt"))

    page.run.side_effect = save
    first, second = tmp_path / "first", tmp_path / "second"
    configure(first)
    other = _run_url(page.open())
    preserved = cache_files()
    assert len(preserved) == 2
    history = first / "history.md"
    history.write_text("Saved summary", encoding="utf-8")
    app = _run_url(page.open())
    configure(second, tmp_path / "custom-one")
    _run_url(app, URL + "-2")
    configure(second, tmp_path / "custom-two")
    _run_url(app, URL + "-3")
    monkeypatch.setenv("SUMMARIZER_CACHE_DIR", str(tmp_path / "env-transcripts"))
    configure(second)
    _run_url(app, URL + "-4")
    assert len(cache_files() - preserved) == 8
    app.button(key="clear_saved_work").click().run()
    assert not app.exception and not app.error
    assert cache_files() == preserved
    assert history.read_text(encoding="utf-8") == "Saved summary"
    assert len(app.session_state.history) == 4

    monkeypatch.delenv("SUMMARIZER_CACHE_DIR")
    configure(first)
    _run_url(app)
    assert app.session_state.current_summary == "Summary 6"
    _run_url(other)
    assert other.session_state.current_summary == "Summary 1"
    for session in (app, other):
        session.button(key="clear_saved_work").click().run()


def test_clear_saved_work_continues_after_failure_and_retries(page, tmp_path):
    app = page.open()
    for root in (tmp_path / "one", tmp_path / "two"):
        page.config.write_text(f"{CONFIG}  output-dir: {root}\n", encoding="utf-8")
        _run_url(app)
    with patch("summarizer.reuse.clear_cache", side_effect=[OSError("read-only"), None, None]) as clear:
        app.button(key="clear_saved_work").click().run()
        assert clear.call_count == 2
        assert "read-only" in app.error[0].value
        assert not app.toast
        app.button(key="clear_saved_work").click().run()
        assert not app.error and app.toast[0].value == "Saved work cleared."
        assert clear.call_count == 3 and clear.call_args == clear.call_args_list[0]


def test_incomplete_result_is_flagged(page):
    def partial(config, status):
        config["incomplete"] = True
        return "Part\n\n[Incomplete: section 2]"

    page.run.side_effect = partial
    app = _run_url(page.open())
    assert any("Some sections are missing" in warning.value for warning in app.warning)


def test_failed_disk_save_does_not_hide_the_summary(page):
    page.config.write_text(f"{CONFIG}  keep-history: true\n", encoding="utf-8")
    with patch("webapp.history.load_history_from_disk", return_value=[]), patch(
        "webapp.ui.save_summary_to_disk", side_effect=OSError("disk full")
    ):
        app = _run_url(page.open())
    assert app.session_state.current_summary == "The summary"
    assert not app.error
    assert any("disk full" in warning.value for warning in app.warning)


# ── effective mode ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("source, expected", [
    ("clip.mp4", True), ("clip.webm", True), ("talk.MP3", False), ("notes.txt", False),
    ("https://e.test/watch.html", True), ("https://e.test/talk.mp3?sig=1", False),
    ("https://www.dropbox.com/s/a/talk.mp3?dl=0", False),
    ("https://dl.dropboxusercontent.com/s/a/talk%2EM4A?dl=1", False),
    ("https://drive.google.com/a/talk.wav#share", False),
    ("https://www.dropbox.com/s/a/clip.mp4?dl=0", True),
    ("https://drive.google.com/file/d/id/view?name=talk.mp3", True),
])
def test_text_and_audio_never_use_visual_mode(source, expected):
    assert may_have_video(source) is expected
    kind = url_source_type(source) if source.startswith("http") else "TXT" if source.endswith("txt") else "Local File"
    config = job_config(source, kind, False, {"verbose": False, "visual": True}, {})
    assert config["visual"] is expected


@pytest.mark.parametrize("source, grammar, visual, scored", [
    ("notes.txt", False, False, True),
    ("audio.MP3", False, False, True),
    ("https://example.test/talk.mp3?sig=1", False, False, True),
    ("https://www.dropbox.com/s/a/talk.mp3?dl=0", False, False, True),
    ("https://www.dropbox.com/s/a/video.mp4?dl=0", False, True, False),
    ("notes.txt", True, False, False),
])
def test_jev_disclosure_matches_the_scorer_before_run(page, source, grammar, visual, scored):
    page.config.write_text(CONFIG.replace("defaults:", """  scorer:
    base_url: https://openrouter.ai/api/v1
    api_key: fake-scorer-key
defaults:
  api_key: fake-summary-key
  use-jev-prefiltering: true
  visual: true"""), encoding="utf-8")
    app = page.open()
    if grammar:
        _box(app, "Style").select("Only grammar correction with highlights").run()
    if source.startswith("https:"):
        tab, button = 0, "run_url"
        next(box for box in app.text_input if box.label == "Video URL").set_value(source).run()
    else:
        tab, button = 1, "run_file"
        app.session_state[UPLOADED_FILE_STATE_KEY] = {"name": source, "bytes": b"source"}
        app.run()

    preview = _captions(app.tabs[tab])
    assert ("Video mode" if visual else "Transcript mode") in preview
    assert ("text to scorer" if scored else "JEV bypassed") in preview
    assert not any("Visual mode and grammar correction bypass JEV" in w.value for w in app.warning)
    page.run.side_effect = run_summarization
    with (
        patch("summarizer.core.get_transcript", return_value="One example sentence."),
        patch("summarizer.core._visual", return_value="Video summary") as video,
        patch("summarizer.api.process_chunk", return_value="Text summary"),
        patch("summarizer.jev.score_units", return_value={"keep_0": 1}) as score,
    ):
        app.button(key=button).click().run()
    assert not app.exception and not app.error
    config = page.run.call_args.args[0]
    assert config["visual"] is visual
    assert bool(config["jev_provider_config"]) is scored
    assert video.await_count == int(visual)
    assert score.await_count == int(scored)


def test_jev_provider_required_only_for_sources_that_use_scoring(page, monkeypatch):
    page.config.write_text(f"{CONFIG}  visual: true\n  use-jev-prefiltering: true\n", encoding="utf-8")
    app = _run_url(page.open())
    assert not app.error and page.run.call_count == 1
    audio = "https://www.dropbox.com/s/a/talk.mp3?dl=0"
    next(box for box in app.text_input if box.label == "Video URL").set_value(audio).run()
    assert "JEV requires" in _captions(app.tabs[0])
    app.button(key="run_url").click().run()
    assert "jev-provider" in app.error[0].value and page.run.call_count == 1

    # A template can request grammar correction even if its display name does not.
    monkeypatch.setattr("summarizer.prompts._prompts_cache", {"Proofread": "Correct grammatical errors in {text}"})
    app.run()
    assert "JEV bypassed" in _captions(app.tabs[0])
    app.button(key="run_url").click().run()
    assert not app.error and page.run.call_count == 2
    assert page.run.call_args.args[0]["jev_provider_config"] is None


def test_pipeline_flags_come_back_without_the_api_key():
    def pipeline(config):
        config.update(api_key="secret", incomplete=True, cache_scope="web-1/namespaced")
        return "text"

    config = {"cache_scope": "web-1"}
    with patch("summarizer.core.main", side_effect=pipeline):
        assert run_summarization(config, SimpleNamespace(write=print)) == "text"
    assert config == {"cache_scope": "web-1/namespaced", "incomplete": True}


# ── saved history ────────────────────────────────────────────────────────────

WHEN = datetime(2026, 1, 2, 3, 4, 5)


def test_saved_history_restores_the_full_source_and_metadata(tmp_path):
    meta = {
        "source": URL, "style": "Odd --> style", "model": "a/b--c", "mode": "Video",
        "generated_at": WHEN, "incomplete": True,
    }
    save_summary_to_disk(URL, "# Title\n\nBody", str(tmp_path), meta)
    [item] = load_history_from_disk(str(tmp_path))

    assert item["source"] == URL and item["summary"] == "# Title\n\nBody"
    assert item["meta"] == meta and item["prompt_type"] == "Odd --> style"
    assert (item["provider"], item["timestamp"]) == ("Title", "Jan 02 03:04")

    text = next(tmp_path.glob("*.md")).read_text(encoding="utf-8")
    assert text.count("-->") == 1
    assert parse_saved_summary(text)[1:] == (URL, WHEN)


def test_files_without_metadata_still_load(tmp_path):
    (tmp_path / "watch_20260102_030405.md").write_text(
        f"# Summary for: {URL}\n\nGenerated on: 2026-01-02 03:04:05\n\nOld body", encoding="utf-8"
    )
    (tmp_path / "notes.md").write_text("one\ntwo\nthree\nfour\nfive\nsix", encoding="utf-8")
    (tmp_path / "broken.md").write_bytes(b"\xff\xfe\xff")
    items = {item["source"]: item for item in load_history_from_disk(str(tmp_path))}

    assert set(items) == {URL, "notes"}
    assert items[URL]["summary"] == "Old body" and items[URL]["meta"]["generated_at"] == WHEN
    assert items["notes"]["summary"].startswith("one\ntwo")


def test_pdf_hides_the_metadata_comment(tmp_path):
    pytest.importorskip("markdown_it")
    from summarizer.pdf.markup import summary_to_typst

    save_summary_to_disk("clip.mp4", "# Title\n\nBody", str(tmp_path), {"style": "Tutorial", "generated_at": WHEN})
    body, _, _ = parse_saved_summary(next(tmp_path.glob("*.md")).read_text(encoding="utf-8"))
    title, typst = summary_to_typst(body)
    assert title == "Title" and "summarize" not in typst
