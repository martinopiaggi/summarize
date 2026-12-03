from unittest.mock import patch

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest


SCRIPT = '''
import streamlit as st
from webapp.state import init_session_state
from webapp.ui import _render_file_tab, _render_summary_panel, _render_url_tab
init_session_state({})
st.session_state.theme = "system"
sidebar = {
    "provider_config": {"base_url": "https://summary", "model": "summary"},
    "prompt_type": "Questions and answers", "chunk_size": 10000,
    "force_download": False, "language": "auto", "output_language": "auto",
    "speed": 1.0, "transcription_method": "Cloud Whisper", "whisper_model": "tiny",
    "verbose": False, "visual": False,
}
if st.session_state.get("seed_summary"):
    st.session_state.current_summary = "Summary text"
    st.session_state.current_transcript = "00:00:00 cached transcript"
_render_url_tab(sidebar, {})
_render_file_tab(sidebar, {})
_render_summary_panel()
'''


def _result_app():
    app = AppTest.from_string(SCRIPT)
    app.session_state["seed_summary"] = True
    return app


def test_only_run_buttons_remain_for_url_and_file():
    app = AppTest.from_string(SCRIPT).run()
    assert not app.exception
    assert [button.label for button in app.button].count("Run") == 2
    assert "JUST TRANSCRIPT" not in [button.label for button in app.button]


def test_tabs_show_output_and_complete_cached_transcript():
    app = _result_app().run()
    assert not app.exception
    assert [tab.label for tab in app.tabs] == ["Summary", "Transcript"]
    assert not any(getattr(s, "value", "") == "COMPLETE" for s in app.success)
    assert any(area.value == "00:00:00 cached transcript" for area in app.text_area)


def test_each_tab_actions_use_its_own_content():
    app = _result_app()
    with patch("webapp.ui.st.download_button") as download, patch(
        "webapp.ui.copy_to_clipboard"
    ) as copy, patch(
        "webapp.ui.publish_to_tinypaste", side_effect=["https://example.test/summary", "https://example.test/transcript"]
    ) as publish:
        app.run()
        assert not app.exception
        downloads = {call.kwargs["key"]: call.kwargs for call in download.call_args_list}
        assert downloads["download_summary"]["data"] == "Summary text"
        assert downloads["download_summary"]["file_name"].endswith(".md")
        assert downloads["download_summary"]["mime"] == "text/markdown"
        assert downloads["download_transcript"]["data"] == "00:00:00 cached transcript"
        assert downloads["download_transcript"]["file_name"].endswith(".txt")
        assert downloads["download_transcript"]["mime"] == "text/plain"
        copy.assert_any_call("Summary text", "system", key="copy_summary")
        copy.assert_any_call("00:00:00 cached transcript", "system", key="copy_transcript")

        app.tabs[0].button[0].click().run()
        publish.assert_called_once_with("Summary text")
        assert app.session_state.tinypaste_results["OUTPUT"]["url"] == "https://example.test/summary"
        assert app.session_state.tinypaste_results["TRANSCRIPT"]["url"] is None

        app.tabs[1].button[0].click().run()
        assert publish.call_args.args == ("00:00:00 cached transcript",)
        assert app.session_state.tinypaste_results["TRANSCRIPT"]["url"] == "https://example.test/transcript"
        assert app.session_state.tinypaste_results["OUTPUT"]["url"] == "https://example.test/summary"


def test_summary_run_attaches_complete_transcript_to_its_history_item():
    script = '''
import streamlit as st
from webapp.state import init_session_state
from webapp.ui import _run_and_store
init_session_state({})
class Status:
    def update(self, **kwargs):
        pass
    def write(self, message):
        pass
sidebar = {
    "provider_config": {}, "provider": "test", "prompt_type": "Questions and answers",
    "chunk_size": 10000, "language": "auto", "output_language": "auto",
    "speed": 1.0, "transcription_method": "Cloud Whisper", "whisper_model": "tiny",
    "verbose": False,
}
_run_and_store("https://example.test/video", "Video", "Video URL", False, sidebar, {}, Status())
'''
    with patch("webapp.ui.run_summarization", return_value="new summary"), patch(
        "webapp.ui._lookup_cached_transcript", return_value="complete cached transcript"
    ):
        app = AppTest.from_string(script).run()
    assert not app.exception
    assert app.session_state.current_summary == "new summary"
    assert app.session_state.current_transcript == "complete cached transcript"
    assert app.session_state.history[0]["transcript"] == "complete cached transcript"
    # What the PDF header shows travels with the result, for history too.
    meta = {"source": "Video", "style": "Questions and answers", "model": None}
    assert app.session_state.current_meta == meta
    assert app.session_state.history[0]["meta"] == meta


def test_history_does_not_show_unrelated_current_transcript():
    app = _result_app()
    app.session_state.history = [{"source": "old source", "summary": "old summary"}]
    app.session_state.show_history_item = 0
    with patch("webapp.ui.st.download_button") as download, patch(
        "webapp.ui.copy_to_clipboard"
    ) as copy:
        app.run()
    assert not app.exception
    downloads = {call.kwargs["key"]: call.kwargs["data"] for call in download.call_args_list}
    assert set(downloads) == {"download_summary", "print_summary"}
    assert downloads["download_summary"] == "old summary"
    copy.assert_called_once_with("old summary", "system", key="copy_summary")
    assert any("No cached transcript" in info.value for info in app.info)
    assert not app.tabs[1].button


def test_history_uses_its_own_transcript():
    app = _result_app()
    app.session_state.history = [{
        "source": "old source", "summary": "old summary", "transcript": "old transcript",
    }]
    app.session_state.show_history_item = 0
    with patch("webapp.ui.st.download_button") as download, patch(
        "webapp.ui.copy_to_clipboard"
    ) as copy:
        app.run()
    assert not app.exception
    downloads = {call.kwargs["key"]: call.kwargs["data"] for call in download.call_args_list}
    assert downloads["download_transcript"] == "old transcript"
    copy.assert_any_call("old transcript", "system", key="copy_transcript")


def test_print_pdf_lays_out_each_tab_only_when_clicked():
    app = _result_app()
    app.session_state.current_meta = {"source": "https://youtu.be/abc", "style": "Summarization", "model": "m"}
    settings = {"font-size": "12pt"}  # the pdf: block of summarizer.yaml
    with patch("webapp.ui.st.download_button") as download, patch(
        "webapp.ui.pdf_available", return_value=True
    ), patch("webapp.ui.load_pdf_settings", return_value=settings), patch(
        "webapp.ui.render_pdf", return_value=b"%PDF-fake"
    ) as render:
        app.run()
        assert not app.exception
        buttons = {call.kwargs["key"]: call for call in download.call_args_list}
        summary_pdf = buttons["print_summary"]
        assert summary_pdf.args[0] == "Print PDF"
        assert summary_pdf.kwargs["mime"] == "application/pdf"
        assert summary_pdf.kwargs["file_name"].endswith(".pdf")
        assert summary_pdf.kwargs["on_click"] == "ignore" and not summary_pdf.kwargs["disabled"]
        render.assert_not_called()  # nothing is laid out before a click

        assert summary_pdf.kwargs["data"]() == b"%PDF-fake"
        render.assert_called_once_with(
            "Summary text",
            kind="summary",
            settings=settings,
            source="https://youtu.be/abc",
            style="Summarization",
            model="m",
        )
        buttons["print_transcript"].kwargs["data"]()
        render.assert_called_with(
            "00:00:00 cached transcript", kind="transcript", settings=settings, source="https://youtu.be/abc"
        )


def test_print_pdf_is_disabled_with_the_install_hint_without_the_extra():
    from summarizer.pdf import INSTALL_HINT

    app = _result_app()
    with patch("webapp.ui.st.download_button") as download, patch("webapp.ui.pdf_available", return_value=False):
        app.run()
    assert not app.exception
    print_button = next(call for call in download.call_args_list if call.kwargs["key"] == "print_summary")
    assert print_button.kwargs["disabled"] and print_button.kwargs["help"] == INSTALL_HINT


def test_print_pdf_is_disabled_and_says_why_when_a_pdf_setting_is_wrong():
    app = _result_app()
    with patch("webapp.ui.st.download_button") as download, patch(
        "webapp.ui.pdf_available", return_value=True
    ), patch("webapp.ui.load_pdf_settings", return_value={"font-size": 12}), patch("webapp.ui.render_pdf") as render:
        app.run()
    assert not app.exception and not render.called
    print_button = next(call for call in download.call_args_list if call.kwargs["key"] == "print_summary")
    assert print_button.kwargs["disabled"]
    assert print_button.kwargs["help"] == "summarizer.yaml pdf.font-size: 12 needs a unit, e.g. 11pt"
