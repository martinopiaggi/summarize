"""Telegram bot: delivery recovery, faithful restyles, command inputs and interruptions."""

import json
import threading
from unittest.mock import patch

import aiohttp
import pytest
import requests
import yaml
from urllib3.exceptions import NewConnectionError, MaxRetryError

from summarizer import core, reuse, transcript_cache, transcription, visual_api
from test_visual_media import make_clip, needs_ffmpeg
from summarizer.exceptions import SummarizerError
from summarizer.pdf import parse_saved_summary
from summarizer.telegram_bot import api as telegram_api
from summarizer.telegram_bot.api import TelegramAPI, TelegramError
from summarizer.telegram_bot.sender import MessageSender
from summarizer.telegram_bot.sources import url_source
from test_telegram_bot import (  # noqa: F401 (fixtures)
    CONFIG_YAML,
    FRIEND,
    GROUP,
    OWNER,
    FakeCore,
    _clear_transcript_cache,
    callback,
    config_path as bot_config_path,
    make_bot,
    message,
)

@pytest.fixture
def config_path(bot_config_path):  # noqa: F811 - pytest injects the imported fixture
    return bot_config_path


VIDEO = "https://youtu.be/dQw4w9WgXcQ"
TIMEOUT = TelegramError("Network error during sendRichMessage", ambiguous=True)


def buttons(params):
    return {b["text"]: b["callback_data"] for row in params["reply_markup"]["inline_keyboard"] for b in row}


def press(bot, data, **kwargs):
    bot.handle_update({"update_id": 90, **callback(data, **kwargs)})


def run(bot, text=VIDEO, **kwargs):
    bot.handle_update({"update_id": 1, "message": message(text, **kwargs)})
    bot.queue.run_pending()


def last_result(bot):
    return list(bot.results._items.values())[-1]


def restyle(bot, result, style):
    from summarizer.prompts import get_available_prompts

    press(bot, f"res:{result.id}:rs:{list(get_available_prompts()).index(style)}")
    bot.queue.run_pending()


def keep_history(config_path, tmp_path):
    out = tmp_path / "out"
    config_path.write_text(CONFIG_YAML + f"  keep-history: true\n  output-dir: {out}\n")
    return out


# ── delivery ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("error", [TIMEOUT, TelegramError("Forbidden", 403), ValueError("bug")])
def test_failed_delivery_keeps_the_summary_and_send_again_runs_no_model(tmp_path, config_path, error):
    out = keep_history(config_path, tmp_path)
    core = FakeCore()
    bot, api = make_bot(tmp_path, config_path, core=core)
    api.failures["sendRichMessage"] = error
    run(bot, message_id=7)

    notice = api.sent("editMessageText")[-1]
    assert "The summary is ready" in notice["text"] and "Failed" not in notice["text"]
    assert ("did not confirm" in notice["text"]) == getattr(error, "ambiguous", False)
    assert len(list(out.glob("*.md"))) == 1
    assert not api.sent("deleteMessage")

    del api.failures["sendRichMessage"]
    press(bot, buttons(notice)["📨 Send again"])
    assert api.sent("answerCallbackQuery")[-1]["text"] == "Sent"
    assert api.sent("sendRichMessage")[-1]["reply_parameters"]["message_id"] == 7
    assert api.sent("deleteMessage")[-1]["message_id"] == notice["message_id"]
    attempts = len(api.sent("sendRichMessage"))
    press(bot, buttons(notice)["📨 Send again"])
    assert api.sent("answerCallbackQuery")[-1]["text"] == "Already delivered"
    assert len(api.sent("sendRichMessage")) == attempts and len(core.configs) == 1


def test_undelivered_summary_is_found_again_through_status(tmp_path, config_path):
    bot, api = make_bot(tmp_path, config_path)
    offline = TelegramError("Network error")
    api.failures.update(sendRichMessage=offline, sendMessage=offline, editMessageText=offline)
    run(bot)
    api.failures.clear()

    bot.handle_update({"update_id": 2, "message": message("/status", user=FRIEND)})
    assert "Nothing running" in api.sent("sendMessage")[-1]["text"]  # not another chat's
    bot.handle_update({"update_id": 3, "message": message("/status")})
    press(bot, buttons(api.sent("sendMessage")[-1])["📨 Send again"])
    assert last_result(bot).undelivered is False
    bot.handle_update({"update_id": 4, "message": message("/status")})
    assert "Nothing running" in api.sent("sendMessage")[-1]["text"]


@pytest.mark.parametrize("rich", [True, False])
def test_send_again_resumes_after_the_parts_that_arrived(tmp_path, config_path, rich):
    core = FakeCore("\n\n".join(f"## Section {i}\n\n" + "word " * 700 for i in range(30)))
    bot, api = make_bot(tmp_path, config_path, core=core)
    bot.sender.rich_supported = rich
    method, call = ("sendRichMessage" if rich else "sendMessage"), api.call
    arrived, fail = [], [True]

    def flaky(name, params=None, **kwargs):
        text = (params or {}).get("text") or ((params or {}).get("rich_message") or {}).get("markdown", "")
        if name == method and "word word" in text:
            if len(arrived) == 2 and fail:
                raise TIMEOUT
            arrived.append(text)
        return call(name, params, **kwargs)

    api.call = flaky
    run(bot)
    assert len(arrived) == 2
    fail.clear()
    press(bot, f"res:{last_result(bot).id}:send")
    assert len(arrived) > 2 and len(set(arrived)) == len(arrived)
    assert "".join(arrived).count("## Section") == 30


def test_failed_attachment_leaves_the_delivered_summary_alone(tmp_path, config_path):
    out = keep_history(config_path, tmp_path)
    bot, api = make_bot(tmp_path, config_path)
    bot.store.update(OWNER, attach_markdown=True)
    api.failures["sendDocument"] = TelegramError("Bad Gateway", 502, ambiguous=True)
    run(bot)
    assert len(api.sent("sendRichMessage")) == 1 and len(list(out.glob("*.md"))) == 1
    assert not any("Failed" in m["text"] for m in api.sent("editMessageText"))
    assert ".md file may not" in api.sent("sendMessage")[-1]["text"]
    assert not last_result(bot).undelivered

    press(bot, f"res:{last_result(bot).id}:md")  # the button answers instead of hanging
    assert "did not confirm" in api.sent("answerCallbackQuery")[-1]["text"]


class FakeResponse:
    def __init__(self, status, body):
        self.status_code, self.body = status, body

    def json(self):
        if self.body is None:
            raise ValueError("not JSON")
        return self.body


REFUSED = requests.ConnectionError(MaxRetryError(None, "/", NewConnectionError(None, "refused")))
OK = FakeResponse(200, {"ok": True, "result": {"message_id": 1}})


@pytest.mark.parametrize(
    "method, outcome, calls, ambiguous",
    [
        ("sendMessage", requests.ReadTimeout("123:SECRET"), 1, True),
        ("sendMessage", requests.ConnectionError("Connection aborted"), 1, True),
        ("sendMessage", FakeResponse(502, None), 1, True),
        ("sendMessage", FakeResponse(200, None), 1, True),
        ("sendMessage", FakeResponse(400, {"ok": False, "error_code": 400}), 1, False),
        ("sendMessage", REFUSED, 2, None),
        ("sendMessage", requests.ConnectTimeout(), 2, None),
        ("sendMessage", FakeResponse(429, {"ok": False, "error_code": 429, "parameters": {"retry_after": 1}}), 2, None),
        ("editMessageText", requests.ReadTimeout(), 2, None),
        ("getMe", FakeResponse(502, None), 2, None),
    ],
)
def test_only_requests_that_cannot_post_twice_are_retried(monkeypatch, method, outcome, calls, ambiguous):
    monkeypatch.setattr(telegram_api.time, "sleep", lambda seconds: None)
    api, posted = TelegramAPI("123:SECRET"), []

    def post(url, **kwargs):
        posted.append(url)
        answer = outcome if len(posted) == 1 else OK
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(api._session(), "post", post)
    if ambiguous is None:
        assert api.call(method) == {"message_id": 1}
    else:
        with pytest.raises(TelegramError) as info:
            api.call(method)
        assert info.value.ambiguous is ambiguous and "SECRET" not in str(info.value)
    assert len(posted) == calls


def test_idle_connections_are_not_reused(monkeypatch):
    now, closed = [0.0], []
    monkeypatch.setattr(telegram_api.time, "monotonic", lambda: now[0])
    api = TelegramAPI("1:x")
    monkeypatch.setattr(api._session(), "close", lambda: closed.append(now[0]))
    for now[0] in (10.0, 100.0, 101.0):
        api._session()
    assert closed == [100.0]


# ── restyle and transcripts ──────────────────────────────────────────────────


def test_restyle_keeps_the_original_settings_and_reads_keys_again(tmp_path, config_path):
    config_path.write_text(CONFIG_YAML.replace("gpt-oss-120b", "gpt-oss-120b\n    api_key: sk-old"))
    core = FakeCore()
    bot, api = make_bot(tmp_path, config_path, core=core)
    bot.store.update(OWNER, output_language="Italian")
    run(bot)
    result = last_result(bot)
    assert core.configs[0]["api_key"] == "sk-old" and "sk-old" not in repr(result)

    bot.store.update(OWNER, output_language="French", visual=True, provider="gemini", force_download=True)
    config_path.write_text(config_path.read_text().replace("sk-old", "sk-new").replace("10000", "20000"))
    restyle(bot, result, "Research")
    first, second = core.configs
    changed = {key for key in first if first[key] != second.get(key)}
    assert changed == {"prompt_type", "api_key"}
    assert (second["prompt_type"], second["api_key"]) == ("Research", "sk-new")
    assert second["regenerate"] is False

    restyle(bot, last_result(bot), "Research")  # the same style again asks for a new answer
    assert core.configs[-1]["regenerate"] is True and core.configs[-1]["output_language"] == "Italian"


def test_restyle_never_sends_a_key_to_an_endpoint_it_was_not_set_for(tmp_path, config_path):
    core = FakeCore()
    bot, _ = make_bot(tmp_path, config_path, core=core)
    run(bot)
    data = yaml.safe_load(CONFIG_YAML)
    data["providers"]["groq"].update(base_url="https://elsewhere.example/v1", api_key="sk-elsewhere")
    config_path.write_text(yaml.safe_dump(data))
    restyle(bot, last_result(bot), "Research")
    assert core.configs[-1]["base_url"] == "https://api.groq.com/openai/v1"
    assert "api_key" not in core.configs[-1]


def test_jev_keys_are_not_kept_but_reach_a_restyle(tmp_path, config_path):
    data = yaml.safe_load(CONFIG_YAML)
    data["providers"]["openrouter"] = {"base_url": "https://openrouter.ai/api/v1", "model": "m", "api_key": "sk-jev"}
    data["defaults"]["use-jev-prefiltering"] = True
    config_path.write_text(yaml.safe_dump(data))
    core = FakeCore()
    bot, _ = make_bot(tmp_path, config_path, core=core)
    run(bot)
    assert "sk-jev" not in repr(last_result(bot))
    restyle(bot, last_result(bot), "Research")
    assert core.configs[1]["jev_provider_config"] == core.configs[0]["jev_provider_config"]


@pytest.mark.parametrize("persist", [False, True])
@pytest.mark.parametrize("upload", [False, True])
def test_old_restyle_does_not_replace_the_current_transcript(tmp_path, config_path, monkeypatch, persist, upload):
    monkeypatch.delenv("SUMMARIZER_CACHE_PERSIST", raising=False)
    monkeypatch.delenv("SUMMARIZER_CACHE_DIR", raising=False)
    if persist:
        monkeypatch.setenv("SUMMARIZER_CACHE_DIR", str(tmp_path / "transcripts"))
    source = {"text": VIDEO}
    if upload:
        source = {"text": None, "voice": {"file_id": "file", "file_unique_id": "id", "file_size": 5}}
    versions = iter(["A", "B"])
    monkeypatch.setattr(transcription, "_fetch_transcript", lambda config: next(versions))
    seen, configs = [], []

    def summarize(config):
        transcript = transcription.get_transcript(config)
        seen.append(transcript)
        configs.append(dict(config))
        return f"Summary of {transcript}"

    bot, api = make_bot(tmp_path, config_path, core=summarize)
    run(bot, **source)
    original = last_result(bot)
    transcript_cache.clear_cache()
    transcript_cache.clear_disk_cache(original.config)
    run(bot, **source)
    restyle(bot, original, "Research")
    styled = last_result(bot)
    assert styled.transcript == "A" and styled.job.source == original.job.source
    assert styled.config["cache_source_id"] == original.config["cache_source_id"]
    assert "_retained_transcript" not in styled.config
    assert reuse.source_id(configs[2]) == reuse.source_id(configs[0])
    if not upload:
        assert configs[2]["source_url_or_path"] == VIDEO
    if persist:
        assert [p.read_text() for p in (tmp_path / "transcripts").glob("*.txt")] == ["B"]
        transcript_cache.clear_cache()  # prove the next job gets B from disk
    run(bot, **source)
    assert seen == ["A", "B", "A", "B"]
    assert len(api.sent("download")) == (2 if upload else 0)


def test_transcript_belongs_to_the_result_not_to_the_url(tmp_path, config_path):
    bot, api = make_bot(tmp_path, config_path)
    run(bot)
    spoken = last_result(bot)
    bot.store.update(OWNER, visual=True)
    run(bot)
    press(bot, f"res:{last_result(bot).id}:tx")
    assert "visual mode has no transcript" in api.sent("answerCallbackQuery")[-1]["text"]

    transcript_cache.clear_cache()
    press(bot, f"res:{spoken.id}:tx")
    name, data = [files["document"] for method, _, files in api.calls if method == "sendDocument"][-1]
    assert name.endswith("_transcript.txt") and b"hello transcript" in data


@needs_ffmpeg
def test_visual_restyle_uses_the_original_download_and_never_stores_the_callback(
    tmp_path, config_path, monkeypatch
):
    from unittest.mock import AsyncMock

    monkeypatch.setenv("GROQ_API_KEY", "fake-only")
    send = AsyncMock(return_value="summary")
    monkeypatch.setattr(visual_api, "request_chat", send)
    bot, api = make_bot(tmp_path, config_path, core=core.main)
    bot.store.update(OWNER, visual=True)
    clip = tmp_path / "input.mp4"
    make_clip(clip, seconds=2)
    api.files["file"] = clip.read_bytes()
    try:
        run(bot, text=None, video={"file_id": "file", "file_unique_id": "original", "file_size": clip.stat().st_size})
        result = last_result(bot)
        assert not {"_download_video", "api_key"}.intersection(result.config)
        restyle(bot, result, "Research")
        assert last_result(bot).prompt_type == "Research"
        assert len(api.sent("download")) == 1 and send.call_count == 2
        assert list((tmp_path / "work").iterdir()) == []
    finally:
        reuse.clear_cache(f"telegram:{OWNER}", {"output_dir": str(tmp_path)})


def test_jobs_are_scoped_by_chat_with_a_stable_source_identity(tmp_path, config_path):
    core = FakeCore()
    bot, api = make_bot(tmp_path, config_path, core=core)
    voice = {"file_id": "v1", "file_unique_id": "UNIQ", "file_size": 7}
    for user in (OWNER, FRIEND):
        bot.handle_update({"update_id": 1, "message": message(voice=voice, user=user)})
    bot.queue.run_pending()
    run(bot)
    a, b, link = core.configs
    assert [c["cache_scope"] for c in core.configs] == ["telegram:111", "telegram:222", "telegram:111"]
    assert a["cache_source_id"] == b["cache_source_id"] == "tg_UNIQ.ogg"
    assert a["source_url_or_path"] != b["source_url_or_path"]
    assert not link.get("cache_source_id")
    assert list((tmp_path / "work").iterdir()) == []


def test_visual_mode_is_off_for_direct_audio_links():
    assert not url_source("https://example.com/ep/1.MP3?token=x").has_video
    assert url_source("https://example.com/clip.mp4").has_video and url_source(VIDEO).has_video


# ── commands ─────────────────────────────────────────────────────────────────


def queued(bot):
    return [(j.source.url or j.source.file_unique_id or j.source.text, j.reply_to) for j in bot.queue.snapshot()[1]]


def test_summarize_command_prefers_links_media_and_replies_over_words(tmp_path, config_path):
    bot, api = make_bot(tmp_path, config_path)
    video = {"file_id": "f", "file_unique_id": "VID", "file_size": 10}
    target = message(user=FRIEND, message_id=30, video=video, **GROUP)
    topic = message(user=FRIEND, message_id=5, forum_topic_created={"name": "t"}, **GROUP)
    cases = [
        (dict(text="/s look youtu.be/abc", entities=[{"type": "url", "offset": 8, "length": 12}]), "https://youtu.be/abc"),
        (dict(text="/s youtu.be/abc"), "https://youtu.be/abc"),
        (dict(text="/s this", entities=[{"type": "text_link", "offset": 3, "length": 4, "url": VIDEO}]), VIDEO),
        (dict(text="/s please", reply_to_message=target), "VID"),
        (dict(text=f"/s {VIDEO}", reply_to_message=target), VIDEO),
        (dict(caption="/s please", video={**video, "file_unique_id": "OWN"}, reply_to_message=target), "OWN"),
        (dict(text="/s some text to summarize", reply_to_message=topic), "some text to summarize"),
    ]
    for fields, expected in cases:
        bot.handle_update({"update_id": 1, "message": message(message_id=1, **fields, **GROUP)})
        assert queued(bot) == [(expected, 30 if expected == "VID" else 1)]
        bot.queue.cancel(GROUP["chat"], OWNER)


# ── history ──────────────────────────────────────────────────────────────────


def test_history_files_never_collide_and_keep_the_full_metadata(tmp_path, config_path, monkeypatch):
    out = keep_history(config_path, tmp_path)
    bot, api = make_bot(tmp_path, config_path)
    monkeypatch.setattr("summarizer.telegram_bot.jobs.time.time", lambda: 1_700_000_000.0)
    links = [f"https://www.youtube.com/watch?v=dQw4w9WgXc{i}&x={'y' * 80}--z" for i in range(2)]
    for link in links:
        run(bot, link)
        last_result(bot).created = 1_700_000_000.0
    files = sorted(out.glob("*.md"))
    assert len(files) == 2
    seen = set()
    for path in files:
        body, source, when = parse_saved_summary(path.read_text(encoding="utf-8"))
        text, _, comment = body.rstrip().rpartition("\n\n<!-- summarize: ")
        meta = json.loads(comment.removesuffix(" -->"))
        assert text == FakeCore().summary and "--" not in comment.removesuffix(" -->")
        assert source in links and when.timestamp() == 1_700_000_000.0
        assert (meta["mode"], meta["style"], meta["model"]) == (
            "transcript", "Questions and answers", "openai/gpt-oss-120b",
        )
        seen.add(source)
    assert seen == set(links)


# ── interruptions ────────────────────────────────────────────────────────────


def stop_polling_after(api, updates, before_stop=lambda: None):
    """Deliver ``updates`` once, then behave like Ctrl+C or SIGTERM."""
    call, batches = api.call, [updates]

    def poll(name, params=None, **kwargs):
        if name == "getUpdates" and not (params or {}).get("limit"):
            if batches:
                return batches.pop()
            before_stop()
            raise KeyboardInterrupt
        return call(name, params, **kwargs)

    api.call = poll


def test_shutdown_does_not_confirm_a_job_still_sending_its_initial_status(tmp_path, config_path):
    core = FakeCore()
    bot, api = make_bot(tmp_path, config_path, core=core)
    api.failures["sendMessage"] = KeyboardInterrupt()
    stop_polling_after(api, [{"update_id": 5, "message": message(VIDEO)}])
    with pytest.raises(KeyboardInterrupt):
        bot.run_forever()
    assert not api.sent("getUpdates") and not core.configs and not bot.journal.load()


@pytest.mark.parametrize("prefix", ["", "/s "])
def test_redelivery_only_dispatches_unaccepted_links(tmp_path, config_path, prefix):
    core = FakeCore()
    bot, api = make_bot(tmp_path, config_path, core=core)
    second = "https://youtu.be/second"
    update = {"update_id": 5, "message": message(f"{prefix}{VIDEO} {second}")}
    stop_polling_after(api, [{"update_id": 4, "message": message("/help")}, update])
    bot.queue.start = lambda: None
    send = bot.sender.send_plain

    def interrupt_second_status(chat_id, text, **kwargs):
        if "second" in text:
            bot.queue.run_pending()  # the first job even finished before shutdown
            raise KeyboardInterrupt
        return send(chat_id, text, **kwargs)

    bot.sender.send_plain = interrupt_second_status
    with pytest.raises(KeyboardInterrupt):
        bot.run_forever()
    assert api.sent("getUpdates") == [{"offset": 5, "limit": 1, "timeout": 0}]
    assert [c["source_url_or_path"] for c in core.configs] == [VIDEO]
    assert VIDEO not in bot.journal.path.read_text()

    restarted, api = make_bot(tmp_path, config_path, core=core)
    restarted.queue.start = lambda: None
    stop_polling_after(api, [update], restarted.queue.run_pending)
    with pytest.raises(KeyboardInterrupt):
        restarted.run_forever()
    assert [c["source_url_or_path"] for c in core.configs] == [VIDEO, second]
    assert api.sent("getUpdates") == [{"offset": 6, "limit": 1, "timeout": 0}]


def test_failed_shutdown_confirmation_keeps_receipts_after_reporting_queued_jobs(tmp_path, config_path):
    core = FakeCore()
    update = {"update_id": 5, "message": message(VIDEO)}
    bot, api = make_bot(tmp_path, config_path, core=core)
    bot.queue.start = lambda: None
    api.failures["getUpdates"] = TIMEOUT
    stop_polling_after(api, [update])
    with pytest.raises(KeyboardInterrupt):
        bot.run_forever()
    assert "Not started" in api.sent("editMessageText")[-1]["text"]

    restarted, api = make_bot(tmp_path, config_path, core=core)
    restarted.queue.start = lambda: None
    stop_polling_after(api, [update], restarted.queue.run_pending)
    with pytest.raises(KeyboardInterrupt):
        restarted.run_forever()
    assert not core.configs and not api.sent("sendMessage")
    assert json.loads(restarted.journal.path.read_text())["accepted"] == {}


def test_journal_write_failure_neither_runs_nor_confirms_job(tmp_path, config_path, monkeypatch):
    core = FakeCore()
    bot, api = make_bot(tmp_path, config_path, core=core)
    bot.queue.start = lambda: None
    stop_polling_after(api, [{"update_id": 5, "message": message(VIDEO)}], bot.queue.run_pending)

    def disk_full(*args):
        raise OSError("disk full")

    monkeypatch.setattr("summarizer.telegram_bot.store.os.replace", disk_full)
    with pytest.raises(SummarizerError):
        bot.run_forever()
    assert not api.sent("getUpdates") and not core.configs and not bot.journal.load()


@pytest.mark.parametrize("pause", ["initial_status", "download_status", "download"])
def test_interrupt_during_preparation_prevents_new_work(tmp_path, config_path, pause):
    core = FakeCore()
    bot, api = make_bot(tmp_path, config_path, core=core)
    voice = {"file_id": "file", "file_unique_id": "id", "file_size": 5}
    bot.handle_update({"update_id": 5, "message": message(voice=voice)})
    job = bot.queue.snapshot()[1][0]
    blocked, release = threading.Event(), threading.Event()
    edit, download = bot.sender.edit_plain, api.download_file

    def block_at(step):
        if step == pause:
            blocked.set()
            release.wait(5)

    def slow_edit(*args, **kwargs):
        block_at("download_status" if "Downloading" in args[2] else "initial_status")
        return edit(*args, **kwargs)

    def slow_download(*args, **kwargs):
        path = download(*args, **kwargs)
        block_at("download")
        return path

    bot.sender.edit_plain = slow_edit
    api.download_file = slow_download
    worker = threading.Thread(target=bot.queue.run_pending)
    worker.start()
    try:
        assert blocked.wait(5) and bot.runner.interrupt(job)
    finally:
        release.set()
        worker.join(5)
    assert not worker.is_alive() and job.stage == "interrupted"
    assert not core.configs and not api.sent("sendRichMessage")
    assert len(api.sent("download")) == (1 if pause == "download" else 0)
    assert not bot.runner.job_dir(job.id).exists()


def test_interrupt_during_core_acquisition_prevents_inference(tmp_path, config_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "fake-key")
    bot, api = make_bot(tmp_path, config_path, core=core.main)
    bot.handle_update({"update_id": 5, "message": message(VIDEO)})
    job = bot.queue.snapshot()[1][0]

    def acquire(config):
        assert bot.runner.interrupt(job)
        return "Fresh transcript from a request that was already running."

    monkeypatch.setattr(core, "get_transcript", acquire)
    with patch.object(aiohttp.ClientSession, "post", side_effect=AssertionError("unexpected inference")) as post:
        bot.queue.run_pending()
        assert job.stage == "interrupted" and not api.sent("sendRichMessage")
        post.assert_not_called()


def test_shutdown_interrupts_preparation_before_confirming_offset(tmp_path, config_path):
    core = FakeCore()
    bot, api = make_bot(tmp_path, config_path, core=core)
    blocked, release, finished = threading.Event(), threading.Event(), threading.Event()
    edit, call, execute = bot.sender.edit_plain, api.call, bot.queue._execute

    def slow_status(*args, **kwargs):
        if "Summarizing" in args[2]:
            blocked.set()
            release.wait(5)
        return edit(*args, **kwargs)

    def confirm(name, params=None, **kwargs):
        if name == "getUpdates":
            release.set()
            finished.wait(5)
        return call(name, params, **kwargs)

    bot.sender.edit_plain = slow_status
    api.call = confirm
    bot.queue._execute = lambda job: (execute(job), finished.set())
    stop_polling_after(api, [{"update_id": 5, "message": message(VIDEO)}], lambda: blocked.wait(5))
    with pytest.raises(KeyboardInterrupt):
        bot.run_forever()
    assert blocked.is_set() and finished.is_set()
    assert not core.configs and not api.sent("sendRichMessage")


def test_shutdown_reports_running_and_queued_jobs(tmp_path, config_path):
    started, release, finished = threading.Event(), threading.Event(), threading.Event()

    def slow(config):
        started.set()
        release.wait(5)
        return "# Late"

    bot, api = make_bot(tmp_path, config_path, core=slow)
    execute = bot.queue._execute
    bot.queue._execute = lambda job: (execute(job), finished.set())
    updates = [{"update_id": 5, "message": message(f"{VIDEO} https://youtu.be/second")}]
    stop_polling_after(api, updates, lambda: started.wait(5))
    with pytest.raises(KeyboardInterrupt):
        bot.run_forever()
    release.set()
    assert finished.wait(5)

    final = {edit["message_id"]: edit["text"] for edit in api.sent("editMessageText")}
    running, waiting = sorted(final)
    assert "Interrupted" in final[running] and "Not started" in final[waiting]
    assert not api.sent("sendRichMessage")  # it was reported as interrupted, so it stays that way
    # Confirmed with Telegram, or the same updates would run again at the next start.
    assert api.sent("getUpdates") == [{"offset": 6, "limit": 1, "timeout": 0}]
    assert json.loads(bot.journal.path.read_text())["jobs"] == {}


def test_shutdown_lets_a_summary_being_sent_finish(tmp_path, config_path):
    sending, release = threading.Event(), threading.Event()
    bot, api = make_bot(tmp_path, config_path)
    send = bot.sender.send_summary

    def slow_send(*args, **kwargs):
        sending.set()
        release.wait(5)
        send(*args, **kwargs)

    bot.sender.send_summary = slow_send
    stop_polling_after(
        api,
        [{"update_id": 5, "message": message(VIDEO)}],
        lambda: (sending.wait(5), threading.Timer(0.05, release.set).start()),
    )
    with pytest.raises(KeyboardInterrupt):
        bot.run_forever()
    assert len(api.sent("sendRichMessage")) == 1
    assert not any("nterrupted" in edit["text"] for edit in api.sent("editMessageText"))


def test_a_crash_is_reported_once_at_the_next_start(tmp_path, config_path):
    bot, _ = make_bot(tmp_path, config_path)
    bot.handle_update({"update_id": 1, "message": message("private words " * 80)})
    job = bot.queue.snapshot()[1][0]
    job.stage = "running"
    bot.journal.put(job.id, job.journal_entry())
    assert "private words" not in bot.journal.path.read_text()
    leftover = bot.runner.job_dir(job.id)
    leftover.mkdir(parents=True)

    core = FakeCore()
    bot, api = make_bot(tmp_path, config_path, core=core)  # the process died and restarted
    stop_polling_after(api, [])
    with pytest.raises(KeyboardInterrupt):
        bot.run_forever()
    edits = api.sent("editMessageText")
    assert [edit["message_id"] for edit in edits] == [job.status_message_id]
    assert "Interrupted" in edits[0]["text"] and not core.configs and not leftover.exists()
    assert bot.journal.load() == {}


def test_finished_failed_and_cancelled_jobs_leave_no_journal_entry(tmp_path, config_path):
    def broken(config):
        raise SummarizerError("no")

    for pipeline in (FakeCore(), broken):
        bot, _ = make_bot(tmp_path, config_path, core=pipeline)
        bot.handle_update({"update_id": 1, "message": message(VIDEO)})
        assert len(bot.journal.load()) == 1
        bot.queue.run_pending()
        assert bot.journal.load() == {}
    bot.handle_update({"update_id": 2, "message": message(VIDEO)})
    bot.handle_update({"update_id": 3, "message": message("/cancel")})
    assert bot.journal.load() == {}


def test_sigterm_shuts_down_like_ctrl_c(tmp_path, monkeypatch, capsys):
    import os
    import signal

    import summarizer.telegram_bot as telegram_bot

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "1:x")
    before = signal.getsignal(signal.SIGTERM)

    def run_forever(self):
        assert signal.getsignal(signal.SIGTERM) is not before
        if os.name == "nt":
            raise KeyboardInterrupt
        os.kill(os.getpid(), signal.SIGTERM)
        threading.Event().wait(5)

    monkeypatch.setattr(telegram_bot.SummarizeBot, "run_forever", run_forever)
    assert telegram_bot.run_from_args(None) == 0
    assert "stopped" in capsys.readouterr().out and signal.getsignal(signal.SIGTERM) is before


def test_oversized_rich_parts_are_halved_in_order():
    sent = []

    class API:
        def call(self, method, params=None, **kwargs):
            body = params["rich_message"]["markdown"]
            if len(body) > 6000:
                raise TelegramError("Bad Request: message is too long", 400)
            sent.append(params)
            return {"message_id": len(sent)}

    sender = MessageSender(API())
    parts = sender.split_summary("\n\n".join(f"P{i} " + "x " * 500 for i in range(20)))
    sender.send_summary(1, parts, reply_to=9, reply_markup={"k": 1})
    text = "\n\n".join(p["rich_message"]["markdown"] for p in sent)
    assert parts == [] and [w for w in text.split() if w[0] == "P"] == [f"P{i}" for i in range(20)]
    assert [bool(p["reply_parameters"]) for p in sent] == [True] + [False] * (len(sent) - 1)
    assert [p["reply_markup"] for p in sent] == [None] * (len(sent) - 1) + [{"k": 1}]
