"""Transcript identity, scoping, coalescing, bounds and Whisper preflight."""

import os
import sys
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from summarizer import transcript_cache, transcription
from summarizer.exceptions import APIKeyError, TranscriptError

FETCH = "summarizer.transcription._fetch_transcript"


@pytest.fixture(autouse=True)
def reset_state(monkeypatch):
    for name in ("GROQ_API_KEY", "groq", "SUMMARIZER_CACHE_DIR", "SUMMARIZER_CACHE_PERSIST"):
        monkeypatch.delenv(name, raising=False)
    transcript_cache.clear_cache()
    transcription._unload_local_whisper()
    yield
    transcript_cache.clear_cache()
    transcription._unload_local_whisper()


def url_config(**overrides):
    return {
        "type_of_source": "Video URL",
        "source_url_or_path": "https://example.com/video",
        **overrides,
    }


def file_config(path, **overrides):
    return {"type_of_source": "TXT", "source_url_or_path": str(path), **overrides}


def lookup(config):
    return transcript_cache.get_cached_transcript(config)[0]


# Source identity


def test_replaced_local_file_is_read_again_even_with_same_size_and_mtime(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("first")
    stat = path.stat()
    assert transcription.get_transcript(file_config(path)) == "first"

    path.write_text("other")
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert transcription.get_transcript(file_config(path)) == "other"


def test_deleted_local_file_is_not_served_from_cache(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("first")
    transcription.get_transcript(file_config(path))
    path.unlink()
    with pytest.raises(TranscriptError, match="not found"):
        transcription.get_transcript(file_config(path))


def test_identical_files_share_one_transcript(tmp_path):
    for name in ("a.mp4", "b.mp4"):
        (tmp_path / name).write_bytes(b"same video")
    with patch(FETCH, return_value="text") as fetch:
        for name in ("a.mp4", "b.mp4"):
            config = file_config(tmp_path / name, type_of_source="Local File")
            assert transcription.get_transcript(config) == "text"
    fetch.assert_called_once()


def test_file_replaced_during_transcription_is_not_cached(tmp_path):
    path = tmp_path / "audio.mp3"
    path.write_bytes(b"old")
    config = file_config(path, type_of_source="Local File")

    def fetch(_config):
        path.write_bytes(b"new")
        return "text"

    with patch(FETCH, side_effect=fetch):
        transcription.get_transcript(config)
    path.write_bytes(b"old")
    assert lookup(config) is None


def test_source_id_survives_new_paths_and_deleted_files(tmp_path):
    first = file_config(tmp_path / "gone1", type_of_source="Local File", cache_source_id="tg:VID")
    second = {**first, "source_url_or_path": str(tmp_path / "gone2")}
    transcript_cache.put_cached_transcript(first, "text")
    assert lookup(second) == "text"
    assert lookup({**second, "cache_source_id": "tg:OTHER"}) is None


@pytest.mark.parametrize("change", [
    {"cache_scope": "user-2"},
    {"language": "it"},
    {"sidecar": "transcriptfetch"},
    {"type_of_source": "YouTube Video"},
])
def test_transcript_settings_and_scope_separate_entries(change):
    transcript_cache.put_cached_transcript(url_config(), "text")
    assert lookup(url_config(**change)) is None
    assert lookup(url_config(prompt_type="Tutorial", model="other")) == "text"


# Refresh and clearing


def test_refresh_fetches_again_and_replaces_memory_and_disk(tmp_path):
    config = url_config(cache_transcript_dir=str(tmp_path))
    with patch(FETCH, side_effect=["old", "new"]) as fetch:
        assert transcription.get_transcript(config) == "old"
        assert transcription.get_transcript({**config, "refresh": True}) == "new"
        assert transcription.get_transcript(config) == "new"
        transcript_cache.clear_cache()
        assert transcription.get_transcript(config) == "new"
    assert fetch.call_count == 2


def test_disabled_refresh_leaves_memory_and_disk_alone(tmp_path):
    config = url_config(cache_transcript_dir=str(tmp_path))
    transcript_cache.put_cached_transcript(config, "old")
    with patch(FETCH, return_value="uncached"):
        disabled = {**config, "cache_transcript": False, "refresh": True}
        assert transcription.get_transcript(disabled) == "uncached"
    assert lookup(config) == "old"
    transcript_cache.clear_cache()
    assert lookup(config) == "old"


def test_clear_only_affects_the_named_scope(tmp_path):
    mine = url_config(cache_scope="mine", cache_transcript_dir=str(tmp_path))
    yours = {**mine, "cache_scope": "yours"}
    unrelated = tmp_path / "notes.txt"
    unrelated.write_text("keep")
    for config in (mine, yours):
        transcript_cache.put_cached_transcript(config, "text")

    transcript_cache.clear_cache("mine")
    assert transcript_cache.get_cached_transcript(yours)[2] == "memory"
    assert transcript_cache.get_cached_transcript(mine)[2] == "disk"
    transcript_cache.clear_cache("mine")
    transcript_cache.clear_disk_cache(mine)
    assert lookup(mine) is None
    transcript_cache.clear_cache()
    assert transcript_cache.get_cached_transcript(yours)[2] == "disk"
    assert unrelated.exists()


def test_local_disk_clear_removes_files_from_before_scopes(tmp_path):
    legacy = tmp_path / f"{'a' * 64}.txt"
    legacy.write_text("old format")
    transcript_cache.clear_disk_cache(url_config(cache_scope="web", cache_transcript_dir=str(tmp_path)))
    assert legacy.exists()
    transcript_cache.clear_disk_cache(url_config(cache_transcript_dir=str(tmp_path)))
    assert not legacy.exists()


@pytest.mark.parametrize("refresh", [False, True])
def test_clear_during_production_prevents_late_storage(tmp_path, refresh):
    config = url_config(cache_transcript_dir=str(tmp_path), refresh=refresh)

    def fetch(_config):
        transcript_cache.clear_cache("local")
        return "text"

    with patch(FETCH, side_effect=fetch):
        assert transcription.get_transcript(config) == "text"
    assert lookup(config) is None


# Concurrency


def run_together(config, fetch, callers=4):
    """Start callers while the first fetch is blocked; return (results, fetch mock)."""
    started, release = threading.Event(), threading.Event()
    waiting = threading.Semaphore(0)

    class WatchedFuture(transcript_cache.Future):
        def result(self, timeout=None):
            waiting.release()
            return super().result(timeout)

    def blocked(cfg):
        started.set()
        assert release.wait(5)
        return fetch(cfg)

    def call():
        try:
            return transcription.get_transcript(dict(config))
        except Exception as exc:
            return exc

    with patch(FETCH, side_effect=blocked) as mock, \
         patch.object(transcript_cache, "Future", WatchedFuture), \
         ThreadPoolExecutor(callers) as pool:
        try:
            jobs = [pool.submit(call)]
            assert started.wait(5)
            jobs += [pool.submit(call) for _ in range(callers - 1)]
            for _ in range(callers - 1):
                assert waiting.acquire(timeout=5)
        finally:
            release.set()
        return [job.result(5) for job in jobs], mock


@pytest.mark.parametrize("extra", [{}, {"refresh": True}, {"cache_ttl_seconds": 0}])
def test_simultaneous_misses_use_one_producer(extra):
    results, fetch = run_together(url_config(**extra), lambda _: "text")
    assert results == ["text"] * 4
    fetch.assert_called_once()


def assert_refreshed_in_memory_and_on_disk(config):
    value, key, source = transcript_cache.get_cached_transcript(config)
    assert (value, source) == ("new", "memory")
    transcript_cache.clear_cache()
    assert transcript_cache.get_cached_transcript(config) == ("new", key, "disk")


@pytest.mark.parametrize("read", [transcription.get_transcript, lookup])
def test_refresh_supersedes_a_pending_disk_read(tmp_path, read):
    config = url_config(cache_transcript_dir=str(tmp_path))
    transcript_cache.put_cached_transcript(config, "old")
    transcript_cache.clear_cache()
    reading, release = threading.Event(), threading.Event()
    disk_get = transcript_cache._disk_get

    def paused_read(config, key):
        entry = disk_get(config, key)
        reading.set()
        assert release.wait(5)
        return entry

    with patch.object(transcript_cache, "_disk_get", paused_read), \
         patch(FETCH, return_value="new") as fetch, ThreadPoolExecutor(2) as pool:
        ordinary = pool.submit(read, config)
        try:
            assert reading.wait(5)
            refresh = pool.submit(transcription.get_transcript, {**config, "refresh": True})
            assert refresh.result(5) == "new"
        finally:
            release.set()
        assert ordinary.result(5) == "old"
    fetch.assert_called_once()
    assert_refreshed_in_memory_and_on_disk(config)


@pytest.mark.parametrize("direct", [False, True])
def test_refresh_supersedes_a_pending_disk_write(tmp_path, direct):
    config = url_config(cache_transcript_dir=str(tmp_path))
    writing, release = threading.Event(), threading.Event()
    disk_put = transcript_cache._disk_put

    def paused_write(config, key, transcript, *args):
        if transcript == "old":
            writing.set()
            assert release.wait(5)
        return disk_put(config, key, transcript, *args)

    def fetch(config):
        return "new" if config.get("refresh") else "old"

    with patch.object(transcript_cache, "_disk_put", paused_write), \
         patch(FETCH, fetch), ThreadPoolExecutor(2) as pool:
        if direct:
            ordinary = pool.submit(transcript_cache.put_cached_transcript, config, "old")
        else:
            ordinary = pool.submit(transcription.get_transcript, config)
        try:
            assert writing.wait(5)
            refresh = pool.submit(transcription.get_transcript, {**config, "refresh": True})
            assert refresh.result(5) == "new"
        finally:
            release.set()
        ordinary.result(5)
    assert_refreshed_in_memory_and_on_disk(config)


def test_direct_cache_access_does_not_displace_an_active_refresh(tmp_path):
    config = url_config(cache_transcript_dir=str(tmp_path))
    key, _ = transcript_cache.put_cached_transcript(config, "old")
    transcript_cache.clear_cache()

    def fetch(_config):
        assert lookup(config) == "old"
        assert transcript_cache.put_cached_transcript(config, "late") == (key, False)
        assert lookup(config) == "old"
        return "new"

    with patch(FETCH, fetch):
        assert transcription.get_transcript({**config, "refresh": True}) == "new"
    assert_refreshed_in_memory_and_on_disk(config)


def test_failure_releases_waiters_and_is_not_cached():
    def fail(_config):
        raise TranscriptError("blocked")

    results, fetch = run_together(url_config(), fail)
    assert [str(result) for result in results] == ["blocked"] * 4
    fetch.assert_called_once()
    with patch(FETCH, return_value="text"):
        assert transcription.get_transcript(url_config()) == "text"


def test_different_sources_and_scopes_do_not_wait_for_each_other():
    barrier = threading.Barrier(3, timeout=5)

    def fetch(config):
        barrier.wait()  # Passes only if all three producers run at once.
        return config["source_url_or_path"]

    configs = [
        url_config(), url_config(cache_scope="other"),
        url_config(source_url_or_path="https://example.com/2"),
    ]
    with patch(FETCH, side_effect=fetch), ThreadPoolExecutor(3) as pool:
        results = list(pool.map(transcription.get_transcript, configs))
    assert results == [config["source_url_or_path"] for config in configs]


# Bounds and persistence


def test_memory_entries_expire(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(transcript_cache, "time", SimpleNamespace(monotonic=lambda: now[0]))
    config = url_config(cache_ttl_seconds=10)
    transcript_cache.put_cached_transcript(config, "text")
    now[0] += 9
    assert lookup(config) == "text"
    now[0] += 1
    assert lookup(config) is None
    assert transcript_cache.cache_info()["entries"] == 0


def test_memory_evicts_least_recently_used_beyond_the_size_limit():
    configs = [url_config(cache_source_id=str(i), cache_max_mb=0.0025) for i in range(3)]
    transcript_cache.put_cached_transcript(configs[0], "a" * 1000)
    transcript_cache.put_cached_transcript(configs[1], "b" * 1000)
    lookup(configs[0])
    transcript_cache.put_cached_transcript(configs[2], "c" * 1000)
    assert [lookup(config) is not None for config in configs] == [True, False, True]


def test_disk_evicts_oldest_transcripts_but_not_other_files(tmp_path):
    unrelated = tmp_path / "notes.txt"
    unrelated.write_text("x" * 5000)
    os.utime(unrelated, (1, 1))
    for index in range(3):
        config = url_config(
            cache_source_id=str(index), cache_transcript_dir=str(tmp_path), cache_max_mb=0.0025
        )
        key, wrote = transcript_cache.put_cached_transcript(config, "a" * 1000)
        assert wrote
        modified = time.time() - 10 + index
        os.utime(tmp_path / f"{key}.txt", (modified, modified))
    names = {path.name for path in tmp_path.iterdir()}
    assert len(names) == 3 and unrelated.name in names and f"{key}.txt" in names


def test_expired_disk_transcript_is_not_promoted_back_to_memory(tmp_path):
    config = url_config(cache_transcript_dir=str(tmp_path), cache_ttl_seconds=60)
    key, _ = transcript_cache.put_cached_transcript(config, "old")
    os.utime(tmp_path / f"{key}.txt", (1, 1))
    transcript_cache.clear_cache()
    assert lookup(config) is None


def test_failed_disk_write_keeps_previous_file_and_the_result(tmp_path):
    config = url_config(cache_transcript_dir=str(tmp_path))
    key, _ = transcript_cache.put_cached_transcript(config, "old")
    with patch(FETCH, return_value="new"), \
         patch("summarizer.transcript_cache.os.replace", side_effect=OSError("disk full")):
        assert transcription.get_transcript({**config, "refresh": True}) == "new"
    assert [path.name for path in tmp_path.iterdir()] == [f"{key}.txt"]
    assert (tmp_path / f"{key}.txt").read_text() == "old"


# Captions and Whisper


@pytest.mark.parametrize("url", [
    "https://www.youtube.com/watch?app=desktop&v=dQw4w9WgXcQ&t=3",
    "https://www.youtube.com/embed/dQw4w9WgXcQ",
    "https://www.youtube.com/shorts/dQw4w9WgXcQ?feature=share",
    "https://m.youtube.com/shorts/dQw4w9WgXcQ/",
    "https://www.youtube.com/live/dQw4w9WgXcQ?si=abc",
    "youtu.be/dQw4w9WgXcQ?si=abc",
])
def test_youtube_id_formats(url):
    assert transcription.extract_youtube_id(url) == "dQw4w9WgXcQ"


@pytest.mark.parametrize("name", ["GROQ_API_KEY", "groq"])
def test_cloud_whisper_accepts_both_groq_names(name, monkeypatch, tmp_path):
    monkeypatch.setenv(name, "secret")
    audio = tmp_path / "audio.mp3"
    audio.write_bytes(b"mp3")
    groq = MagicMock()
    groq.Groq.return_value.audio.transcriptions.create.return_value = " hello "
    monkeypatch.setitem(sys.modules, "groq", groq)
    transcription.check_whisper_prerequisites("Cloud Whisper")
    assert transcription.transcribe_audio(str(audio)) == "00:00:00 hello\n"
    groq.Groq.assert_called_once_with(api_key="secret")


def test_missing_whisper_prerequisites_stop_before_download(monkeypatch):
    monkeypatch.setitem(sys.modules, "whisper", None)
    with patch("summarizer.transcription.DownloadManager") as manager:
        with pytest.raises(APIKeyError, match="GROQ_API_KEY"):
            transcription.get_transcript(url_config())
        with pytest.raises(TranscriptError, match="openai-whisper"):
            transcription.get_transcript(url_config(transcription_method="Local Whisper"))
    manager.assert_not_called()


def test_captions_do_not_need_a_whisper_key():
    config = url_config(
        type_of_source="YouTube Video", source_url_or_path="https://youtube.com/shorts/dQw4w9WgXcQ"
    )
    with patch("summarizer.transcription.get_youtube_transcript", return_value="caption") as captions:
        assert transcription.get_transcript(config) == "caption"
    assert captions.call_args.args[0] == "dQw4w9WgXcQ"


def test_missing_key_still_reaches_the_fallback_sidecar():
    module = SimpleNamespace(LABEL="Fake", fetch=lambda url, config: [(0, "from sidecar")])
    with patch.dict(transcription.SIDECARS, {"transcriptfetch": module}):
        config = url_config(sidecar="transcriptfetch")
        assert transcription.get_transcript(config) == "00:00:00 from sidecar"


def test_local_whisper_releases_previous_model_while_formatting(monkeypatch):
    formatting, release = threading.Event(), threading.Event()
    previous = None

    class Model:
        def transcribe(self, audio_path):
            return {"segments": [{"start": 0, "text": audio_path}]}

    def load_model(size, device):
        nonlocal previous
        if size == "tiny":
            model = Model()
            previous = weakref.ref(model)
            return model
        assert previous() is None
        return Model()

    def format_timestamp(seconds):
        if not formatting.is_set():
            formatting.set()
            assert release.wait(5)
        return "00:00:00"

    def run(size):
        return transcription.transcribe_audio(f"{size}.mp3", "Local Whisper", whisper_model=size)

    torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "whisper", SimpleNamespace(load_model=load_model))
    monkeypatch.setattr(transcription, "format_timestamp", format_timestamp)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(run, "tiny")
        try:
            assert formatting.wait(5)
            assert pool.submit(run, "base").result(5) == "00:00:00 base.mp3\n"
        finally:
            release.set()
        assert first.result(5) == "00:00:00 tiny.mp3\n"


def test_local_whisper_keeps_one_model_and_reloads_after_failure(monkeypatch):
    models = []

    def load_model(size, device):
        model = MagicMock()
        model.transcribe.return_value = {"segments": [{"start": 0, "text": f" {size}"}]}
        models.append((size, device, model))
        return model

    torch = MagicMock()
    torch.cuda.is_available.return_value = False
    monkeypatch.setitem(sys.modules, "whisper", SimpleNamespace(load_model=load_model))
    monkeypatch.setitem(sys.modules, "torch", torch)

    def run(size):
        return transcription.transcribe_audio("a.mp3", "Local Whisper", whisper_model=size)

    assert [run("tiny"), run("tiny"), run("base")] == [
        "00:00:00 tiny\n", "00:00:00 tiny\n", "00:00:00 base\n",
    ]
    assert [model[:2] for model in models] == [("tiny", "cpu"), ("base", "cpu")]

    models[-1][2].transcribe.side_effect = RuntimeError("out of memory")
    with pytest.raises(TranscriptError, match="out of memory"):
        run("base")
    assert run("base") == "00:00:00 base\n"
    assert len(models) == 3

    torch.cuda.is_available.return_value = True
    run("base")
    assert models[-1][:2] == ("base", "cuda")
