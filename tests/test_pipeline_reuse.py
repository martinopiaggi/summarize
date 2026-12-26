"""Exercise the shared pipeline with real local media and no paid services."""

import asyncio
import os
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import AsyncMock, Mock

import pytest
from test_visual_media import make_clip, needs_ffmpeg

from summarizer import api, core, jev, openai_video, reuse, visual, visual_api
from summarizer.exceptions import (
    APIError,
    ConfigurationError,
    IncompleteSection,
    UncertainRequest,
)
from summarizer.openai_responses import _summary


@pytest.fixture
def config(tmp_path):
    cfg = {
        "cache_scope": f"test-{tmp_path.name}",
        "output_dir": str(tmp_path),
        "source_url_or_path": "https://example.test/video?signature=test",
        "type_of_source": "Video URL",
        "api_key": "fake-secret",
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-6.3-astra",
        "prompt_type": "Distill Wisdom",
        "visual": True,
    }
    yield cfg
    reuse.clear_cache(cfg["cache_scope"], cfg)


@pytest.fixture
def video(tmp_path, monkeypatch):
    clip = make_clip(tmp_path / "source.mp4", seconds=5)

    def download(config):
        return shutil.copy(clip, tmp_path / "download.mp4"), True

    downloader = Mock(side_effect=download)
    encode = Mock(wraps=visual._encode_segment)
    upload = AsyncMock(return_value="file-test")
    request = AsyncMock(return_value="summary")
    delete = AsyncMock()
    monkeypatch.setattr(visual, "resolve_video_source", downloader)
    monkeypatch.setattr(visual, "_encode_segment", encode)
    monkeypatch.setattr(openai_video, "_upload_video", upload)
    monkeypatch.setattr(openai_video, "request_summary", request)
    monkeypatch.setattr(openai_video, "_delete_video", delete)
    return downloader, encode, upload, request, delete


@needs_ffmpeg
def test_exact_run_restyle_regenerate_and_refresh(config, video):
    _, _, upload, request, _ = video
    config["visual_chunk_seconds"] = 2
    first = core.main(config)
    assert core.main(config) == first
    assert [op.call_count for op in video] == [1, 3, 3, 3, 3]
    prompts = [call.args[3][0]["content"][1]["text"] for call in request.call_args_list]
    assert all("transcript" not in prompt.lower() and "attached video" in prompt for prompt in prompts)
    assert len({id(call.args[0]) for call in request.call_args_list}) == 1
    assert request.call_args.args[0].closed
    core.main(dict(config, prompt_type="Tutorial"))
    assert [op.call_count for op in video] == [1, 3, 6, 6, 6]
    core.main(dict(config, regenerate=True))
    assert [op.call_count for op in video] == [1, 3, 9, 9, 9]
    core.main(dict(config, refresh=True))
    assert [op.call_count for op in video] == [2, 6, 12, 12, 12]
    core.main(config)
    assert request.call_count == 12
    owned = upload.call_args.args[1]
    assert owned.exists()
    reuse.clear_cache(config["cache_scope"], config)
    assert not owned.exists()


@needs_ffmpeg
def test_resuming_three_segments_only_retries_the_failed_one(config, video):
    config["visual_chunk_seconds"] = 2
    request = video[3]
    request.side_effect = ["first", "second", APIError("rejected"), "third"]
    partial = core.main(config)
    assert config["incomplete"] and "first" in partial and "second" in partial
    assert "[Incomplete: segment 3/3: rejected]" in partial
    assert [section["status"] for section in config["sections"]] == ["complete", "complete", "failed"]
    full = core.main(config)
    assert not config["incomplete"] and full.endswith("third") and full.startswith("00:00:00\n\nfirst")
    assert core.main(config) == full
    assert [section["status"] for section in config["sections"]] == ["complete"] * 3
    assert [op.call_count for op in video] == [1, 3, 4, 4, 4]


@needs_ffmpeg
def test_opt_in_retention_reuses_uploads_but_not_answers(config, video):
    config["openai_upload_ttl_seconds"] = 3600
    core.main(config)
    core.main(dict(config, prompt_type="Tutorial"))
    core.main(dict(config, regenerate=True))
    assert [op.call_count for op in video] == [1, 0, 1, 3, 0]
    core.main(dict(config, output_language="French", refresh=True))
    assert [op.call_count for op in video] == [2, 0, 2, 4, 0]


@needs_ffmpeg
def test_changed_remote_bytes_invalidate_older_styles(config, video, tmp_path):
    config["cache_media"] = False
    request = video[3]
    request.side_effect = ["old", "other style", "updated"]
    assert "old" in core.main(config)
    make_clip(tmp_path / "source.mp4", seconds=3)
    core.main(dict(config, prompt_type="Tutorial"))
    assert "updated" in core.main(config)


@needs_ffmpeg
def test_repeated_temporary_uploads_use_the_current_path(config, tmp_path, video, monkeypatch):
    monkeypatch.setattr(visual, "resolve_video_source", lambda cfg: (cfg["source_url_or_path"], False))
    config.update(type_of_source="Local File", cache_source_id="stable-upload")
    for i, style in enumerate(["Distill Wisdom", "Tutorial"]):
        path = tmp_path / f"input-{i}.mp4"
        shutil.copy(tmp_path / "source.mp4", path)
        core.main(dict(config, source_url_or_path=str(path), prompt_type=style))
        assert video[2].call_args.args[1] == path and path.is_file()
        path.unlink()


def test_url_partial_uses_explicit_completion_state(config, monkeypatch):
    config.update(
        base_url="https://example.test",
        visual_input_mode="url",
        type_of_source="YouTube Video",
        source_url_or_path="https://youtu.be/dQw4w9WgXcQ",
    )
    literal = 'The interface displays "[Incomplete: retry]".'
    send = AsyncMock(side_effect=[IncompleteSection("saved words"), literal])
    monkeypatch.setattr(visual_api, "process_video", send)
    assert core.main(config).startswith("saved words\n\n[Incomplete: video")
    assert config["incomplete"]
    assert core.main(config) == literal and not config["incomplete"]
    assert core.main(config) == literal and send.call_count == 2


def test_corrupt_response_is_a_gap_not_a_lost_job(config, monkeypatch):
    async def send(job, *args, **kwargs):
        if job["visual_segment_index"] == 2:
            return _summary({"status": "incomplete", "output": None})
        return "first"

    monkeypatch.setattr(visual_api, "process_video", send)
    segments = [{"index": i, "total": 2, "path": "v", "timestamp": str(i), "end_timestamp": str(i + 1)} for i in [1, 2]]
    sections = asyncio.run(visual_api.process_video_segments(config, segments, {}))
    assert sections[0][1] == "first" and "[Incomplete: segment 2/2" in sections[1][1]
    assert config["incomplete"]


def test_jev_score_reuse_is_independent_of_style_and_never_caches_fallbacks(config, monkeypatch):
    config.update(
        visual=False,
        use_jev_prefiltering=True,
        jev_provider_config={
            "model": "jev-latest",
            "api_key": "fake-scorer-key",
            "base_url": "https://openrouter.ai/api/v1",
        },
    )
    monkeypatch.setattr(core, "get_transcript", lambda job: "Hello world.")
    score = AsyncMock(side_effect=[APIError("failed"), {"keep_0": 0.9}, {"keep_0": 0.8}])
    send = AsyncMock(return_value="summary")
    monkeypatch.setattr(jev, "score_units", score)
    monkeypatch.setattr(api, "process_chunk", send)
    core.main(config)
    core.main(dict(config, prompt_type="Tutorial"))
    core.main(config)
    assert score.call_count == 2 and send.call_count == 2
    core.main(dict(config, jev_include="world"))
    assert score.call_count == 3


def test_persisted_jev_uncertainty_protects_cold_jobs_but_never_saves_scores(config, tmp_path, monkeypatch):
    config.update(cache_results_persist=True)
    provider = {"base_url": "https://example.test/", "api_key": "fake-scoring-key"}
    score = AsyncMock(side_effect=[UncertainRequest("lost"), {"keep_0": 0.8}])

    def run(**options):
        settings = dict(config, **options)
        with reuse.job(settings):
            return asyncio.run(reuse.scoring(settings, provider, {"input": "private"}, score))

    with pytest.raises(UncertainRequest, match="refresh"):
        run()
    marker, = tmp_path.rglob("*.json")
    assert marker.read_text() == '{"state": "uncertain"}'
    assert "private" not in str(marker) and provider["api_key"] not in str(marker)
    monkeypatch.setattr(reuse, "_entries", reuse.OrderedDict())
    monkeypatch.setattr(reuse, "_used", 0)
    with pytest.raises(UncertainRequest, match="refresh"):
        run(regenerate=True)
    score.assert_awaited_once()
    assert run(refresh=True) == run() == {"keep_0": 0.8}
    assert score.await_count == 2 and not list(tmp_path.rglob("*.json"))


def test_jev_rejection_stops_the_queue_and_never_uses_unfiltered_text(config, monkeypatch):
    from summarizer.exceptions import ProviderRejected

    config.update(
        visual=False,
        use_jev_prefiltering=True,
        jev_include="topic",
        parallel_api_calls=1,
        jev_provider_config={
            "model": "jev-latest",
            "api_key": "test",
            "base_url": "https://openrouter.ai/api/v1",
        },
    )
    monkeypatch.setattr(core, "get_transcript", lambda job: "source")
    monkeypatch.setattr(core, "extract_and_clean_chunks", lambda *a: [("", s) for s in "ABC"])
    score = AsyncMock(side_effect=ProviderRejected("JEV rejected key"))
    send = AsyncMock()
    monkeypatch.setattr(jev, "score_units", score)
    monkeypatch.setattr(api, "process_chunk", send)
    with pytest.raises(APIError, match="without sending unfiltered"):
        core.main(config)
    assert score.call_count == 1 and not send.called


def test_text_sections_resume_persist_and_expire(config, tmp_path, monkeypatch):
    config.update(visual=False, cache_results_persist=True, parallel_api_calls=1)
    monkeypatch.setattr(core, "get_transcript", lambda job: "source")
    monkeypatch.setattr(core, "extract_and_clean_chunks", lambda *a: [("", s) for s in "ABC"])
    send = AsyncMock(side_effect=["good", IncompleteSection("cut"), "end", "fixed", "a", "b", "c"])
    monkeypatch.setattr(api, "process_chunk", send)
    first = core.main(config)
    assert config["incomplete"] and "cut" in first and "[Incomplete: section 2" in first
    assert core.main(config) == "good\n\nfixed\n\nend" and not config["incomplete"]
    files = list(tmp_path.rglob("*.json"))
    assert len(files) == 3 and all("fake-secret" not in str(f) + f.read_text() for f in files)
    monkeypatch.setattr(reuse, "_entries", reuse.OrderedDict())
    monkeypatch.setattr(reuse, "_used", 0)
    assert core.main(config) == "good\n\nfixed\n\nend" and send.call_count == 4
    for path in files:
        os.utime(path, (1, 1))
    reuse._entries.clear()
    assert core.main(config) == "a\n\nb\n\nc"
    reuse.clear_cache(config["cache_scope"], config)
    assert not list(tmp_path.rglob("*.json"))


@pytest.mark.parametrize("cold_start", [False, True])
def test_failed_regeneration_never_revives_the_previous_answer(config, monkeypatch, cold_start):
    config.update(visual=False, cache_results_persist=True, parallel_api_calls=1)
    monkeypatch.setattr(core, "get_transcript", lambda job: "source")
    monkeypatch.setattr(core, "extract_and_clean_chunks", lambda *a: [("", "A"), ("", "B")])
    send = AsyncMock(side_effect=["A0", "B0", "A1", IncompleteSection("cut"), "B1"])
    monkeypatch.setattr(api, "process_chunk", send)
    assert core.main(config) == "A0\n\nB0"
    retry = dict(config, regenerate=True)
    assert "cut" in core.main(retry) and retry["incomplete"]
    if cold_start:
        monkeypatch.setattr(reuse, "_entries", reuse.OrderedDict())
        monkeypatch.setattr(reuse, "_used", 0)
    assert core.main(config) == "A1\n\nB1" and not config["incomplete"]
    assert send.await_count == 5


def test_uncertain_generation_requires_explicit_replay(config, monkeypatch):
    config.update(visual=False, cache_results_persist=True)
    monkeypatch.setattr(core, "get_transcript", lambda job: "source")
    send = AsyncMock(side_effect=[UncertainRequest("timeout"), "explicitly retried"])
    monkeypatch.setattr(api, "process_chunk", send)
    for _ in range(2):
        with pytest.raises(UncertainRequest, match="regenerate"):
            core.main(config)
        assert config["sections"][0]["status"] == "uncertain"
    assert send.call_count == 1
    assert core.main(dict(config, regenerate=True)) == "explicitly retried"
    assert core.main(config) == "explicitly retried" and send.call_count == 2


def test_intentional_empty_sections_are_finished_work(config, monkeypatch):
    config.update(visual=False, prompt_type="Concise Tweets")
    monkeypatch.setattr(core, "get_transcript", lambda job: "source")
    send = AsyncMock(return_value="")
    monkeypatch.setattr(api, "process_chunk", send)
    assert core.main(config) == core.main(config) == "No content matched the requested style."
    assert send.call_count == 1 and not config["incomplete"]


@pytest.mark.parametrize("refresh", [False, True])
def test_coalescing_across_job_threads_and_event_loops(config, refresh):
    barrier = threading.Barrier(2)
    produce = AsyncMock(return_value="one call")

    def run():
        settings = dict(config, refresh=refresh)
        with reuse.job(settings):
            barrier.wait(timeout=5)
            result = asyncio.run(reuse.analysis(settings, "same", produce))
            barrier.wait(timeout=5)
            return result

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(lambda _: run(), range(2))) == ["one call", "one call"]
    assert produce.call_count == 1


@pytest.mark.parametrize("disk_hit", [False, True])
def test_regenerate_supersedes_a_slow_disk_read_without_duplicating_work(config, monkeypatch, disk_hit):
    config.update(cache_results_persist=True)
    started, release = threading.Event(), threading.Event()
    model = AsyncMock(return_value="fresh")

    def slow_read(*args):
        started.set()
        assert release.wait(5)
        return ("old", 60) if disk_hit else (None, 0)

    async def run(**options):
        settings = dict(config, **options)
        with reuse.job(settings):
            return await reuse.analysis(settings, "part", model)

    async def overlap():
        ordinary = asyncio.create_task(run())
        assert await asyncio.to_thread(started.wait, 5)
        try:
            assert await asyncio.wait_for(run(regenerate=True), 2) == "fresh"
        finally:
            release.set()
        assert await ordinary == "fresh"
        assert await run() == "fresh"

    monkeypatch.setattr(reuse, "_load", slow_read)
    asyncio.run(overlap())
    model.assert_awaited_once()


def test_regeneration_shares_an_already_running_provider_request(config):
    config.update(cache_results_persist=True)

    async def overlap():
        started, release = asyncio.Event(), asyncio.Event()

        async def generate():
            started.set()
            await release.wait()
            return "generated"

        model = AsyncMock(side_effect=generate)
        with reuse.job(config):
            normal = asyncio.create_task(reuse.analysis(config, "part", model))
            await asyncio.wait_for(started.wait(), 2)
            regen = asyncio.create_task(reuse.analysis(dict(config, regenerate=True), "part", model))
            await asyncio.sleep(0)
            release.set()
            assert await asyncio.gather(normal, regen) == ["generated", "generated"]
        model.assert_awaited_once()

    asyncio.run(overlap())


def test_clear_during_production_never_republishes_late_work(config, tmp_path):
    config.update(cache_results_persist=True)

    async def interrupted():
        reuse.clear_cache(config["cache_scope"], config)
        return "late"

    with reuse.job(config):
        assert asyncio.run(reuse.analysis(config, "part", interrupted)) == "late"
    assert not list(tmp_path.rglob("*.json"))
    with reuse.job(config):
        assert asyncio.run(reuse.analysis(config, "part", AsyncMock(return_value="new"))) == "new"


def test_clear_reports_an_inaccessible_checkpoint_directory(config, monkeypatch):
    root = reuse._root(config)
    root.mkdir(parents=True)
    entries = type(root).iterdir

    def list_directory(path):
        if path == root:
            raise PermissionError("unreadable checkpoints")
        return entries(path)

    monkeypatch.setattr(type(root), "iterdir", list_directory)
    with pytest.raises(PermissionError, match="unreadable checkpoints"):
        reuse.clear_cache(config["cache_scope"], config)


def test_provider_account_and_source_scope_isolate_answers(config, monkeypatch):
    config.update(visual=False)
    monkeypatch.setattr(core, "get_transcript", lambda job: "shared")
    send = AsyncMock(side_effect=["first", "other key", "other scope", "other source"])
    monkeypatch.setattr(api, "process_chunk", send)
    assert core.main(config) == "first"
    assert core.main(dict(config, api_key="different")) == "other key"
    assert core.main(dict(config, cache_scope="separate")) == "other scope"
    assert (
        core.main(dict(config, source_url_or_path="https://example.test/video?signature=b")) == "other source"
    )
    assert core.main(config) == "first"
    reuse.clear_cache("separate", config)


def test_invalid_style_is_rejected_before_fetching(config, monkeypatch):
    fetch = Mock()
    monkeypatch.setattr(core, "get_transcript", fetch)
    with pytest.raises(ConfigurationError):
        core.main(dict(config, visual=False, prompt_type="not a style"))
    fetch.assert_not_called()
