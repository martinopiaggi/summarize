import asyncio
import threading

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from summarizer import openai_video, reuse
from summarizer.exceptions import APIError, ConfigurationError, UncertainRequest

TTL = 3600


class FakeOpenAI:
    """Files and Responses endpoints that track which uploads still exist."""

    def __init__(self):
        self.files = {}
        self.expiries = []
        self.used = []
        self.deleted = []
        self.errors = []  # (HTTP status, JSON body) returned before normal handling
        self.upload_status = 200
        self.upload_gate = None
        self.upload_started = asyncio.Event()

    async def upload(self, request):
        form = await request.post()
        self.expiries.append(form["expires_after[seconds]"])
        self.upload_started.set()
        file_id = f"file-{len(self.expiries)}"
        if self.upload_gate:
            await self.upload_gate.wait()
        if self.upload_status != 200:
            return web.json_response({"error": {"code": "rejected"}}, status=self.upload_status)
        self.files[file_id] = form["file"].file.read()
        return web.json_response({"id": file_id})

    async def respond(self, request):
        file_id = (await request.json())["input"][0]["content"][0]["file_id"]
        self.used.append(file_id)
        if self.errors:
            status, body = self.errors.pop(0)
            return web.json_response(body, status=status)
        if file_id not in self.files:
            return web.json_response({"error": {"code": "file_not_found"}}, status=404)
        content = [{"type": "output_text", "text": f"Summary of {file_id}"}]
        return web.json_response(
            {"status": "completed", "output": [{"type": "message", "content": content}]}
        )

    async def delete(self, request):
        self.deleted.append(request.match_info["file_id"])
        return web.json_response({"deleted": True})


@pytest.fixture(autouse=True)
def empty_upload_cache():
    openai_video._uploads.clear()
    openai_video._pending.clear()
    yield
    openai_video._uploads.clear()
    openai_video._pending.clear()


@pytest.fixture
def clip(tmp_path):
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"video content")
    return path


@pytest.fixture
def run(monkeypatch, clip):
    """Run scenario(fake, summarize) against a local fake server."""

    def run_scenario(scenario):
        async def main():
            fake = FakeOpenAI()
            app = web.Application()
            app.router.add_post("/v1/files", fake.upload)
            app.router.add_post("/v1/responses", fake.respond)
            app.router.add_delete("/v1/files/{file_id}", fake.delete)
            async with TestServer(app) as server:
                base_url = str(server.make_url("/v1"))
                monkeypatch.setattr(openai_video, "BASE_URL", base_url)

                async def summarize(path=clip, prompt="Summarize", **overrides):
                    config = {
                        "model": "gpt-6.3-astra",
                        "base_url": base_url,
                        "api_key": "test-key",
                        "openai_upload_ttl_seconds": TTL,
                        **overrides,
                    }
                    return await openai_video.summarize_openai_video(
                        config, str(path), "Instructions", prompt
                    )

                await asyncio.wait_for(scenario(fake, summarize), 10)

        asyncio.run(main())

    return run_scenario


@pytest.mark.parametrize("ttl", [None, 0])
def test_default_deletes_and_never_reuses(run, ttl):
    async def scenario(fake, summarize):
        await summarize()  # An opted-in upload must not be used or deleted by default runs.
        for _ in range(2):
            await summarize(openai_upload_ttl_seconds=ttl)
        assert fake.used == ["file-1", "file-2", "file-3"]
        assert fake.deleted == ["file-2", "file-3"]
        assert fake.expiries == ["3600"] * 3

    run(scenario)


def test_reuse_by_content_for_another_prompt(run, clip, tmp_path):
    copy = tmp_path / "copy.mp4"
    copy.write_bytes(clip.read_bytes())

    async def scenario(fake, summarize):
        await summarize(openai_upload_ttl_seconds=7200)
        await summarize(copy, prompt="Another style")
        assert fake.used == ["file-1", "file-1"]
        clip.write_bytes(b"replaced content")
        await summarize()
        assert fake.used[-1] == "file-2"
        assert fake.expiries == ["7200", "3600"]
        assert fake.deleted == []

    run(scenario)


def test_scope_and_api_key_are_isolated_without_storing_the_key(run):
    async def scenario(fake, summarize):
        await summarize(cache_scope="a")
        await summarize(cache_scope="b")
        await summarize(cache_scope="a", api_key="other-key")
        assert fake.used == ["file-1", "file-2", "file-3"]
        assert "test-key" not in repr(openai_video._uploads)

    run(scenario)


def test_expiry_refresh_and_clear(run, monkeypatch):
    async def scenario(fake, summarize):
        now = [1000.0]
        monkeypatch.setattr(openai_video.time, "time", lambda: now[0])
        await summarize()
        now[0] += TTL - openai_video.EXPIRY_MARGIN - 1
        await summarize()
        assert fake.used[-1] == "file-1"
        now[0] += 1
        await summarize()
        assert fake.used[-1] == "file-2"

        await summarize(refresh=True)
        await summarize()
        assert fake.used[-2:] == ["file-3", "file-3"]

        await summarize(cache_scope="other")
        openai_video.clear_upload_cache("local")
        await summarize(cache_scope="other")
        assert fake.used[-1] == "file-4"
        await summarize()
        assert fake.used[-1] == "file-5"
        assert fake.deleted == []

    run(scenario)


def test_cache_is_bounded(run, monkeypatch):
    monkeypatch.setattr(openai_video, "MAX_CACHED_UPLOADS", 2)

    async def scenario(fake, summarize):
        for scope in ("a", "b", "a", "c", "a", "b"):
            await summarize(cache_scope=scope)
        assert fake.used == ["file-1", "file-2", "file-1", "file-3", "file-1", "file-4"]
        assert len(openai_video._uploads) == 2

    run(scenario)


def test_stale_file_is_uploaded_once_for_concurrent_jobs(run):
    async def scenario(fake, summarize):
        await summarize()
        fake.files.clear()
        results = await asyncio.gather(summarize(), summarize())
        assert results == ["Summary of file-2"] * 2
        assert len(fake.expiries) == 2
        assert await summarize() == "Summary of file-2"

    run(scenario)


def test_missing_file_is_reuploaded_only_once(run):
    async def scenario(fake, summarize):
        await summarize()
        fake.errors = [(404, {"error": {"code": "file_not_found"}})] * 2
        with pytest.raises(APIError, match="file_not_found"):
            await summarize()
        assert fake.used == ["file-1", "file-1", "file-2"]
        assert not openai_video._uploads

    run(scenario)


@pytest.mark.parametrize(
    "status, body, message",
    [
        (404, {"error": {"code": "model_not_found"}}, "model_not_found"),
        (400, {"error": {"type": "invalid_request_error"}}, "invalid_request_error"),
        (200, {"status": "failed", "error": {"code": "file_not_found"}}, "failed"),
        (200, {"status": "incomplete"}, "incomplete"),
    ],
)
def test_other_failures_are_not_replayed(run, status, body, message):
    async def scenario(fake, summarize):
        await summarize()
        fake.errors = [(status, body)]
        with pytest.raises(APIError, match=message):
            await summarize()
        assert fake.used == ["file-1", "file-1"]
        await summarize()
        assert len(fake.expiries) == 1

    run(scenario)


@pytest.mark.parametrize("status", [408, 504])
@pytest.mark.parametrize("ttl", [0, TTL])
def test_only_generation_timeouts_block_ordinary_resume(run, clip, tmp_path, status, ttl):
    config = {
        "cache_scope": str(tmp_path),
        "source_url_or_path": str(clip),
        "output_dir": str(tmp_path),
        "cache_results_persist": True,
    }

    async def scenario(fake, summarize):
        async def submit():
            return await summarize(cache_scope=config["cache_scope"], openai_upload_ttl_seconds=ttl)

        async def job():
            with reuse.job(config):
                return await reuse.analysis(config, "segment", submit)

        fake.upload_status = status
        with pytest.raises(APIError, match=f"/files HTTP {status}"):
            await job()
        assert len(fake.expiries) == 1 and not fake.used

        fake.upload_status = 200
        fake.errors = [(status, {})]
        for _ in range(2):
            with pytest.raises(UncertainRequest, match="may have been billed"):
                await job()
            assert len(fake.expiries) == 2 and fake.used == ["file-2"]
        assert fake.deleted == ([] if ttl else ["file-2"])

        config["regenerate"] = True
        expected_file = "file-2" if ttl else "file-3"
        assert await job() == f"Summary of {expected_file}"
        assert fake.used == ["file-2", expected_file]

    try:
        run(scenario)
    finally:
        reuse.clear_cache(config["cache_scope"], config)


def test_unknown_response_outcome_is_not_replayed(run, monkeypatch):
    async def scenario(fake, summarize):
        await summarize()
        post = aiohttp.ClientSession.post
        requested = []

        def disconnect(self, url, **kwargs):
            requested.append(url.rsplit("/", 1)[-1])
            raise aiohttp.ServerDisconnectedError

        monkeypatch.setattr(aiohttp.ClientSession, "post", disconnect)
        with pytest.raises(APIError, match="ServerDisconnectedError"):
            await summarize()
        assert requested == ["responses"]
        monkeypatch.setattr(aiohttp.ClientSession, "post", post)

    run(scenario)


def test_concurrent_upload_failure_is_shared_and_not_cached(run):
    async def scenario(fake, summarize):
        fake.upload_gate = asyncio.Event()
        fake.upload_status = 400
        jobs = [asyncio.create_task(summarize()) for _ in range(3)]
        await fake.upload_started.wait()
        await asyncio.sleep(0.1)
        fake.upload_gate.set()
        results = await asyncio.gather(*jobs, return_exceptions=True)
        assert all(isinstance(result, APIError) for result in results)
        assert len(fake.expiries) == 1
        fake.upload_status = 200
        assert await summarize() == "Summary of file-2"

    run(scenario)


@pytest.mark.parametrize("cancelled", ["uploader", "waiter"])
def test_cancelled_job_does_not_break_the_others(run, cancelled):
    async def scenario(fake, summarize):
        fake.upload_gate = asyncio.Event()
        uploader = asyncio.create_task(summarize())
        await fake.upload_started.wait()
        waiters = [asyncio.create_task(summarize()) for _ in range(2)]
        await asyncio.sleep(0.1)
        victim = uploader if cancelled == "uploader" else waiters[0]
        victim.cancel()
        with pytest.raises(asyncio.CancelledError):
            await victim
        fake.upload_gate.set()
        others = [job for job in (uploader, *waiters) if job is not victim]
        results = await asyncio.gather(*others)
        assert len(set(results)) == 1
        assert len(fake.expiries) == (2 if cancelled == "uploader" else 1)
        assert not openai_video._pending

    run(scenario)


def test_clear_during_upload_does_not_repopulate(run):
    async def scenario(fake, summarize):
        fake.upload_gate = asyncio.Event()
        job = asyncio.create_task(summarize())
        await fake.upload_started.wait()
        openai_video.clear_upload_cache("local")
        fake.upload_gate.set()
        assert await job == "Summary of file-1"
        assert not openai_video._uploads
        assert await summarize() == "Summary of file-2"

    run(scenario)


def test_uploads_are_shared_between_event_loops():
    key = ("local", "fingerprint", "digest")
    started, release = threading.Event(), threading.Event()
    uploads, results = [], []

    async def upload():
        uploads.append(1)
        started.set()
        await asyncio.to_thread(release.wait, 5)
        return "file-1"

    def job():
        results.append(asyncio.run(openai_video._reusable_file_id(key, TTL, False, upload)))

    threads = [threading.Thread(target=job) for _ in range(3)]
    threads[0].start()
    assert started.wait(5)
    for thread in threads[1:]:
        thread.start()
    release.set()
    for thread in threads:
        thread.join(5)
    assert len(uploads) == 1
    assert [file_id for file_id, _ in results] == ["file-1"] * 3


def test_supplied_session_is_used_and_left_open(run):
    async def scenario(fake, summarize):
        headers = {"Authorization": "Bearer test-key"}
        async with aiohttp.ClientSession(headers=headers) as session:
            await summarize(_openai_session=session)
            await summarize(_openai_session=session, openai_upload_ttl_seconds=0)
            assert not session.closed
        assert fake.used == ["file-1", "file-2"]
        assert fake.deleted == ["file-2"]

    run(scenario)


@pytest.mark.parametrize("ttl", [1, 3599, 2592001, -1, True, False, "3600", 3600.0])
def test_invalid_ttl_is_rejected_before_uploading(run, ttl):
    async def scenario(fake, summarize):
        with pytest.raises(ConfigurationError, match="openai-upload-ttl-seconds"):
            await summarize(openai_upload_ttl_seconds=ttl)
        assert fake.expiries == []

    run(scenario)
