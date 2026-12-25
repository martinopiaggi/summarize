import asyncio
from pathlib import Path
from unittest.mock import patch

import aiohttp
import pytest
import yaml
from aiohttp import web
from aiohttp.test_utils import TestServer

from summarizer import config_file, openai_video
from summarizer.config_file import merge_configs
from summarizer.exceptions import APIError, ConfigurationError
from summarizer.visual import build_visual_segments, get_visual_profile
from summarizer.visual_api import process_video

CONFIG = {
    "model": "gpt-6.3-astra",
    "base_url": "https://api.openai.com/v1/",
    "api_key": "test-key",
    "output_language": "Italian",
    "max_output_tokens": 800,
}


def test_openai_profile(monkeypatch):
    monkeypatch.setattr("summarizer.visual.probe_video", lambda _: {"duration": 300})
    profile = get_visual_profile(CONFIG)
    assert profile["visual_input_mode"] == "upload"
    assert profile["max_file_mb"] == 100
    segments = build_visual_segments("clip.mp4", profile, CONFIG)
    assert [s["duration"] for s in segments] == [120, 120, 60]
    chunks = build_visual_segments("clip.mp4", profile, {"visual_chunk_seconds": 100})
    assert len(chunks) == 3
    with pytest.raises(ConfigurationError, match="gpt-6.3-astra"):
        get_visual_profile(dict(CONFIG, model="gpt-5.5"))
    with pytest.raises(ConfigurationError, match="visual-input-mode: url"):
        get_visual_profile(dict(CONFIG, visual_input_mode="url"))
    other = dict(CONFIG, base_url="https://openrouter.ai/api/v1")
    assert not openai_video.uses_openai_files(other)
    assert get_visual_profile(other)["visual_input_mode"] == "base64"
    with pytest.raises(ConfigurationError, match="upload requires"):
        get_visual_profile(dict(other, visual_input_mode="upload"))


def test_openai_provider_presets(monkeypatch, tmp_path):
    root = Path(__file__).resolve().parents[1]
    example = config_file.load_config_file(root / "summarizer.example.yaml")
    docker = config_file.load_config_file(root / "summarizer.docker.yaml")
    monkeypatch.setattr(config_file, "__file__", str(tmp_path / "summarizer/config_file.py"))
    installed = yaml.safe_load(config_file.create_example_config())
    for template in (example, docker, installed):
        assert template["providers"]["openai"] == example["providers"]["openai"]
        regular = merge_configs(template, {"provider": "openai"})
        assert regular["visual"] is False
        assert regular["prompt_type"] == template["defaults"]["prompt-type"]
        vision = merge_configs(template, {"provider": "openai-vision"})
        assert vision["visual"] is True
        assert vision["prompt_type"] == "Distill Wisdom"
        assert vision["model"] == regular["model"]
        assert get_visual_profile(vision) == get_visual_profile(regular)

    config = merge_configs(example, {"provider": "openai", "visual": True})
    profile = get_visual_profile(config)
    assert profile["visual_input_mode"] == "upload"
    assert profile["max_file_mb"] == 480
    assert profile["max_duration_seconds"] == 600
    monkeypatch.setattr("summarizer.visual.probe_video", lambda _: {"duration": 159})
    assert len(build_visual_segments("clip.mp4", profile, config)) == 1


@pytest.mark.parametrize(
    "scenario", ["ok", "busy", "denied", "incomplete", "upload_failed", "delete_failed"]
)
def test_openai_video_lifecycle(tmp_path, monkeypatch, caplog, scenario):
    clip = tmp_path / "private-name.mp4"
    clip.write_bytes(b"video content")
    calls = []

    async def upload(request):
        calls.append("upload")
        assert request.headers["Authorization"] == "Bearer test-key"
        form = await request.post()
        assert form["purpose"] == "user_data"
        assert form["expires_after[anchor]"] == "created_at"
        assert form["expires_after[seconds]"] == "3600"
        assert form["file"].filename == "video.mp4"
        assert form["file"].file.read() == clip.read_bytes()
        if scenario == "upload_failed":
            return web.json_response({"error": {"code": "upload_failed"}}, status=400)
        return web.json_response({"id": "file-test"})

    async def respond(request):
        calls.append("respond")
        payload = await request.json()
        assert payload["model"] == CONFIG["model"]
        assert payload["tools"] == [{"type": "video_read", "execution": "server"}]
        assert payload["store"] is False
        assert payload["max_output_tokens"] == 800
        assert "Italian" in payload["instructions"]
        video, prompt = payload["input"][0]["content"]
        assert video == {
            "type": "input_video_reference",
            "execution": "server",
            "file_id": "file-test",
        }
        assert prompt["type"] == "input_text"
        assert "attached video" in prompt["text"]
        if scenario == "busy" and calls.count("respond") == 1:
            return web.Response(status=503)
        if scenario == "denied":
            return web.json_response({"error": {"code": "denied"}}, status=403)
        if scenario == "incomplete":
            return web.json_response(
                {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}}
            )
        return web.json_response(
            {
                "status": "completed",
                "output": [
                    {"type": "video_read_call"},
                    {"type": "message", "content": [{"type": "output_text", "text": "Riassunto"}]},
                ],
            }
        )

    async def delete(request):
        calls.append("delete")
        if scenario == "delete_failed":
            return web.Response(status=500)
        return web.json_response({"deleted": True})

    async def run():
        app = web.Application()
        app.router.add_post("/v1/files", upload)
        app.router.add_post("/v1/responses", respond)
        app.router.add_delete("/v1/files/file-test", delete)
        async with TestServer(app) as server:
            monkeypatch.setattr(openai_video, "BASE_URL", str(server.make_url("/v1")))
            config = dict(CONFIG, base_url=openai_video.BASE_URL)
            return await process_video(config, str(clip), get_visual_profile(config))

    if scenario in ("denied", "incomplete", "upload_failed"):
        with pytest.raises(APIError, match=scenario):
            asyncio.run(run())
    else:
        assert asyncio.run(run()) == "Riassunto"
    if scenario == "busy":
        assert calls == ["upload", "respond", "respond", "delete"]
    elif scenario == "upload_failed":
        assert calls == ["upload"]
    else:
        assert calls == ["upload", "respond", "delete"]
    assert ("Could not delete OpenAI file" in caplog.text) == (scenario == "delete_failed")
    assert clip.exists()


@pytest.mark.parametrize("error", [asyncio.TimeoutError(), aiohttp.ClientError("private detail")])
def test_upload_failure_is_sanitized_and_not_replayed(tmp_path, error):
    clip = tmp_path / "private-name.mp4"
    clip.write_bytes(b"video content")
    with (
        patch.object(aiohttp.ClientSession, "post", side_effect=error) as post,
        pytest.raises(APIError, match="OpenAI video upload") as caught,
    ):
        asyncio.run(process_video(CONFIG, str(clip), get_visual_profile(CONFIG)))
    assert "private detail" not in str(caught.value)
    assert post.call_count == 1
