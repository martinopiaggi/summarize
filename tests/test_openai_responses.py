import asyncio
from unittest.mock import AsyncMock, patch

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from summarizer import openai_responses
from summarizer.api import process_chunks
from summarizer.exceptions import APIError
from summarizer.prompts import load_prompt_template

CONFIG = {
    "model": "gpt-6.3-astra",
    "base_url": "https://api.openai.com/v1/",
    "api_key": "test-key",
    "max_output_tokens": 800,
    "output_language": "Italian",
    "visual": False,
    "visual_input_mode": "upload",
}
TEMPLATE = load_prompt_template("Questions and answers")


def test_responses_only_for_direct_astra():
    assert openai_responses.uses_responses(CONFIG)
    assert not openai_responses.uses_responses(dict(CONFIG, model="gpt-4o"))
    assert not openai_responses.uses_responses(
        dict(CONFIG, base_url="https://openrouter.ai/api/v1")
    )


def run_chunks(monkeypatch, handler, *texts):
    async def run():
        app = web.Application()
        app.router.add_post("/v1/responses", handler)
        async with TestServer(app) as server:
            base = str(server.make_url("/v1"))
            monkeypatch.setattr(openai_responses, "BASE_URL", base)
            config = dict(CONFIG, base_url=base + "/")
            chunks = [(f"00:00:0{i}", text) for i, text in enumerate(texts)]
            return await process_chunks(chunks, TEMPLATE, config)

    return asyncio.run(run())


def completed():
    return web.json_response(
        {
            "status": "completed",
            "output": [
                {"type": "reasoning"},
                {
                    "type": "message",
                    "content": [
                        {"type": "output_text", "text": "**Domanda?**"},
                        {"type": "output_text", "text": "Risposta"},
                    ],
                },
            ],
        }
    )


def test_transcript_uses_responses_without_video_or_files(monkeypatch):
    async def respond(request):
        assert request.headers["Authorization"] == "Bearer test-key"
        payload = await request.json()
        assert set(payload) == {"model", "store", "max_output_tokens", "instructions", "input"}
        assert payload["model"] == CONFIG["model"]
        assert payload["max_output_tokens"] == 800
        assert payload["store"] is False
        assert "Italian" in payload["instructions"]
        assert payload["input"] == TEMPLATE.format(text="Transcript")
        return completed()

    assert run_chunks(monkeypatch, respond, "Transcript") == [
        ("00:00:00", "**Domanda?**\nRisposta")
    ]


@pytest.mark.parametrize("status,code", [(401, "missing_scope"), (429, "insufficient_quota")])
def test_permanent_error_is_not_retried_or_hidden(monkeypatch, caplog, status, code):
    calls = []

    async def denied(request):
        calls.append(request.path)
        return web.json_response(
            {"error": {"code": code, "message": "sensitive error text"}}, status=status
        )

    with pytest.raises(APIError, match=f"HTTP {status}: {code}") as caught:
        run_chunks(monkeypatch, denied, "Transcript")
    assert calls == ["/v1/responses"]
    assert "sensitive error text" not in str(caught.value) + caplog.text


def test_transient_error_retries(monkeypatch):
    sleep = AsyncMock()
    monkeypatch.setattr(openai_responses.asyncio, "sleep", sleep)
    calls = []

    async def busy(request):
        calls.append(request.path)
        if len(calls) == 1:
            return web.Response(status=503)
        return completed()

    assert run_chunks(monkeypatch, busy, "Transcript") == [("00:00:00", "**Domanda?**\nRisposta")]
    assert calls == ["/v1/responses", "/v1/responses"]
    sleep.assert_any_await(1)


@pytest.mark.parametrize(
    "error,attempts",
    [
        (aiohttp.ClientConnectorError(None, OSError("unreachable")), 3),
        (aiohttp.ServerDisconnectedError(), 1),
        (asyncio.TimeoutError(), 1),
    ],
)
def test_only_retry_connections_that_never_opened(monkeypatch, error, attempts):
    monkeypatch.setattr(openai_responses.asyncio, "sleep", AsyncMock())
    with (
        patch.object(aiohttp.ClientSession, "post", side_effect=error) as post,
        pytest.raises(APIError, match="OpenAI Responses request"),
    ):
        asyncio.run(process_chunks([("", "Transcript")], TEMPLATE, CONFIG))
    assert post.call_count == attempts


def test_partial_success_preserves_good_chunks(monkeypatch):
    async def respond(request):
        if "First chunk" in (await request.json())["input"]:
            return web.json_response(
                {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}}
            )
        return completed()

    assert run_chunks(monkeypatch, respond, "First chunk", "Second chunk") == [
        (
            "00:00:00",
            "[Incomplete: section 1 of 2: OpenAI response incomplete: max_output_tokens]",
        ),
        ("00:00:01", "**Domanda?**\nRisposta")
    ]
