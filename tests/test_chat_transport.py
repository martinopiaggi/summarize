"""Chat Completions policy: retries, partial results, splitting and source links."""

import asyncio
import random
import re
import sys
import types
from unittest.mock import AsyncMock, patch

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from summarizer import chat
from summarizer.api import (
    chunk_text,
    extract_and_clean_chunks,
    format_summary_with_timestamps,
    format_youtube_timestamp,
    process_chunk,
    process_chunks,
)
from summarizer.exceptions import APIError, IncompleteSection, ProviderRejected

CONFIG = {
    "base_url": "http://127.0.0.1:1/v1",
    "model": "test-model",
    "api_key": "secret-key",
    "max_output_tokens": 100,
    "parallel_api_calls": 1,
}


def answer(content, finish_reason="stop", **extra):
    return {"choices": [{"message": {"content": content}, "finish_reason": finish_reason}], **extra}


def run_sections(replies, *texts, session=False, **overrides):
    """Summarize ``texts`` against a server; ``replies`` maps a text to its (status, body) list."""
    calls = []
    connections = set()

    async def respond(request):
        assert request.headers["Authorization"] == "Bearer secret-key"
        text = (await request.json())["messages"][1]["content"]
        calls.append(text)
        connections.add(request.transport.get_extra_info("peername"))
        script = replies[text]
        status, body = script.pop(0) if len(script) > 1 else script[0]
        return web.json_response(body, status=status)

    async def run():
        app = web.Application()
        app.router.add_post("/v1/chat/completions", respond)
        async with TestServer(app) as server:
            config = {**CONFIG, "base_url": str(server.make_url("/v1")), **overrides}
            chunks = [(f"00:00:0{index}", text) for index, text in enumerate(texts)]
            if not session:
                return await process_chunks(chunks, "{text}", config)
            async with aiohttp.ClientSession() as config["_http_session"]:
                return await process_chunks(chunks, "{text}", config)

    try:
        return asyncio.run(run()), calls, connections
    except APIError as exc:
        return exc, calls, connections


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    sleep = AsyncMock()
    monkeypatch.setattr(chat, "asyncio", types.SimpleNamespace(sleep=sleep, TimeoutError=asyncio.TimeoutError))
    return sleep


@pytest.mark.parametrize("status", [401, 402, 403, 404])
def test_provider_rejection_stops_queued_sections(status):
    body = {"error": {"code": "invalid_api_key", "message": "bad secret-key"}}
    error, calls, _ = run_sections({"A": [(status, body)]}, "A", "B", "C")
    assert isinstance(error, ProviderRejected)
    assert str(error) == f"API request failed (HTTP {status}: invalid_api_key)"
    assert calls == ["A"]


def test_rejection_after_a_success_keeps_the_success():
    replies = {"A": [(200, answer("one"))], "B": [(402, {})]}
    result, calls, _ = run_sections(replies, "A", "B", "C")
    assert calls == ["A", "B"]
    assert [text for _, text in result] == [
        "one",
        "[Incomplete: section 2 of 3: API request failed (HTTP 402)]",
        "[Incomplete: section 3 of 3: API request failed (HTTP 402)]",
    ]


@pytest.mark.parametrize(
    "status,body,error_type",
    [
        (400, {"error": {"type": "context_length_exceeded"}}, APIError),
        (403, {"error": {"code": 403, "metadata": {"flagged_input": "private"}}}, APIError),
        (429, {"error": {"code": "insufficient_quota"}}, ProviderRejected),
        (504, {}, chat.UncertainRequest),
        (200, {"error": {"code": 502, "message": "upstream"}}, APIError),
        (200, {"error": {"code": 401}}, ProviderRejected),
        (200, {"choices": []}, APIError),
        (200, [], APIError),
        (200, answer(None), APIError),
    ],
)
def test_permanent_or_processed_requests_are_sent_once(status, body, error_type):
    error, calls, _ = run_sections({"A": [(status, body)]}, "A")
    assert type(error) is error_type
    assert calls == ["A"]
    assert "private" not in str(error)


def test_transient_status_is_retried_with_backoff(no_backoff):
    result, calls, _ = run_sections({"A": [(503, {}), (429, {}), (200, answer("one"))]}, "A")
    assert result == [("00:00:00", "one")]
    assert len(calls) == 3
    assert [call.args for call in no_backoff.await_args_list] == [(1,), (2,)]


def test_transient_status_gives_up_after_three_attempts():
    error, calls, _ = run_sections({"A": [(503, {})]}, "A")
    assert str(error) == "API request failed (HTTP 503) after 3 attempts"
    assert len(calls) == 3


@pytest.mark.parametrize(
    "error,attempts",
    [
        (aiohttp.ClientConnectorError(None, OSError("unreachable")), 3),
        (aiohttp.ServerDisconnectedError(), 1),
        (asyncio.TimeoutError(), 1),
    ],
)
def test_only_connections_that_never_opened_are_retried(error, attempts):
    with (
        patch.object(aiohttp.ClientSession, "post", side_effect=error) as post,
        pytest.raises(APIError),
    ):
        asyncio.run(process_chunk("A", "{text}", CONFIG))
    assert post.call_count == attempts


def test_cancellation_is_not_an_empty_summary():
    with (
        patch.object(aiohttp.ClientSession, "post", side_effect=asyncio.CancelledError),
        pytest.raises(asyncio.CancelledError),
    ):
        asyncio.run(process_chunk("A", "{text}", CONFIG))


def test_job_session_is_pooled_and_left_open():
    replies = {text: [(200, answer(text.lower()))] for text in "ABC"}
    result, _, connections = run_sections(replies, "A", "B", "C", session=True)
    assert [text for _, text in result] == ["a", "b", "c"]
    assert len(connections) == 1


def test_failed_and_truncated_sections_are_marked_in_place():
    replies = {
        "A": [(200, answer("one"))],
        "B": [(400, {})],
        "C": [(200, answer("```mermaid\ngraph TD", "length"))],
    }
    result, _, _ = run_sections(replies, "A", "B", "C")
    assert result == [
        ("00:00:00", "one"),
        ("00:00:01", "[Incomplete: section 2 of 3: API request failed (HTTP 400)]"),
        (
            "00:00:02",
            "```mermaid\ngraph TD\n```\n\n"
            "[Incomplete: section 3 of 3: the response reached the output token limit]",
        ),
    ]


def test_empty_answer_is_a_gap_unless_the_style_allows_it():
    replies = {"A": [(200, answer("one"))], "B": [(200, answer(""))]}
    result, _, _ = run_sections(replies, "A", "B", prompt_type="Summarization")
    assert result[1][1] == "[Incomplete: section 2 of 2: the model returned no summary]"
    result, _, _ = run_sections(replies, "A", "B", prompt_type="Concise Tweets")
    assert result == [("00:00:00", "one")]
    assert run_sections({"B": replies["B"]}, "B", prompt_type="Concise Tweets")[0] == []


def test_reuse_hook_serves_finished_sections_and_never_stores_failures(monkeypatch):
    stored = {}

    async def analysis(config, identity, produce):
        key = repr(identity)
        if key not in stored:
            stored[key] = await produce()
        return stored[key]

    monkeypatch.setitem(sys.modules, "summarizer.reuse", types.SimpleNamespace(analysis=analysis))
    replies = {"A": [(200, answer("one"))], "B": [(400, {}), (200, answer("two"))]}
    first, calls, _ = run_sections(replies, "A", "B", _reuse_run=True)
    assert calls == ["A", "B"] and first[1][1].startswith("[Incomplete:")
    second, calls, _ = run_sections(replies, "A", "B", _reuse_run=True)
    assert calls == ["B"]
    assert [text for _, text in second] == ["one", "two"]
    assert "secret-key" not in "".join(stored)


@pytest.mark.parametrize(
    "text",
    [
        "Please provide the transcript so I can summarize it.",
        "Please provide the transcript.",
        "It looks like you haven't included any text. Please share the content you'd like me to summarize.",
        "I don’t see a transcript here. Please paste the full text.",
    ],
)
def test_requests_for_input_are_recognized(text):
    assert chat.asks_for_input(text)


@pytest.mark.parametrize(
    "text",
    [
        "If you liked it, please share this video.",
        "Please share the video with a friend who needs it.",
        'The prompt reads "please provide the transcript so I can summarize it" and the model stalls.',
        "Please provide feedback early.",
        "Please provide the transcript so I can summarize it. " + "Real summary text. " * 40,
    ],
)
def test_legitimate_text_is_not_a_request_for_input(text):
    assert not chat.asks_for_input(text)


@pytest.mark.parametrize(
    "content,expected",
    [
        ("```mermaid\ngraph TD\n```", None),
        ("Intro\n\n```mermaid\ngraph TD\n```", None),
        ("```\none\n```\ntext\n```\ntwo\n```", None),
        ("```markdown\none\n```\ntext\n```markdown\ntwo\n```", None),
        ("```json\n{}\n```", "{}"),
        ("```markdown\n# T\n```mermaid\ngraph TD\n```\nEnd\n```", "# T\n```mermaid\ngraph TD\n```\nEnd"),
        ("<think>hm</think>\n```\nText\n```", "Text"),
    ],
)
def test_perplexity_only_loses_a_fence_around_the_whole_answer(content, expected):
    parsed = chat.parse_response_content(answer(content), "https://api.perplexity.ai")
    assert parsed == (expected or content)


@pytest.mark.parametrize("citations", [[], ["https://a.example"]])
def test_citations_cannot_mask_a_request_for_input(citations):
    body = answer("Please provide the transcript.", citations=citations)
    error, calls, _ = run_sections({"A": [(200, body)]}, "A")
    assert isinstance(error, APIError) and "missing input" in str(error)
    assert calls == ["A"]


@pytest.mark.parametrize(
    "citations, expected",
    [([], "one"), (["https://a.example"], "one\n\nSources:\n1. https://a.example")],
)
def test_citations_are_listed_after_the_answer(citations, expected):
    body = answer("one", citations=citations)
    result, _, _ = run_sections({"A": [(200, body)]}, "A")
    assert result[0][1] == expected


def test_long_paragraphs_split_at_sentence_then_word_then_limit():
    sentences = ("A" * 299 + ". ") * 2
    assert chunk_text(sentences + "b" * 300, 500)[0].rstrip() == "A" * 299 + "."
    words = chunk_text("word " * 400, 500)
    assert all(set(chunk.split()) == {"word"} for chunk in words)
    assert [len(chunk) for chunk in chunk_text("x" * 10_001, 500)] == [500] * 20 + [1]


def test_splitting_respects_the_limit_and_loses_nothing():
    rng = random.Random(0)
    parts = ["a", "bc. ", " ", "\n", "Word ", "x" * 700, "“Hi!” ", "句。", "00:00:01 ", "\n\n"]
    for _ in range(300):
        text = "".join(rng.choices(parts, k=rng.randint(1, 800)))
        limit = rng.choice([500, 777, 2000])
        chunks = chunk_text(text, limit)
        assert max(map(len, chunks)) <= limit
        assert re.sub(r"\s", "", "".join(chunks)) == re.sub(r"\s", "", text)
        assert "".join(chunks).count("Word") == text.count("Word")


def test_rest_of_a_split_line_keeps_its_source_time():
    chunks = extract_and_clean_chunks("00:01:00 " + "word " * 300, 500)
    assert len(chunks) > 2
    assert {timestamp for timestamp, _ in chunks} == {"00:01:00"}
    assert not any(timestamp for timestamp, _ in extract_and_clean_chunks("word " * 300, 500))


@pytest.mark.parametrize(
    "url,expected",
    [
        ("https://youtu.be/ID", "https://youtu.be/ID?t=62"),
        ("https://youtu.be/ID?si=a%2Bb", "https://youtu.be/ID?si=a%2Bb&t=62"),
        ("https://www.youtube.com/watch?v=ID", "https://www.youtube.com/watch?v=ID&t=62"),
        ("https://www.youtube.com/watch?v=ID&t=9s&list=L", "https://www.youtube.com/watch?v=ID&list=L&t=62"),
        ("https://youtu.be/ID#t=9", "https://youtu.be/ID?t=62"),
    ],
)
def test_source_links_have_one_valid_time(url, expected):
    config = {"source_url_or_path": url, "type_of_source": "YouTube Video"}
    formatted = format_summary_with_timestamps([("00:01:02", "Text")], config)
    assert formatted == f"00:01:02 - {expected}\n\nText"
    assert format_youtube_timestamp("bad", url) == "bad"


def test_incomplete_section_carries_text():
    error = IncompleteSection("half")
    assert isinstance(error, APIError) and error.text == "half"
