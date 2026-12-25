"""HTTP request handling: config snapshots, upload identity, cache controls and partial results."""

import json
import threading
from pathlib import Path
from unittest.mock import patch

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("multipart")
from fastapi.testclient import TestClient

from summarizer import server
from summarizer.exceptions import ConfigurationError

FILE_CONFIG = {
    "default_provider": "demo",
    "providers": {"demo": {"base-url": "https://api.example.com/v1", "model": "demo-model", "chunk-size": 4000}},
}
OPENAPI_FILE = Path(__file__).parent.parent / "fern/apis/summarize/openapi.json"


@pytest.fixture
def client():
    return TestClient(server.create_app())


@pytest.fixture
def load_config():
    with patch("summarizer.server.load_config_file", return_value=FILE_CONFIG) as load:
        yield load


@pytest.fixture
def run(load_config):
    with patch("summarizer.server.main", return_value="summary") as main:
        yield main


def configs(run):
    return [call.args[0] for call in run.call_args_list]


def upload(client, name="talk.mp4", content=b"video", headers=None, **options):
    response = client.post(
        "/summarize/upload", data=options, files={"file": (name, content)}, headers=headers
    )
    assert response.status_code == 200
    return response.json()


def test_batch_reads_config_once_and_keeps_sources_separate(client, load_config, run):
    run.side_effect = lambda config: config.update(model="changed", incomplete=True) or "summary"
    sources = ["https://example.com/a", "https://example.com/b", "https://example.com/c"]
    data = client.post("/summarize/batch", json={"sources": sources}).json()

    assert load_config.call_count == 1
    assert [config["source_url_or_path"] for config in configs(run)] == sources
    assert len({id(config) for config in configs(run)}) == 3
    assert [result["source"] for result in data["results"]] == sources


@pytest.mark.parametrize("options, load_error", [
    ({"prompt_type": "No such style"}, None),
    ({"provider": "missing"}, None),
    ({}, ConfigurationError("bad yaml")),
])
def test_invalid_settings_fail_every_batch_item_before_any_work(client, load_config, run, options, load_error):
    load_config.side_effect = load_error
    data = client.post("/summarize/batch", json={"sources": ["a", "b"], **options}).json()

    assert (data["success_count"], data["total_count"]) == (0, 2)
    assert {result["error_type"] for result in data["results"]} == {"ConfigurationError"}
    assert load_config.call_count == 1
    run.assert_not_called()


def test_invalid_style_is_rejected_before_the_upload_is_copied(client, run):
    with patch("summarizer.server._save_upload") as save:
        data = upload(client, prompt_type="No such style")
    assert data["error_type"] == "ConfigurationError"
    save.assert_not_called()
    run.assert_not_called()


def test_upload_identity_follows_content_not_path_or_name(client, run):
    upload(client, "first.mp4", b"same")
    upload(client, "second.mp4", b"same", prompt_type="Tutorial")
    upload(client, "first.mp4", b"different")
    upload(client, "same.txt", b"same")

    first, renamed, changed, text = configs(run)
    assert first["cache_source_id"] == renamed["cache_source_id"]
    assert len({config["cache_source_id"] for config in (first, changed, text)}) == 3
    assert len({config["source_url_or_path"] for config in configs(run)}) == 4
    assert not any(Path(config["source_url_or_path"]).exists() for config in configs(run))


def test_upload_reaches_the_pipeline_unchanged(client, run):
    content = bytes(range(256)) * 5000  # more than one read
    seen = []
    run.side_effect = lambda config: seen.append(Path(config["source_url_or_path"]).read_bytes()) or "summary"
    upload(client, content=content)
    assert seen == [content]


@pytest.mark.parametrize("option", ["regenerate", "refresh"])
def test_cache_controls_reach_every_route(client, run, option):
    client.post("/summarize", json={"source": "a", option: True})
    client.post("/summarize/batch", json={"sources": ["a"], option: True})
    upload(client, **{option: "true"})
    client.post("/summarize", json={"source": "a"})

    assert [config[option] for config in configs(run)] == [True, True, True, False]
    other = {"regenerate": "refresh", "refresh": "regenerate"}[option]
    assert not any(config[other] for config in configs(run))


@pytest.mark.parametrize("field", ["cache_scope", "cache_source_id"])
def test_clients_cannot_choose_scope_or_identity(client, run, field):
    assert client.post("/summarize", json={"source": "a", field: "x"}).status_code == 422
    assert client.post("/summarize/batch", json={"sources": ["a"], field: "x"}).status_code == 422
    response = client.post("/summarize/upload", data={field: "x"}, files={"file": ("a.txt", b"a")})
    assert response.status_code == 422
    run.assert_not_called()


def test_yaml_cannot_choose_scope_or_identity(client, load_config, run):
    load_config.return_value = {**FILE_CONFIG, "defaults": {"cache-scope": "shared", "cache-source-id": "x"}}
    client.post("/summarize", json={"source": "a"})
    assert configs(run)[0]["cache_scope"].startswith("http:")
    assert configs(run)[0]["cache_source_id"] is None


def test_anonymous_reuse_requires_the_same_session(client, run):
    upload(client)
    client.post("/summarize", json={"source": "a"})
    client.cookies.clear()
    upload(client)
    first, same, other = [config["cache_scope"] for config in configs(run)]
    assert first == same != other


def test_callers_with_different_authorization_do_not_share_a_scope(client, run):
    for token in ("Bearer alice-token", "Bearer alice-token", "Bearer bob-token"):
        upload(client, headers={"Authorization": token})
    upload(client)

    alice, again, bob, anonymous = [config["cache_scope"] for config in configs(run)]
    assert alice == again
    assert len({alice, bob, anonymous}) == 3
    assert "alice-token" not in alice


def test_real_text_upload_fallback_resolves_jev_once_and_reuses_analysis(client, load_config):
    from unittest.mock import AsyncMock

    load_config.return_value = {
        "default_provider": "demo",
        "defaults": {"visual": True, "use-jev-prefiltering": True},
        "providers": {
            "demo": {"base-url": "https://example.test", "model": "demo", "api-key": "test-key"},
            "openrouter": {"base-url": "https://openrouter.ai/api/v1", "api-key": "test-scorer"},
        },
    }
    with (
        patch("summarizer.jev.score_units", AsyncMock(return_value={"keep_0": 0.9})) as score,
        patch("summarizer.api.process_chunk", AsyncMock(return_value="ok")) as send,
    ):
        for filename in ("test.txt", "renamed.txt"):
            result = client.post("/summarize/upload", files={"file": (filename, b"source")}).json()
            assert result["success"] and "ok" in result["summary"]
    assert score.call_count == send.call_count == 1


def test_partial_results_are_marked(client, run):
    def partial_for_b(config):
        if config["source_url_or_path"] == "b":
            config["incomplete"] = True
        return "summary"

    run.side_effect = partial_for_b
    batch = client.post("/summarize/batch", json={"sources": ["a", "b"]}).json()
    single = client.post("/summarize", json={"source": "b"}).json()

    assert [result["incomplete"] for result in batch["results"]] == [False, True]
    assert (batch["success_count"], batch["incomplete_count"]) == (2, 1)
    assert batch["results"][0]["model"] == "demo-model"
    assert batch["results"][0]["prompt_type"] == "Questions and answers"
    assert (single["success"], single["incomplete"]) == (True, True)


@pytest.mark.parametrize("source, source_type, visual", [
    ("notes.txt", "TXT", False),
    ("/data/talk.MP3", "Local File", False),
    ("/data/notes.srt", "Local File", False),
    ("/data/talk.mp4", "Local File", True),
    ("/data/talk.webm", "Local File", True),
    ("https://example.com/talk.mp3?token=1", "Video URL", False),
    ("https://example.com/watch.html", "Video URL", True),
    ("https://youtube.com/watch?v=abc", "YouTube Video", True),
])
def test_visual_mode_is_skipped_for_text_and_audio(client, run, source, source_type, visual):
    client.post("/summarize", json={"source": source, "type": source_type, "visual": True})
    assert configs(run)[0]["visual"] is visual


def test_uploaded_audio_skips_visual_mode_set_in_yaml(client, load_config, run):
    load_config.return_value = {**FILE_CONFIG, "defaults": {"visual": True}}
    upload(client, "talk.mp3")
    upload(client, "notes.txt")
    upload(client, "talk.mp4")
    assert [config["visual"] for config in configs(run)] == [False, False, True]


def test_discovery_reads_yaml_spellings(client, load_config):
    load_config.return_value = {
        **FILE_CONFIG, "defaults": {"chunk-size": 9000, "max-tokens": 100, "api-key": "private-value"},
    }
    assert client.get("/providers").json() == [
        {"name": "demo", "base_url": "https://api.example.com/v1", "model": "demo-model", "chunk_size": 4000}
    ]
    data = client.get("/config").json()
    assert data["providers"]["demo"]["chunk_size"] == data["providers"]["demo"]["chunk-size"] == 4000
    assert data["defaults"]["chunk_size"] == 9000
    assert data["defaults"]["max_output_tokens"] == data["defaults"]["max-tokens"] == 100
    assert "private-value" not in json.dumps(data)


def test_discovery_accepts_empty_yaml_sections(client, load_config):
    load_config.return_value = {"providers": None, "defaults": None}
    assert client.get("/providers").json() == []
    assert client.get("/config").json()["defaults"] == {}


def test_blocking_work_stays_off_the_event_loop(client, load_config, run):
    async def loop_thread():
        return threading.get_ident()

    threads = []

    def record(result):
        return lambda *args: threads.append(threading.get_ident()) or result

    load_config.side_effect = record(FILE_CONFIG)
    run.side_effect = record("summary")
    with client, patch("summarizer.server._save_upload", side_effect=record("digest")):
        event_loop = client.portal.call(loop_thread)
        client.get("/providers")
        client.get("/config")
        client.post("/summarize", json={"source": "a"})
        client.post("/summarize/batch", json={"sources": ["a"]})
        upload(client)
    assert len(threads) == 9
    assert event_loop not in threads


def test_published_openapi_matches_the_server():
    published = json.loads(OPENAPI_FILE.read_text(encoding="utf-8"))["components"]["schemas"]
    current = server.create_app().openapi()["components"]["schemas"]
    for name in current.keys() - {"ValidationError", "HTTPValidationError"}:
        assert published[name].get("properties") == current[name].get("properties"), name
        assert published[name].get("required") == current[name].get("required"), name
