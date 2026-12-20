import pytest

from summarizer.api_utils import build_runtime_config
from summarizer.config_file import merge_configs
from summarizer.exceptions import ConfigurationError
from webapp.summarization import job_config
from summarizer.runtime_env import normalize_config_section
from summarizer.api import chunk_text


def test_normalize_config_section_accepts_kebab_and_snake_case():
    normalized = normalize_config_section(
        {
            "chunk-size": 1200,
            "parallel-calls": 12,
            "max-tokens": 2048,
        }
    )

    assert normalized == {
        "chunk_size": 1200,
        "parallel_api_calls": 12,
        "max_output_tokens": 2048,
    }


def test_webapp_uses_the_same_config_and_limits_as_other_clients():
    file_config = {
        "defaults": {"chunk-size": 1000, "use-proxy": True, "cache-transcript-persist": True},
        "providers": {"demo": {"chunk-size": 500, "parallel-calls": 7, "max-tokens": 800}},
    }
    sidebar = {"provider": "demo", "verbose": False, "language": "it", "sidecar": "none"}
    config = job_config("video", "YouTube Video", True, sidebar, file_config)
    expected = build_runtime_config(
        merge_configs(file_config, sidebar), "video", "YouTube Video", force_download=True
    )
    assert config == expected
    assert config["use_proxy"] and config["cache_transcript_persist"]
    assert config["chunk_size"] == 500 and config["parallel_api_calls"] == 7
    assert not config["use_youtube_captions"]
    file_config["providers"]["demo"]["chunk-size"] = 20
    with pytest.raises(ConfigurationError, match="chunk_size"):
        job_config("video", "YouTube Video", True, sidebar, file_config)


def test_chunk_text_changes_chunk_count_when_chunk_size_changes():
    transcript = "\n".join(
        f"00:00:{idx:02d} " + ("lorem ipsum dolor sit amet " * 12)
        for idx in range(12)
    )

    small_chunks = chunk_text(transcript, 500)
    large_chunks = chunk_text(transcript, 2000)

    assert len(small_chunks) > len(large_chunks)


def test_chunk_text_uses_same_minimum_as_streamlit():
    transcript = "\n".join(
        f"00:00:{idx:02d} " + ("alpha beta gamma delta " * 10)
        for idx in range(8)
    )

    assert chunk_text(transcript, 100) == chunk_text(transcript, 500)
    assert len(chunk_text(transcript, 500)) > len(chunk_text(transcript, 1000))
