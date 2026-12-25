"""The packaged starter config is canonical; the copies in the repository root must follow it."""

from pathlib import Path

import yaml

from summarizer.config_file import create_example_config

ROOT = Path(__file__).resolve().parents[1]
DOCKER_DEFAULTS = {
    "keep-history": True,
    "cobalt-base-url": "http://cobalt:9000",
    "cache-transcript-persist": True,
}


def test_root_example_matches_the_packaged_starter_config():
    root_example = (ROOT / "summarizer.example.yaml").read_text(encoding="utf-8")
    assert root_example == create_example_config(), (
        "Run: cp summarizer/summarizer.example.yaml summarizer.example.yaml"
    )


def test_docker_config_differs_only_where_docker_needs_it():
    expected = yaml.safe_load(create_example_config())
    expected["defaults"].update(DOCKER_DEFAULTS)
    # The image does not install the litellm extra.
    expected["providers"] = {
        name: provider
        for name, provider in expected["providers"].items()
        if provider["base_url"] != "litellm"
    }
    docker = yaml.safe_load((ROOT / "summarizer.docker.yaml").read_text(encoding="utf-8"))
    assert docker == expected
