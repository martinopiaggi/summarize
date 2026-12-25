"""What scripts rely on: exit codes, clean stdout, and options reaching the pipeline."""

import json
import os
import subprocess
import sys
import types
from pathlib import Path
from unittest.mock import patch

import pytest

import summarizer.__main__ as cli_module
from summarizer.config import DEFAULT_CONFIG
from summarizer.prompts import get_available_prompts

ROOT = Path(__file__).resolve().parent.parent

# Runs the real CLI in a subprocess with only the pipeline replaced.
DRIVER = """
import summarizer.__main__ as cli
from summarizer.exceptions import SummarizerError
from summarizer.progress import print_status

def fake_main(config):
    source = config["source_url_or_path"]
    print("stray library output")
    print_status("Working", "PROCESSING", config["verbose"])
    if "bad" in source:
        raise SummarizerError("boom")
    if "partial" in source:
        config["incomplete"] = True
        return "Part one\\n\\n[Incomplete: section 2 failed]"
    return "Summary è 🎬"

cli.main = fake_main
cli.pdf_available = lambda: True
cli.render_pdf = lambda *args, **kwargs: b"%PDF-\\xff\\r\\n"
cli.cli()
"""
BASE = ("--no-config", "--base-url", "https://llm.invalid/v1", "--model", "m", "--api-key", "k")


def run(cwd, *args, driver=DRIVER):
    program = ["-c", driver] if driver else ["-m", "summarizer"]
    env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONIOENCODING": "cp1252"}
    return subprocess.run([sys.executable, *program, *args], cwd=cwd, env=env, capture_output=True, timeout=60)


def run_in_process(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["summarizer", *args])
    cli_module.cli()


@pytest.mark.parametrize("verbose", [(), ("-v",)])
def test_no_save_stdout_is_exactly_the_json(tmp_path, verbose):
    result = run(tmp_path, *BASE, "--source", "https://x.test/ok", "--no-save", "-f", "json", *verbose)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.decode("utf-8"))["summary"] == "Summary è 🎬"
    assert b"Completed all 1 sources" in result.stderr or b"All 1 sources" in result.stderr
    assert list(tmp_path.iterdir()) == []


def test_no_save_json_batch_is_one_valid_document_even_on_partial_failure(tmp_path):
    result = run(tmp_path, *BASE, "--source", "ok", "bad", "partial", "--no-save", "-f", "json")
    assert result.returncode == 1
    summaries = json.loads(result.stdout)
    assert [(item["source"], item["incomplete"]) for item in summaries] == [("ok", False), ("partial", True)]


def test_no_save_pdf_stdout_is_exactly_the_pdf(tmp_path):
    result = run(tmp_path, *BASE, "--source", "https://x.test/ok", "--no-save", "-f", "pdf")
    assert (result.returncode, result.stdout) == (0, b"%PDF-\xff\r\n")


def test_no_save_refuses_to_concatenate_pdfs(tmp_path):
    result = run(tmp_path, *BASE, "--source", "a", "b", "--no-save", "-f", "pdf")
    assert (result.returncode, result.stdout) == (1, b"")
    assert b"only one PDF" in result.stderr


@pytest.mark.parametrize("sources,saved,completed", [
    (["bad"], 0, "0/1"),
    (["ok", "bad"], 1, "1/2"),
    (["partial"], 1, "0/1"),
    (["ok", "partial", "bad"], 2, "1/3"),
])
def test_failed_and_partial_batches_exit_nonzero(tmp_path, sources, saved, completed):
    result = run(tmp_path, *BASE, "--output-dir", "out", "--source", *sources)
    assert result.returncode == 1
    assert f"Completed {completed} sources".encode() in result.stdout
    files = list((tmp_path / "out").iterdir())
    assert len(files) == saved
    if "partial" in sources:
        assert b"Incomplete summary" in result.stdout
        assert any("[Incomplete: section 2 failed]" in path.read_text(encoding="utf-8") for path in files)


def test_partial_result_still_reaches_stdout(tmp_path):
    result = run(tmp_path, *BASE, "--source", "partial", "--no-save", "-f", "json")
    assert result.returncode == 1
    assert "[Incomplete: section 2 failed]" in json.loads(result.stdout)["summary"]
    assert b"Incomplete summary" in result.stderr


def test_missing_local_file_exits_nonzero_without_stubs(tmp_path):
    result = run(
        tmp_path, *BASE, "--type", "Local File", "--source", "missing.mp4", "--no-save", driver=None
    )
    assert (result.returncode, result.stdout) == (1, b"")
    assert b"missing.mp4" in result.stderr


def test_explicit_config_path_is_loaded(tmp_path):
    (tmp_path / "custom.yaml").write_text(
        "default_provider: demo\nproviders:\n  demo:\n    base_url: https://llm.invalid/v1\n    model: from-yaml\n",
        encoding="utf-8",
    )
    result = run(tmp_path, "--config", "custom.yaml", "--source", "ok", "--no-save", "-f", "json")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["model"] == "from-yaml"


@pytest.mark.parametrize("command", [("--source", "ok", "--no-save"), ("pdf", "x.md")])
@pytest.mark.parametrize("content", [None, "a: [broken"])
def test_unusable_config_is_reported_without_a_traceback(tmp_path, command, content):
    if content is not None:
        (tmp_path / "custom.yaml").write_text(content, encoding="utf-8")
    result = run(tmp_path, "--config", "custom.yaml", *command)
    assert result.returncode == 1
    output = result.stdout + result.stderr
    assert b"custom.yaml" in output and b"Traceback" not in output


def test_bad_style_and_output_dir_are_rejected_before_any_work(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "summarizer.yaml").write_text("defaults:\n  prompt-type: Nope\n", encoding="utf-8")
    (tmp_path / "file").write_text("", encoding="utf-8")
    with patch.object(cli_module, "process_url") as process:
        with pytest.raises(SystemExit) as exit_info:
            run_in_process(monkeypatch, *BASE[1:], "--source", "ok")
        assert exit_info.value.code == 1
        with pytest.raises(SystemExit) as exit_info:
            run_in_process(monkeypatch, *BASE, "--source", "ok", "--output-dir", "file")
        assert exit_info.value.code == 1
    assert not process.called
    assert "Unknown prompt type: 'Nope'" in capsys.readouterr().out


def test_options_override_yaml_and_reach_the_runtime_config(tmp_path, monkeypatch):
    # The parent change adds these defaults; build_runtime_config forwards every default.
    for key, default in {"regenerate": False, "refresh": False, "openai_upload_ttl_seconds": 0}.items():
        monkeypatch.setitem(DEFAULT_CONFIG, key, default)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "summarizer.yaml").write_text(
        "defaults:\n  visual: true\n  use-proxy: true\n  openai-upload-ttl-seconds: 7200\n", encoding="utf-8"
    )
    keys = ("visual", "use_proxy", "regenerate", "refresh", "openai_upload_ttl_seconds")

    def effective(*flags):
        with patch.object(cli_module, "process_url", return_value=True) as process:
            run_in_process(monkeypatch, *BASE[1:], "--source", "ok", "--no-save", *flags)
        return tuple(process.call_args.args[1][key] for key in keys)

    assert effective() == (True, True, False, False, 7200)
    assert effective(
        "--no-visual", "--no-use-proxy", "--regenerate", "--refresh", "--openai-upload-ttl-seconds", "3600"
    ) == (False, False, True, True, 3600)


def test_clear_cache_runs_alone_or_before_the_sources(tmp_path, monkeypatch):
    calls = []
    reuse = types.ModuleType("summarizer.reuse")
    reuse.clear_cache = lambda scope, settings: calls.append((scope, settings["output_dir"]))
    monkeypatch.setitem(sys.modules, "summarizer.reuse", reuse)
    monkeypatch.chdir(tmp_path)

    run_in_process(monkeypatch, "--clear-cache", "--output-dir", "saved")
    assert calls == [("local", "saved")]

    with patch.object(cli_module, "process_url", side_effect=lambda *a: calls.append(a[0]) or True):
        run_in_process(monkeypatch, *BASE, "--clear-cache", "--source", "ok", "--no-save")
    assert calls == [("local", "saved"), ("local", "summaries"), "ok"]


def test_prompt_choices_come_from_the_registry(monkeypatch):
    for name in get_available_prompts():
        monkeypatch.setattr(sys, "argv", ["summarizer", "--prompt-type", name])
        assert cli_module.parse_args().prompt_type == name
