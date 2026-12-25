"""Tests for the collision-safe summary writer."""

from datetime import datetime
from unittest.mock import patch

import pytest

import summarizer.output as output
from summarizer.output import save_output


@pytest.fixture
def fixed_clock():
    with patch.object(output, "datetime") as clock:
        clock.now.return_value = datetime(2026, 1, 2, 3, 4, 5)
        yield


def test_same_second_saves_never_overwrite(tmp_path, fixed_clock):
    urls = ["https://www.youtube.com/watch?v=aaa", "https://www.youtube.com/watch?v=bbb"]
    paths = [save_output(tmp_path, url, text, ".md") for url, text in zip([*urls, urls[0]], ["A", "B", "A2"])]

    assert len(set(paths)) == 3
    assert [path.read_text(encoding="utf-8") for path in paths] == ["A", "B", "A2"]
    assert all(path.name.startswith("watch_") and path.name.endswith("_20260102_030405.md") for path in paths)


def test_text_is_utf8_with_untouched_newlines_and_bytes_are_kept(tmp_path):
    assert save_output(tmp_path, "a", "è\n🎬", ".json").read_bytes() == "è\n🎬".encode("utf-8")
    assert save_output(tmp_path, "a", b"%PDF-\r\n\xff", ".pdf").read_bytes() == b"%PDF-\r\n\xff"


@pytest.mark.parametrize("source,prefix", [
    ("https://example.com/videos/", "summary_"),
    ("..", "summary_"),
    ("C:\\videos\\my talk.mp4", "my_talk.mp4_"),
    ("https://example.com/a:b*c?token=secret", "a_b_c_"),
    ("/x/" + "長" * 300 + ".mp4", "長" * 50 + "_"),
])
def test_names_are_safe_on_every_filesystem(tmp_path, source, prefix):
    path = save_output(tmp_path / "new" / "dir", source, "x", ".md")
    assert path.parent == tmp_path / "new" / "dir"
    assert path.name.startswith(prefix)
    assert "secret" not in path.name
