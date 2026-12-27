"""Acquisition failures fall back to the next downloader; local conversion failures do not."""

import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests

from summarizer.downloaders import DownloadManager
from summarizer.downloaders.cobalt import CobaltDownloader
from summarizer.downloaders.ytdlp import YtdlpDownloader
from summarizer.exceptions import AudioProcessingError, ConfigurationError
from summarizer.handlers import AudioConversionError, process_audio_file

URL = "https://youtu.be/9bZkp7q19f0"


def _raw_fetch(content=b"raw"):
    def fetch(url, temp_dir=None, verbose=False, use_proxy=False):
        path = Path(temp_dir) / "raw.webm"
        path.write_bytes(content)
        return str(path)

    return MagicMock(side_effect=fetch)


def _manager(*fetchers):
    manager = DownloadManager()
    for downloader, fetch in zip(manager.downloaders, fetchers):
        downloader.fetch_audio = fetch
    return manager


def _ffmpeg(convert):
    return patch("subprocess.run", side_effect=lambda command, **kwargs: convert(command))


def _write_output(command):
    Path(command[-1]).write_bytes(b"mp3")


def _exit_1(command, stderr=b"No space left on device"):
    Path(command[-1]).write_bytes(b"partial")
    raise subprocess.CalledProcessError(1, command, stderr=stderr)


def _missing(command):
    raise FileNotFoundError(2, "No such file or directory", "ffmpeg")


@pytest.mark.parametrize("convert, message", [
    (_missing, "Could not run FFmpeg"), (_exit_1, "No space left"),
    (lambda cmd: _exit_1(cmd, b"Unknown encoder 'libmp3lame'"), "Unknown encoder"),
    (lambda cmd: _exit_1(cmd, b"Error opening output files: Permission denied"), "Permission denied"),
])
def test_local_conversion_failure_does_not_download_again(convert, message, tmp_path):
    first, second, third = _raw_fetch(), _raw_fetch(), _raw_fetch()
    with _ffmpeg(convert) as run, pytest.raises(AudioConversionError, match=message):
        _manager(first, second, third).download_audio(URL, temp_dir=str(tmp_path))
    run.assert_called_once()
    first.assert_called_once()
    second.assert_not_called()
    third.assert_not_called()
    assert not list(tmp_path.iterdir())


def test_failed_download_falls_back(tmp_path):
    second = _raw_fetch()
    manager = _manager(MagicMock(side_effect=AudioProcessingError("HTTP 403")), second)
    with _ffmpeg(_write_output):
        path = manager.download_audio(URL, temp_dir=str(tmp_path))
    second.assert_called_once()
    assert list(tmp_path.iterdir()) == [Path(path)]


def test_conversion_failure_after_fallback_stops(tmp_path):
    third = _raw_fetch()
    manager = _manager(MagicMock(side_effect=AudioProcessingError("403")), _raw_fetch(), third)
    with _ffmpeg(_missing), pytest.raises(AudioConversionError):
        manager.download_audio(URL, temp_dir=str(tmp_path))
    third.assert_not_called()


@pytest.mark.parametrize("stderr", [b"Invalid data found when processing input", b"Conversion failed!"])
def test_unreadable_or_unclassified_media_falls_back(tmp_path, stderr):
    fetches = []

    def convert(command):
        fetches.append(command)
        if len(fetches) == 1:
            _exit_1(command, stderr)
        _write_output(command)

    second = _raw_fetch()
    with _ffmpeg(convert):
        path = _manager(_raw_fetch(), second).download_audio(URL, temp_dir=str(tmp_path))
    second.assert_called_once()
    assert list(tmp_path.iterdir()) == [Path(path)]


@pytest.mark.parametrize("intact_quarters", [1, 3])
def test_late_aac_corruption_falls_back(tmp_path, intact_quarters):
    tone = tmp_path / "tone.m4a"
    try:
        subprocess.run(
            ["ffmpeg", "-f", "lavfi", "-i", "sine=duration=12", "-c:a", "aac",
             "-movflags", "+faststart", str(tone)],
            check=True, capture_output=True,
        )
    except FileNotFoundError:
        pytest.skip("FFmpeg not installed")
    # Faststart keeps the sample table ahead of the packets we overwrite.
    data = tone.read_bytes()
    damaged = tmp_path / "damaged.m4a"
    cut = len(data) * intact_quarters // 4
    damaged.write_bytes(data[:cut] + bytes(len(data) - cut))
    subprocess.run(
        ["ffmpeg", "-xerror", "-i", str(damaged), "-t", "1", "-f", "null", "-"],
        check=True, capture_output=True,
    )

    replacement = MagicMock(return_value=str(tone))
    third = MagicMock(side_effect=AssertionError("unexpected third download"))
    manager = _manager(MagicMock(return_value=str(damaged)), replacement, third)
    path = Path(manager.download_audio(URL, temp_dir=str(tmp_path)))
    replacement.assert_called_once()
    assert path.stat().st_size > 0
    assert list(tmp_path.iterdir()) == [path]


def test_invalid_speed_is_rejected_before_downloading(tmp_path):
    first = _raw_fetch()
    with pytest.raises(ConfigurationError, match="speed"):
        _manager(first).download_audio(URL, temp_dir=str(tmp_path), audio_speed=0)
    first.assert_not_called()


def test_real_ffmpeg_distinguishes_bad_media_from_bad_output(tmp_path):
    garbage, tone = tmp_path / "bad.webm", tmp_path / "tone.wav"
    garbage.write_bytes(b"<html>blocked</html>")
    try:
        subprocess.run(
            ["ffmpeg", "-f", "lavfi", "-i", "sine=duration=1", str(tone)],
            check=True, capture_output=True,
        )
    except FileNotFoundError:
        pytest.skip("FFmpeg not installed")
    with pytest.raises(AudioProcessingError) as bad_media:
        process_audio_file(str(garbage), str(tmp_path / "out.mp3"))
    assert not isinstance(bad_media.value, AudioConversionError)
    with pytest.raises(AudioConversionError):
        process_audio_file(str(tone), str(tmp_path / "missing" / "out.mp3"))
    process_audio_file(str(tone), str(tmp_path / "out.mp3"))


@pytest.mark.parametrize("extension", ["webm", "mp3"])
def test_ytdlp_audio_is_converted_to_a_separate_file(extension, tmp_path):
    yt_dlp = MagicMock()

    def youtube_dl(options):
        def extract_info(url, download):
            Path(options["outtmpl"] % {"ext": extension}).write_bytes(b"raw")
        context = MagicMock()
        context.__enter__.return_value.extract_info = extract_info
        context.__exit__.return_value = False
        return context

    yt_dlp.YoutubeDL = youtube_dl
    with patch("summarizer.downloaders.ytdlp._load_ytdlp", return_value=yt_dlp), \
         _ffmpeg(_write_output):
        path = Path(YtdlpDownloader().download_audio(URL, temp_dir=str(tmp_path)))
    assert path.read_bytes() == b"mp3"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("method", ["fetch_audio", "download_video"])
def test_interrupted_cobalt_stream_leaves_no_file(method, tmp_path):
    def interrupted(**kwargs):
        yield b"partial"
        raise requests.ConnectionError("interrupted")

    response = MagicMock(iter_content=interrupted)
    response.__enter__.return_value = response
    response.__exit__.return_value = False
    downloader = CobaltDownloader("http://cobalt.test")
    with patch.object(downloader, "_resolve_download_url", return_value="http://cdn.test/f"), \
         patch("requests.get", return_value=response), \
         pytest.raises(AudioProcessingError, match="interrupted"):
        getattr(downloader, method)("https://example.com/v", temp_dir=str(tmp_path))
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("configured, env, expected", [
    ("http://chosen:9000", "http://cobalt:9000", "http://chosen:9000"),
    ("http://localhost:9000", "http://cobalt:9000", "http://cobalt:9000"),
    ("http://localhost:9000/", "http://cobalt:9000", "http://cobalt:9000"),
    (None, "http://cobalt:9000", "http://cobalt:9000"),
    (None, None, "http://localhost:9000"),
    ("http://chosen:9000", None, "http://chosen:9000"),
])
def test_explicit_cobalt_url_beats_environment(configured, env, expected, monkeypatch):
    monkeypatch.delenv("COBALT_BASE_URL", raising=False)
    if env:
        monkeypatch.setenv("COBALT_BASE_URL", env)
    manager = DownloadManager(configured)
    assert manager.cobalt_base_url == expected
    assert manager.downloaders[-1].base_url == expected
