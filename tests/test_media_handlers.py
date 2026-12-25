from pathlib import Path
from unittest.mock import patch

import pytest
import requests

from summarizer.core import main
from summarizer.exceptions import AudioProcessingError, ConfigurationError
from summarizer.handlers import audio_tempo_filter, download_shared_video, process_audio_file
from summarizer.transcription import _fetch_local_transcript
from summarizer.visual import normalize_video, resolve_video_source


@pytest.mark.parametrize("speed, expected", [
    (1, ""), (0.25, "atempo=0.5,atempo=0.5"), (3, "atempo=2,atempo=1.5"),
])
def test_audio_and_visual_use_the_same_tempo(speed, expected):
    probe = {"container": "mp4", "audio_codec": "aac"}
    with patch("subprocess.run") as run, patch("summarizer.visual.probe_video", return_value=probe):
        process_audio_file("video.mp4", "out.mp3", speed)
        normalize_video("video.mp4", {}, {"speed": speed})
    assert run.call_count == (2 if expected else 1)
    for call in run.call_args_list:
        cmd = call.args[0]
        if expected:
            assert cmd[cmd.index("-filter:a") + 1] == expected
        else:
            assert "-filter:a" not in cmd


@pytest.mark.parametrize("speed", [0, -1, "bad", "inf", "nan"])
def test_invalid_tempo_is_rejected_before_building_filter(speed):
    with pytest.raises(ConfigurationError, match="speed"):
        audio_tempo_filter(speed)


def _response(content):
    response = requests.Response()
    response.status_code = 200
    response._content = content
    response._content_consumed = True
    return response


@pytest.mark.parametrize("visual", [False, True])
@pytest.mark.parametrize("autodetect", [False, True])
@pytest.mark.parametrize("kind, url", [
    ("Google Drive Video Link", "https://drive.google.com/file/d/foo/view"),
    ("Dropbox Video Link", "https://www.dropbox.com/s/foo/video.mp4?raw=1"),
])
def test_shared_links_use_one_download_path(kind, url, visual, autodetect, monkeypatch):
    monkeypatch.setenv("PROXY_URL", "http://proxy.test:9000")
    monkeypatch.setenv("GROQ_API_KEY", "test")
    monkeypatch.delenv("NO_PROXY", raising=False)
    responses = [_response(b"video")]
    if "Google" in kind:
        warning = _response(b"confirm")
        warning.cookies.set("download_warning_foo", "token")
        responses.insert(0, warning)
    config = {"type_of_source": "Video URL" if autodetect else kind, "source_url_or_path": url, "use_proxy": True}
    with patch("requests.Session.get", side_effect=responses) as get:
        if visual:
            path, owned = resolve_video_source(config)
            try:
                assert owned and Path(path).read_bytes() == b"video"
            finally:
                Path(path).unlink()
        else:
            with patch("summarizer.handlers.process_audio_file") as encode, \
                 patch("summarizer.transcription.transcribe_audio", return_value="text"):
                assert _fetch_local_transcript(config) == "text"
            assert not Path(encode.call_args.args[0]).exists()
    assert get.call_count == len(responses)
    assert ("confirm=token" if "Google" in kind else "dl=1") in get.call_args.args[0]
    assert get.call_args.kwargs["proxies"]["https"] == "http://proxy.test:9000"


def test_interrupted_download_removes_partial_video(tmp_path):
    response = _response(b"")
    def interrupted(**kwargs):
        yield b"partial"
        raise requests.ConnectionError("interrupted")

    response.iter_content = interrupted
    with patch("requests.Session.get", return_value=response):
        with pytest.raises(AudioProcessingError):
            download_shared_video("Dropbox Video Link", "https://dropbox.com/s/test", temp_dir=tmp_path)
    assert not list(tmp_path.iterdir())


def test_failed_normalization_removes_only_downloaded_video(tmp_path):
    video = tmp_path / "input.mp4"
    video.write_bytes(b"input")
    config = {"visual": True, "source_url_or_path": str(video), "base_url": "test", "model": "m", "api_key": "test"}
    for owned in (False, True):
        with patch("summarizer.visual.resolve_video_source", return_value=(str(video), owned)), \
             patch("summarizer.visual.normalize_video", side_effect=AudioProcessingError("invalid")):
            with pytest.raises(AudioProcessingError):
                main(config)
        assert video.exists() is not owned
