"""Mock-based tests for video download methods."""

import os
import shutil
import tempfile
import uuid
from unittest.mock import patch, MagicMock

import pytest

from summarizer.downloaders import DownloadManager
from summarizer.downloaders.ytdlp import YtdlpDownloader, _apply_common_options
from summarizer.downloaders.cobalt import CobaltDownloader
from summarizer.exceptions import AudioProcessingError


class TestDownloadManagerVideo:
    def test_ytdlp_runs_before_pytubefix(self):
        dm = DownloadManager()
        names = [d.__class__.__name__ for d in dm.downloaders]
        assert names.index("YtdlpDownloader") < names.index("YouTubeDownloader")

    def test_fallback_order(self):
        dm = DownloadManager()
        with patch.object(dm.downloaders[0], "supports", return_value=False), \
             patch.object(dm.downloaders[1], "supports", return_value=True), \
             patch.object(dm.downloaders[1], "download_video", return_value="/fake/video.mp4"):
            result = dm.download_video("http://example.com/video")
            assert result == "/fake/video.mp4"

    @pytest.mark.parametrize("method", ["download_audio", "download_video"])
    def test_fallback_preserves_options(self, method, tmp_path):
        manager = DownloadManager()
        primary, backup = manager.downloaders[:2]
        options = {"temp_dir": str(tmp_path), "use_proxy": True, "verbose": False}
        if method == "download_audio":
            options["audio_speed"] = 1.5
        url = "https://youtu.be/9bZkp7q19f0"
        with patch.object(primary, method, side_effect=AudioProcessingError("failed")), \
             patch.object(backup, method, return_value="result") as fetch:
            assert getattr(manager, method)(url, **options) == "result"
        fetch.assert_called_once_with(url, **options)

    def test_combines_fallback_errors(self):
        dm = DownloadManager()
        with patch.object(dm.downloaders[0], "supports", return_value=True), \
             patch.object(
                 dm.downloaders[0],
                 "download_audio",
                 side_effect=AudioProcessingError("HTTP Error 403: Forbidden"),
             ), \
             patch.object(dm.downloaders[1], "supports", return_value=True), \
             patch.object(
                 dm.downloaders[1],
                 "download_audio",
                 side_effect=AudioProcessingError("bot check"),
             ), \
             patch.object(dm.downloaders[2], "supports", return_value=True), \
             patch.object(
                 dm.downloaders[2],
                 "download_audio",
                 side_effect=AudioProcessingError("Cobalt connection refused"),
             ):
            with pytest.raises(AudioProcessingError, match="403") as exc:
                dm.download_audio("https://youtube.com/watch?v=abc")
            assert "Cobalt connection refused" in str(exc.value)

    def test_raises_when_no_downloader_matches(self):
        dm = DownloadManager()
        with patch.object(dm.downloaders[0], "supports", return_value=False), \
             patch.object(dm.downloaders[1], "supports", return_value=False), \
             patch.object(dm.downloaders[2], "supports", return_value=False):
            from summarizer.exceptions import UnsupportedSourceError
            with pytest.raises(UnsupportedSourceError, match="No downloader available"):
                dm.download_video("http://example.com/video")


class TestYtdlpDownloaderVideo:
    def test_supports_youtube_and_social(self):
        dl = YtdlpDownloader()
        assert dl.supports("https://www.youtube.com/watch?v=abc")
        assert dl.supports("https://youtu.be/abc")
        assert dl.supports("https://instagram.com/reel/123")
        assert not dl.supports("")

    def test_youtube_uses_default_clients_and_js_challenge(self):
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            f.write(b"fake video")
            fake_path = f.name
        try:
            dl = YtdlpDownloader()
            with patch("summarizer.downloaders.ytdlp._load_ytdlp") as mock_load, \
                 patch("summarizer.downloaders.ytdlp._find_produced_files", return_value=[fake_path]):
                mock_ydl_class = MagicMock()
                mock_ydl_instance = mock_ydl_class.return_value
                mock_ydl_instance.__enter__ = MagicMock(return_value=mock_ydl_instance)
                mock_ydl_instance.__exit__ = MagicMock(return_value=False)
                mock_load.return_value.YoutubeDL = mock_ydl_class
                result = dl.download_video("https://www.youtube.com/watch?v=abc")
                assert result == fake_path
                opts = mock_ydl_class.call_args[0][0]
                assert "extractor_args" not in opts
                assert opts["check_formats"] == "selected"
                assert opts["socket_timeout"] == 20
                assert "ejs:github" in opts["remote_components"]
                assert "js_runtimes" in opts
        finally:
            os.remove(fake_path)

    def test_youtube_uses_configured_proxy(self, monkeypatch):
        monkeypatch.setenv("PROXY_USERNAME", "user")
        monkeypatch.setenv("PROXY_PASSWORD", "pass")
        monkeypatch.setenv("PROXY_HOST", "proxy.example.com")
        monkeypatch.setenv("PROXY_PORT", "8080")

        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            f.write(b"fake video")
            fake_path = f.name
        try:
            dl = YtdlpDownloader()
            with patch("summarizer.downloaders.ytdlp._load_ytdlp") as mock_load, \
                 patch("summarizer.downloaders.ytdlp._find_produced_files", return_value=[fake_path]):
                mock_ydl_class = MagicMock()
                mock_ydl_instance = mock_ydl_class.return_value
                mock_ydl_instance.__enter__ = MagicMock(return_value=mock_ydl_instance)
                mock_ydl_instance.__exit__ = MagicMock(return_value=False)
                mock_load.return_value.YoutubeDL = mock_ydl_class
                result = dl.download_video(
                    "https://www.youtube.com/watch?v=abc",
                    use_proxy=True,
                )
                assert result == fake_path
                opts = mock_ydl_class.call_args[0][0]
                assert opts["proxy"] == "http://user:pass@proxy.example.com:8080"
        finally:
            os.remove(fake_path)

    def test_ytdlp_honors_no_proxy(self, monkeypatch):
        monkeypatch.setenv("PROXY_URL", "http://proxy.example.com:8080")
        monkeypatch.setenv("NO_PROXY", ".internal.example")
        opts = {}

        _apply_common_options(
            opts,
            "https://media.internal.example/video",
            use_proxy=True,
            verbose=False,
        )

        assert "proxy" not in opts

    def test_instagram_does_not_force_youtube_clients(self):
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            f.write(b"fake video")
            fake_path = f.name
        try:
            dl = YtdlpDownloader()
            with patch("summarizer.downloaders.ytdlp._load_ytdlp") as mock_load, \
                 patch("summarizer.downloaders.ytdlp._find_produced_files", return_value=[fake_path]):
                mock_ydl_class = MagicMock()
                mock_ydl_instance = mock_ydl_class.return_value
                mock_ydl_instance.__enter__ = MagicMock(return_value=mock_ydl_instance)
                mock_ydl_instance.__exit__ = MagicMock(return_value=False)
                mock_load.return_value.YoutubeDL = mock_ydl_class
                dl.download_video("https://instagram.com/reel/123")
                opts = mock_ydl_class.call_args[0][0]
                assert "extractor_args" not in opts
        finally:
            os.remove(fake_path)

    def test_downloads_video_without_audio_extraction(self):
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            f.write(b"fake video")
            fake_path = f.name
        try:
            dl = YtdlpDownloader()
            with patch("summarizer.downloaders.ytdlp._load_ytdlp") as mock_load, \
                 patch("summarizer.downloaders.ytdlp._find_produced_files", return_value=[fake_path]):
                mock_ydl_class = MagicMock()
                mock_ydl_instance = mock_ydl_class.return_value
                mock_ydl_instance.__enter__ = MagicMock(return_value=mock_ydl_instance)
                mock_ydl_instance.__exit__ = MagicMock(return_value=False)
                mock_load.return_value.YoutubeDL = mock_ydl_class
                result = dl.download_video("https://instagram.com/reel/123")
                assert result == fake_path
                # Verify format was set to video, not audio
                call_args = mock_ydl_class.call_args
                assert call_args[0][0]["format"] == "bestvideo*+bestaudio/best"
        finally:
            os.remove(fake_path)


class TestCobaltDownloaderVideo:
    def test_requests_video_not_audio(self):
        dl = CobaltDownloader("http://localhost:9000")
        with patch.object(dl, "_resolve_download_url", return_value="http://cdn.example.com/video.mp4"), \
             patch("requests.get") as mock_get:
            resp = MagicMock()
            resp.iter_content = lambda **kwargs: [b"fake chunk"]
            resp.raise_for_status = lambda: None
            resp.status_code = 200
            mock_get.return_value.__enter__ = MagicMock(return_value=resp)
            mock_get.return_value.__exit__ = MagicMock(return_value=False)
            tmpdir = os.path.join(os.getcwd(), f"tmp_cobalt_test_{uuid.uuid4().hex}")
            os.makedirs(tmpdir)
            try:
                result = dl.download_video("https://example.com/video", temp_dir=tmpdir)
                assert os.path.exists(result)
                # Ensure the resolved URL came from the video resolver
                mock_get.assert_called_once_with(
                    "http://cdn.example.com/video.mp4", stream=True, timeout=120
                )
            finally:
                shutil.rmtree(tmpdir, ignore_errors=True)

    def test_resolve_video_payload_uses_auto_mode(self):
        dl = CobaltDownloader("http://localhost:9000")
        with patch("requests.post") as mock_post:
            resp = MagicMock()
            resp.json.return_value = {
                "url": "http://cdn.example.com/video.mp4"
            }
            resp.status_code = 200
            mock_post.return_value = resp
            url = dl._resolve_download_url("https://example.com/video", verbose=False, mode="video")
            assert url == "http://cdn.example.com/video.mp4"
            payload = mock_post.call_args[1]["json"]
            assert payload["downloadMode"] == "auto"
