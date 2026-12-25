"""YouTube audio downloader."""

import os
import re
import tempfile
import uuid
from typing import Optional
from ..exceptions import AudioProcessingError
from ..progress import ProgressSpinner, print_status
from ..proxy import get_proxies
from .base import BaseDownloader


YOUTUBE_URL_REGEX = re.compile(
    r"(?:https?:\/\/)?(?:www\.)?(?:youtube\.com\/|youtu\.be\/)",
    re.IGNORECASE,
)


def is_youtube_url(url: str) -> bool:
    return bool(YOUTUBE_URL_REGEX.search(url or ""))


def download_youtube_audio(
    url: str,
    verbose: bool = False,
    temp_dir: Optional[str] = None,
    audio_speed: float = 1.0,
    use_proxy: bool = False,
) -> str:
    """
    Download YouTube video audio.

    Args:
        url: YouTube video URL
        verbose: Enable verbose output
        temp_dir: Optional temp directory to use

    Returns:
        Path to the processed audio file
    """
    return YouTubeDownloader().download_audio(
        url,
        temp_dir=temp_dir,
        verbose=verbose,
        audio_speed=audio_speed,
        use_proxy=use_proxy,
    )


class YouTubeDownloader(BaseDownloader):
    """Downloader for YouTube URLs."""

    def supports(self, url: str) -> bool:
        return is_youtube_url(url)

    def fetch_audio(
        self,
        url: str,
        temp_dir: Optional[str] = None,
        verbose: bool = False,
        use_proxy: bool = False,
    ) -> str:
        try:
            import pytubefix as pytube
        except ImportError:
            raise AudioProcessingError("pytubefix package not installed")

        temp_root = temp_dir or tempfile.gettempdir()
        temp_name = f"yt_audio_{uuid.uuid4().hex}.mp4"
        temp_path = os.path.join(temp_root, temp_name)
        try:
            with ProgressSpinner("Downloading YouTube audio", verbose):
                proxies = get_proxies(use_proxy)
                if proxies:
                    print_status("Using HTTP proxy for YouTube audio", "INFO", verbose)

                yt = pytube.YouTube(url, proxies=proxies)
                stream = yt.streams.get_audio_only()
                stream.download(output_path=temp_root, filename=temp_name)
        except Exception as e:
            if os.path.exists(temp_path):
                os.remove(temp_path)
            raise AudioProcessingError(f"Failed to download YouTube audio: {e}") from e
        print_status("Audio download completed", "SUCCESS", verbose)
        return temp_path

    def download_video(
        self,
        url: str,
        temp_dir: Optional[str] = None,
        verbose: bool = False,
        use_proxy: bool = False,
    ) -> str:
        """Download full YouTube video (progressive stream with audio+video)."""
        try:
            import pytubefix as pytube
        except ImportError:
            raise AudioProcessingError("pytubefix package not installed")

        temp_root = temp_dir or tempfile.gettempdir()
        temp_name = f"yt_video_{uuid.uuid4().hex}"
        temp_path = os.path.join(temp_root, f"{temp_name}.mp4")

        spinner = ProgressSpinner("Downloading YouTube video", verbose)
        try:
            spinner.start()

            proxies = get_proxies(use_proxy)
            if proxies:
                print_status("Using HTTP proxy for YouTube video", "INFO", verbose)

            yt = pytube.YouTube(url, proxies=proxies)
            # Prefer progressive MP4 streams (muxed audio+video)
            stream = (
                yt.streams.filter(progressive=True, file_extension="mp4")
                .order_by("resolution")
                .desc()
                .first()
            )
            if not stream:
                # Fallback to any progressive stream
                stream = (
                    yt.streams.filter(progressive=True)
                    .order_by("resolution")
                    .desc()
                    .first()
                )
            if not stream:
                raise AudioProcessingError(
                    "No progressive stream available for this YouTube video"
                )

            stream.download(output_path=temp_root, filename=f"{temp_name}.mp4")
            spinner.stop()
            print_status("YouTube video download completed", "SUCCESS", verbose)
            return temp_path
        except Exception as e:
            spinner.stop()
            if os.path.exists(temp_path):
                os.remove(temp_path)
            raise AudioProcessingError(f"Failed to download YouTube video: {str(e)}")
