"""Downloader manager that picks the right backend."""

import os
from typing import Callable, Optional

from ..config import DEFAULT_CONFIG
from ..exceptions import AudioProcessingError, UnsupportedSourceError
from ..handlers import AudioConversionError
from ..progress import print_status
from .base import BaseDownloader
from .cobalt import CobaltDownloader
from .youtube import YouTubeDownloader
from .ytdlp import YtdlpDownloader


def resolve_cobalt_url(configured: Optional[str] = None) -> str:
    """Prefer an explicit URL over COBALT_BASE_URL.

    The stock localhost URL counts as unset: runtime configs and the starter file
    always contain it, and inside Compose it must not hide the Cobalt service.
    """
    default = DEFAULT_CONFIG["cobalt_base_url"]
    if configured and configured.rstrip("/") != default:
        return configured
    return os.getenv("COBALT_BASE_URL") or default


class DownloadManager:
    """Select and run the appropriate downloader for a URL."""

    def __init__(self, cobalt_base_url: Optional[str] = None):
        self.cobalt_base_url = resolve_cobalt_url(cobalt_base_url)
        self.downloaders = [
            YtdlpDownloader(),
            YouTubeDownloader(),
            CobaltDownloader(self.cobalt_base_url),
        ]

    def download_audio(
        self,
        url: str,
        temp_dir: Optional[str] = None,
        verbose: bool = False,
        audio_speed: float = 1.0,
        use_proxy: bool = False,
    ) -> str:
        def fetch(downloader):
            return downloader.download_audio(
                url, temp_dir=temp_dir, verbose=verbose, audio_speed=audio_speed, use_proxy=use_proxy
            )

        return self._download(url, verbose, fetch)

    def download_video(
        self,
        url: str,
        temp_dir: Optional[str] = None,
        verbose: bool = False,
        use_proxy: bool = False,
    ) -> str:
        def fetch(downloader):
            return downloader.download_video(
                url, temp_dir=temp_dir, verbose=verbose, use_proxy=use_proxy
            )

        return self._download(url, verbose, fetch)

    def _download(self, url: str, verbose: bool, fetch: Callable[[BaseDownloader], str]) -> str:
        errors = []
        last_error = None
        for downloader in self.downloaders:
            if not downloader.supports(url):
                continue
            name = type(downloader).__name__.removesuffix("Downloader")
            if errors:
                print_status(f"Falling back to {name}", "WARNING", verbose)
            else:
                print_status(f"Trying {name}", "INFO", verbose)
            try:
                path = fetch(downloader)
            except AudioConversionError:
                raise  # the download worked; another backend would hit the same local failure
            except AudioProcessingError as exc:
                last_error = exc
                errors.append(f"{name} failed: {str(exc)[:160]}")
                print_status(errors[-1], "WARNING", verbose)
                continue
            if verbose and os.path.exists(path):
                size_mb = os.path.getsize(path) / (1024 * 1024)
                print_status(f"Download ready: {size_mb:.2f} MB", "INFO", verbose)
            return path

        if errors:
            raise AudioProcessingError(" | ".join(errors)) from last_error
        raise UnsupportedSourceError("No downloader available for the provided URL")
