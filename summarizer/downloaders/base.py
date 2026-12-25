"""Downloader base types."""

from pathlib import Path
from typing import Optional

from ..config import parse_speed
from ..handlers import process_audio_file
from ..progress import ProgressSpinner, print_status


class BaseDownloader:
    """Base class for URL downloaders."""

    def supports(self, url: str) -> bool:
        raise NotImplementedError

    def fetch_audio(
        self,
        url: str,
        temp_dir: Optional[str] = None,
        verbose: bool = False,
        use_proxy: bool = False,
    ) -> str:
        """Download audio without converting it. Returns path to the raw file."""
        raise NotImplementedError

    def download_audio(
        self,
        url: str,
        temp_dir: Optional[str] = None,
        verbose: bool = False,
        audio_speed: float = 1.0,
        use_proxy: bool = False,
    ) -> str:
        """Fetch audio and convert it for transcription. Returns path to the MP3."""
        parse_speed(audio_speed)  # reject bad settings before downloading
        raw_path = Path(
            self.fetch_audio(url, temp_dir=temp_dir, verbose=verbose, use_proxy=use_proxy)
        )
        processed_path = raw_path.with_name(f"{raw_path.stem}_processed.mp3")
        try:
            with ProgressSpinner("Processing audio file", verbose):
                process_audio_file(str(raw_path), str(processed_path), playback_speed=audio_speed)
        except Exception:
            processed_path.unlink(missing_ok=True)
            raise
        finally:
            raw_path.unlink(missing_ok=True)
        print_status("Audio processing completed", "SUCCESS", verbose)
        return str(processed_path)

    def download_video(
        self,
        url: str,
        temp_dir: Optional[str] = None,
        verbose: bool = False,
        use_proxy: bool = False,
    ) -> str:
        """Download full video (audio + video muxed). Returns path to video file."""
        raise NotImplementedError
