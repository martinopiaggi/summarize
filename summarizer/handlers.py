"""Video source handlers for different platforms."""
import html
import os
import re
import subprocess
import tempfile
from contextlib import ExitStack
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse
import requests

from .config import parse_speed
from .exceptions import AudioProcessingError, SourceNotFoundError
from .progress import ProgressSpinner, print_status
from .proxy import get_proxies, should_proxy_url


DROPBOX_HOST_SUFFIXES = ("dropbox.com", "dropboxusercontent.com")
GOOGLE_DRIVE_HOST_SUFFIXES = ("drive.google.com", "docs.google.com", "drive.usercontent.google.com")


def is_dropbox_url(url: str) -> bool:
    host = urlparse(url or "").netloc.lower()
    return any(host == suffix or host.endswith(f".{suffix}") for suffix in DROPBOX_HOST_SUFFIXES)


def normalize_dropbox_url(url: str) -> str:
    if not is_dropbox_url(url):
        return url

    parsed = urlparse(url)
    if parsed.netloc.lower().endswith("dropboxusercontent.com"):
        return url

    query = dict(parse_qsl(parsed.query, keep_blank_values=True))
    query.pop("raw", None)
    query["dl"] = "1"
    return urlunparse(parsed._replace(query=urlencode(query, doseq=True)))


def is_google_drive_url(url: str) -> bool:
    host = urlparse(url or "").netloc.lower()
    return any(host == suffix or host.endswith(f".{suffix}") for suffix in GOOGLE_DRIVE_HOST_SUFFIXES)


def shared_link_type(url: str) -> Optional[str]:
    if is_google_drive_url(url):
        return "Google Drive Video Link"
    if is_dropbox_url(url):
        return "Dropbox Video Link"
    return None


def extract_google_drive_file_id(url: str) -> Optional[str]:
    if not is_google_drive_url(url):
        return None

    parsed = urlparse(url)
    query = dict(parse_qsl(parsed.query, keep_blank_values=True))
    file_id = query.get("id")
    if file_id:
        return file_id

    match = re.search(r"/file/d/([^/]+)", parsed.path)
    if match:
        return match.group(1)

    return None


def build_google_drive_download_url(file_id: str, extra_query: Optional[dict] = None) -> str:
    query = {"export": "download", "id": file_id}
    if extra_query:
        query.update(extra_query)
    return f"https://drive.google.com/uc?{urlencode(query, doseq=True)}"


def extract_google_drive_confirm_url(response: requests.Response, file_id: str) -> Optional[str]:
    cookie_token = None
    for name, value in response.cookies.items():
        if name.startswith("download_warning"):
            cookie_token = value
            break
    if cookie_token:
        return build_google_drive_download_url(file_id, {"confirm": cookie_token})

    content_type = response.headers.get("Content-Type", "")
    if "html" not in content_type.lower():
        return None

    body = response.text
    action_match = re.search(r'action="([^"]+)"', body)
    if action_match:
        action_url = html.unescape(action_match.group(1))
        hidden_fields = {
            name: value
            for name, value in re.findall(r'type="hidden"\s+name="([^"]+)"\s+value="([^"]*)"', body)
        }
        if hidden_fields:
            parsed_action = urlparse(urljoin("https://drive.google.com", action_url))
            action_query = dict(parse_qsl(parsed_action.query, keep_blank_values=True))
            action_query.update(hidden_fields)
            return urlunparse(parsed_action._replace(query=urlencode(action_query, doseq=True)))
        return urljoin("https://drive.google.com", action_url)

    href_match = re.search(r'href="([^"]*confirm=[^"]+)"', body)
    if href_match:
        return urljoin("https://drive.google.com", html.unescape(href_match.group(1)))

    return None


class AudioConversionError(AudioProcessingError):
    """Local FFmpeg failure that downloading the source again cannot fix."""


def audio_tempo_filter(playback_speed: float) -> str:
    remaining = parse_speed(playback_speed)
    # Keep every atempo stage in FFmpeg's 0.5–2.0 range.
    stages = []
    while remaining > 2.0:
        stages.append("atempo=2")
        remaining /= 2.0
    while remaining < 0.5:
        stages.append("atempo=0.5")
        remaining *= 2.0
    if abs(remaining - 1.0) > 1e-9:
        stages.append(f"atempo={remaining:g}")
    return ",".join(stages)


def _is_local_conversion_error(detail: str, output_path: str) -> bool:
    # A readable prefix doesn't rule out corrupt packets later in the download.
    # Only explicit resource, output or FFmpeg installation errors stop fallback.
    detail = detail.lower()
    output = str(output_path).lower()
    return any(message in detail for message in (
        "no space left on device", "disk quota exceeded", "read-only file system",
        "permission denied", "too many open files", "cannot allocate memory",
        f"{output}: no such file or directory", f"{output}: is a directory",
        "unknown encoder", "encoder not found", "automatic encoder selection failed",
        "no such filter", "filter not found",
    ))


def process_audio_file(
    input_path: str, output_path: str, playback_speed: float = 1.0
) -> None:
    tempo = audio_tempo_filter(playback_speed)
    # Without -xerror, FFmpeg can return success with a truncated audio track.
    command = ["ffmpeg", "-v", "error", "-xerror", "-y", "-i", input_path, "-vn"]
    if tempo:
        command.extend(["-filter:a", tempo])
    command.extend([
        '-ar', '8000',
        '-ac', '1',
        '-b:a', '16k',
        output_path
    ])
    try:
        subprocess.run(command, check=True, capture_output=True)
    except subprocess.CalledProcessError as e:
        detail = e.stderr.decode(errors="replace") if e.stderr else str(e)
        error_type = (
            AudioConversionError if _is_local_conversion_error(detail, output_path) else AudioProcessingError
        )
        raise error_type(f"Failed to process audio: {detail}") from e
    except OSError as e:
        raise AudioConversionError(f"Could not run FFmpeg: {e}") from e


def download_shared_video(
    source_type: str, url: str, *, use_proxy: bool = False, verbose: bool = False,
    temp_dir: Optional[str] = None,
) -> str:
    file_id = None
    if source_type == "Google Drive Video Link":
        provider = "Google Drive"
        file_id = extract_google_drive_file_id(url)
        if not file_id:
            raise SourceNotFoundError("Could not extract a Google Drive file ID from the shared link")
        download_url = build_google_drive_download_url(file_id)
    elif source_type == "Dropbox Video Link" and is_dropbox_url(url):
        provider = "Dropbox"
        download_url = normalize_dropbox_url(url)
    else:
        raise SourceNotFoundError(f"Invalid shared link for {source_type}")

    proxies = get_proxies(True) if should_proxy_url(download_url, use_proxy) else None
    options = {"stream": True, "timeout": 120, "proxies": proxies}
    output = tempfile.NamedTemporaryFile(dir=temp_dir, suffix=".mp4", delete=False)
    try:
        with output, ProgressSpinner(f"Downloading {provider} video", verbose), ExitStack() as stack:
            session = stack.enter_context(requests.Session())
            response = stack.enter_context(session.get(download_url, **options))
            response.raise_for_status()
            confirm_url = extract_google_drive_confirm_url(response, file_id) if file_id else None
            if confirm_url:
                response.close()
                response = stack.enter_context(session.get(confirm_url, **options))
                response.raise_for_status()
            for chunk in response.iter_content(chunk_size=256 * 1024):
                if chunk:
                    output.write(chunk)
        print_status(f"{provider} video downloaded", "SUCCESS", verbose)
        return output.name
    except Exception as exc:
        Path(output.name).unlink(missing_ok=True)
        raise AudioProcessingError(f"Failed to download {provider} file: {exc}") from exc


def prepare_file_audio(
    source_type: str, source: str, temp_dir: str, speed: float, use_proxy: bool, verbose: bool
) -> str:
    if source_type == "Google Drive Video Link" and not is_google_drive_url(source):
        if urlparse(source).scheme in {"http", "https"}:
            raise SourceNotFoundError("Invalid Google Drive share link")
        try:
            from google.colab import drive
        except ImportError as exc:
            raise SourceNotFoundError("Google Drive paths require Google Colab or a share link") from exc

        drive.mount("/content/drive")
        if not source.startswith("/content/drive"):
            source = f"/content/drive/MyDrive/{source}"
    elif source_type != "Local File":
        source = download_shared_video(
            source_type, source, temp_dir=temp_dir, use_proxy=use_proxy, verbose=verbose
        )

    if not os.path.isfile(source):
        raise SourceNotFoundError(f"File not found: {source}")
    audio_path = os.path.join(temp_dir, "audio.mp3")
    process_audio_file(source, audio_path, playback_speed=speed)
    return audio_path
