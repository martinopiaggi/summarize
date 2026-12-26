"""Visual-mode orchestration helpers for direct video-to-model pipeline."""

import base64
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlparse

try:
    import resource
except ImportError:  # Windows
    resource = None

from .config import DEFAULT_CONFIG, parse_speed
from .downloaders import DownloadManager
from .exceptions import (
    AudioProcessingError,
    SourceNotFoundError,
    VideoValidationError,
    VisualModeError,
)
from .handlers import audio_tempo_filter, download_shared_video, shared_link_type
from .openai_video import uses_openai_files
from .progress import ProgressSpinner, print_status

# Hardcoded YouTube hosts for URL passthrough mode.
_YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"}

_MB = 1024 * 1024
# Base64 grows a file by a third; the rest covers the surrounding JSON.
_BASE64_EXPANSION = 1.34
_OPENAI_FILES_MAX_MB = 512
# Size-driven splitting stops here instead of producing useless slivers.
_MIN_SEGMENT_SECONDS = 1.0


def get_visual_profile(config: Dict) -> Dict:
    max_duration = config.get("visual_max_duration_seconds")
    max_size = config.get("visual_max_size_mb")

    profile = {
        "name": "openai-video",
        "max_duration_seconds": 120 if max_duration is None else max_duration,
        "max_file_mb": 100 if max_size is None else max_size,
        "formats": {"mp4", "mpeg", "mov", "webm"},
        "supported_mime_types": {"video/mp4", "video/mpeg", "video/quicktime", "video/webm"},
        "supports_chunking": True,
        "visual_input_mode": config.get("visual_input_mode") or "base64",
    }
    if uses_openai_files(config):
        profile["visual_input_mode"] = "upload"
        profile["formats"] = {"mp4"}
        profile["supported_mime_types"] = {"video/mp4"}
    if profile["visual_input_mode"] not in ("base64", "upload", "url"):
        raise VideoValidationError("visual_input_mode must be base64, upload, or url")
    for field in ("max_file_mb", "max_duration_seconds"):
        value = profile[field]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise VideoValidationError(f"{field} must be a positive number")
    _get_visual_overlap_seconds(config, _get_visual_chunk_seconds(profile, config))
    return profile


def resolve_visual_url(config: Dict, profile: Optional[Dict] = None) -> Optional[str]:
    """
    Return a direct video URL for URL mode, or None to fall back to base64.

    URL mode is only supported for YouTube URLs. Local files fall back to
    base64 mode; non-YouTube remote URLs raise a clear configuration error.
    """
    input_mode = config.get("visual_input_mode") or (profile or {}).get("visual_input_mode") or "base64"
    if input_mode != "url":
        return None

    source_type = config.get("type_of_source", "YouTube Video")
    source = config.get("source_url_or_path", "")

    if source_type == "TXT":
        raise VisualModeError(
            "Visual mode does not support TXT sources because there is no video to send."
        )

    # Local files always use base64 mode
    if source_type == "Local File":
        return None

    # Validate host against hardcoded YouTube hosts
    parsed = urlparse(source)
    host = (parsed.hostname or "").lower()

    matched = any(
        host == yt_host or host.endswith("." + yt_host)
        for yt_host in _YOUTUBE_HOSTS
    )
    if not matched:
        raise VisualModeError(
            "visual-input-mode: url only supports YouTube URLs. "
            "Use base64 mode for other sources."
        )

    # URL passthrough cannot apply speed preprocessing; fall back to download path.
    if audio_tempo_filter(config.get("speed", 1.0)):
        print_status(
            "Non-default speed requires base64 mode; downloading video for preprocessing",
            "INFO",
            config.get("verbose", False),
        )
        return None

    return source


def resolve_video_source(config: Dict) -> Tuple[str, bool]:
    """
    Resolve the source into a local video path and a cleanup flag.

    Returns:
        Tuple of (local_video_path, should_delete)
    """
    source_type = config.get("type_of_source", "YouTube Video")
    source = config.get("source_url_or_path", "")
    verbose = config.get("verbose", False)
    use_proxy = config.get("use_proxy", False)

    if source_type == "Local File":
        if not os.path.exists(source):
            raise SourceNotFoundError(f"Local file not found: {source}")
        return source, False

    if source_type == "TXT":
        raise VisualModeError(
            "Visual mode does not support TXT sources because there is no video to send."
        )

    source_type = shared_link_type(source) or source_type
    if source_type in ("YouTube Video", "Video URL"):
        dm = DownloadManager(config.get("cobalt_base_url"))
        path = dm.download_video(
            source, temp_dir=None, verbose=verbose, use_proxy=use_proxy
        )
        return path, True

    if source_type in ("Google Drive Video Link", "Dropbox Video Link"):
        return download_shared_video(source_type, source, use_proxy=use_proxy, verbose=verbose), True

    raise VisualModeError(f"Visual mode does not support source type: {source_type}")


def probe_video(video_path: str) -> Dict:
    """
    Probe a video file with ffprobe.

    Returns:
        Dict with duration, size_mb, container, codec hints, and the frame rate
        and start offset of the first video stream.
    """
    result = {
        "duration": None,
        "size_mb": None,
        "container": None,
        "video_codec": None,
        "audio_codec": None,
        "fps": None,
        "video_offset": 0.0,
    }

    if not os.path.exists(video_path):
        return result

    result["size_mb"] = os.path.getsize(video_path) / _MB
    result["container"] = os.path.splitext(video_path)[1].lstrip(".").lower()

    try:
        cmd = [
            "ffprobe",
            "-v", "error",
            "-show_entries", "format=duration,start_time",
            "-show_entries",
            "stream=codec_name,codec_type,avg_frame_rate,r_frame_rate,start_time",
            "-of", "json",
            video_path,
        ]
        output = subprocess.run(
            cmd, check=True, capture_output=True, text=True, timeout=30
        ).stdout
        data = json.loads(output or "{}")
    except (
        json.JSONDecodeError,
        subprocess.CalledProcessError,
        FileNotFoundError,
        subprocess.TimeoutExpired,
    ):
        return result

    try:
        result["duration"] = float(data.get("format", {}).get("duration"))
    except (TypeError, ValueError):
        pass

    for stream in data.get("streams", []):
        codec_type = (stream.get("codec_type") or "").lower()
        codec_name = (stream.get("codec_name") or "").lower()
        if codec_type == "video" and codec_name:
            if result["video_codec"] is None:
                result["fps"] = _stream_fps(stream)
                result["video_offset"] = _start_offset(stream, data.get("format", {}))
            result["video_codec"] = codec_name
        elif codec_type == "audio" and codec_name:
            result["audio_codec"] = codec_name

    return result


def _stream_fps(stream: Dict) -> Optional[Fraction]:
    """Return a fixed cadence for frame alignment, or None for variable-rate video."""
    rates = []
    for key in ("r_frame_rate", "avg_frame_rate"):
        try:
            rate = Fraction(stream.get(key))
        except (TypeError, ValueError, ZeroDivisionError):
            continue
        if rate > 0:
            rates.append(rate)
    if len(rates) == 2 and abs(rates[0] / rates[1] - 1) > Fraction(1, 100):
        # The average is neither a frame grid for seeking nor a safe resampling rate.
        return None
    return rates[0] if rates else None


def _start_offset(stream: Dict, container: Dict) -> float:
    """Seconds between the container start, which FFmpeg seeks from, and its first frame."""
    try:
        return max(0.0, float(stream["start_time"]) - float(container["start_time"]))
    except (KeyError, TypeError, ValueError):
        return 0.0


def _media_info(video_path: str, config: Dict) -> Dict:
    """Probe a file once per job, probing again if the file at that path changes."""
    try:
        stat = os.stat(video_path)
    except OSError:
        return probe_video(video_path)
    version = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
    probes = config.setdefault("_visual_probes", {})
    if video_path not in probes or probes[video_path][0] != version:
        probes[video_path] = (version, probe_video(video_path))
    return probes[video_path][1]


def _container_to_mime_type(container: str) -> str:
    """Map a file extension to a video MIME type."""
    mapping = {
        "mp4": "video/mp4",
        "mpeg": "video/mpeg",
        "mpg": "video/mpeg",
        "mov": "video/quicktime",
        "qt": "video/quicktime",
        "webm": "video/webm",
        "avi": "video/x-msvideo",
        "mkv": "video/x-matroska",
    }
    return mapping.get(container.lower(), f"video/{container.lower()}")


def _format_set_contains(container: str, supported_formats) -> bool:
    """Check whether a container extension or its MIME type is in supported_formats."""
    if not supported_formats:
        return True
    container_mime = _container_to_mime_type(container)
    return container in supported_formats or container_mime in supported_formats


def _format_set_contains_mp4(supported_formats) -> bool:
    """Check whether supported_formats includes MP4 (by extension or MIME type)."""
    return "mp4" in supported_formats or "video/mp4" in supported_formats


def _max_duration(profile: Dict, config: Dict) -> Optional[float]:
    return config.get("visual_max_duration_seconds") or profile.get("max_duration_seconds")


def _payload_usage(size_bytes: float, profile: Dict, config: Dict) -> Tuple[float, Optional[float]]:
    """Return (transport size, limit) in MB; only uploads send the raw file bytes."""
    size_mb = size_bytes / _MB
    limit = config.get("visual_max_size_mb") or profile.get("max_file_mb")
    if profile.get("visual_input_mode") == "upload":
        return size_mb, min(limit or _OPENAI_FILES_MAX_MB, _OPENAI_FILES_MAX_MB)
    return size_mb * _BASE64_EXPANSION, limit


def _exceeds_payload(size_mb: Optional[float], profile: Dict, config: Dict) -> bool:
    if size_mb is None:
        return False
    payload_mb, limit = _payload_usage(size_mb * _MB, profile, config)
    return limit is not None and payload_mb > limit


def check_payload_size(size_bytes: float, profile: Dict, config: Dict) -> None:
    """Raise VideoValidationError if a file is too large for the profile's transport."""
    payload_mb, limit = _payload_usage(size_bytes, profile, config)
    if limit is None or payload_mb <= limit:
        return
    expansion = (
        ""
        if profile.get("visual_input_mode") == "upload"
        else f" and its base64 payload is estimated at {payload_mb:.1f} MB"
    )
    raise VideoValidationError(
        f"Video file size is {size_bytes / _MB:.1f} MB{expansion}, "
        f"but {profile['name']} visual mode has a {limit} MB limit. "
        "Try a lower visual-chunk-seconds value, enable visual-compression: auto, "
        "or use a lower-resolution source."
    )


def validate_video_limits(video_path: str, profile: Dict, config: Dict) -> None:
    """Enforce provider video limits; raise VideoValidationError on violation."""
    probe = _media_info(video_path, config)
    duration = probe.get("duration")
    size_mb = probe.get("size_mb")

    # Allow config overrides even though CLI only exposes --visual for MVP
    max_duration = _max_duration(profile, config)

    if max_duration is not None:
        if duration is None:
            raise VideoValidationError(
                f"Could not determine video duration, but {profile['name']} visual mode "
                f"requires a {max_duration}s limit. "
                "Ensure ffprobe is available, or run audio-only mode."
            )
        if duration > max_duration:
            raise VideoValidationError(
                f"Video duration is {duration:.10g}s, but {profile['name']} visual mode "
                f"is configured for a {max_duration}s limit. "
                "Use a shorter clip or run audio-only mode."
            )

    if size_mb is not None:
        check_payload_size(size_mb * _MB, profile, config)

    # Format check (supported_mime_types takes precedence over legacy formats)
    container = probe.get("container", "")
    supported_formats = profile.get("supported_mime_types") or profile.get("formats", set())
    if supported_formats and container:
        if not _format_set_contains(container, supported_formats):
            # Build human-readable list from MIME types if present
            display_formats = sorted(
                f if not f.startswith("video/") else f.replace("video/", "")
                for f in supported_formats
            )
            raise VideoValidationError(
                f"Video container '{container}' is not supported by {profile['name']}. "
                f"Supported formats: {', '.join(display_formats)}."
            )


def format_visual_timestamp(seconds: float) -> str:
    """Format seconds as HH:MM:SS for visual segment labels."""
    total_seconds = max(0, int(seconds))
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _get_visual_chunk_seconds(profile: Dict, config: Dict) -> float:
    raw_value = config.get("visual_chunk_seconds", "auto")
    if raw_value in (None, "", "auto"):
        raw_value = profile.get("max_duration_seconds")

    try:
        chunk_seconds = float(raw_value)
    except (TypeError, ValueError):
        raise VideoValidationError(
            "visual_chunk_seconds must be a positive number or 'auto'"
        )

    if not math.isfinite(chunk_seconds) or chunk_seconds <= 0:
        raise VideoValidationError("visual_chunk_seconds must be greater than 0")

    provider_limit = profile.get("max_duration_seconds")
    if provider_limit is not None:
        chunk_seconds = min(chunk_seconds, float(provider_limit))
    return chunk_seconds


def _get_visual_overlap_seconds(config: Dict, chunk_seconds: float) -> float:
    raw_value = config.get("visual_chunk_overlap_seconds", 0)
    try:
        overlap_seconds = float(raw_value or 0)
    except (TypeError, ValueError):
        raise VideoValidationError("visual_chunk_overlap_seconds must be a number")

    if not math.isfinite(overlap_seconds) or overlap_seconds < 0:
        raise VideoValidationError("visual_chunk_overlap_seconds cannot be negative")
    if overlap_seconds >= chunk_seconds:
        raise VideoValidationError(
            "visual_chunk_overlap_seconds must be smaller than visual_chunk_seconds"
        )
    return overlap_seconds


def _build_speed_filters(speed: float) -> List[str]:
    tempo = audio_tempo_filter(speed)
    return [f"setpts=PTS/{speed:g}", tempo] if tempo else []


def _append_audio_encode_options(
    cmd: List[str], has_audio: bool, *, bitrate: Optional[str] = None
) -> None:
    """Append ffmpeg audio output options, using -an when the input has no audio."""
    if has_audio:
        cmd.extend(["-c:a", "aac"])
        if bitrate:
            cmd.extend(["-b:a", bitrate])
    else:
        cmd.append("-an")


def _deferred_speed(video_path: str, config: Dict) -> float:
    """Return the speed normalize_video left for the splitter to apply, or 1."""
    path, speed = config.get("_visual_deferred_speed") or (None, 1.0)
    return speed if path == video_path else 1.0


def _frame_boundary(target: float, video_path: str, config: Dict) -> float:
    """Return the last frame boundary at or before target, or target if unknown."""
    probe = _media_info(video_path, config)
    fps = probe.get("fps")
    if not fps:
        return target
    offset = (probe.get("video_offset") or 0.0) / _deferred_speed(video_path, config)
    frame = math.floor((target - offset) * fps + 1e-6)
    # Round down so the frame starting here is kept by the next segment's seek.
    # Whole milliseconds are exact in every container, including WebM.
    return math.floor((offset + float(frame / fps)) * 1000 + 1e-3) / 1000


def _plan_segments(
    video_path: str,
    config: Dict,
    start: float,
    stop: float,
    chunk_seconds: float,
    overlap_seconds: float,
) -> List[Dict]:
    """Plan frame-aligned segments covering start to stop on the processed timeline."""
    speed = parse_speed(config.get("speed", 1.0))
    segments = []
    while start < stop:
        if len(segments) >= 10000:
            raise VideoValidationError("Too many video segments. Increase chunk size or reduce overlap.")
        end = stop
        if stop - start > chunk_seconds:
            # Avoid a sliver that costs a request and may hold no video frame.
            target = min(start + chunk_seconds, stop - _MIN_SEGMENT_SECONDS)
            end = _frame_boundary(target, video_path, config)
            if end - overlap_seconds <= start:
                end = start + chunk_seconds
        # Cuts use processed time; labels use the original source time.
        source_start, source_end = start * speed, end * speed
        segments.append(
            {
                "start": start,
                "end": end,
                "duration": end - start,
                "source_start": source_start,
                "source_end": source_end,
                "timestamp": format_visual_timestamp(source_start),
                "end_timestamp": format_visual_timestamp(source_end),
            }
        )
        if end >= stop:
            break
        start = end - overlap_seconds
    return segments


def _number_segments(segments: List[Dict]) -> List[Dict]:
    return [
        {**segment, "index": index, "total": len(segments)}
        for index, segment in enumerate(segments, 1)
    ]


def build_visual_segments(video_path: str, profile: Dict, config: Dict) -> List[Dict]:
    """
    Build timestamped visual segments for a provider duration window.

    ``start``, ``end`` and ``duration`` are on the processed timeline.
    ``source_start``, ``source_end`` and the timestamps refer to the original video.
    """
    probe = _media_info(video_path, config)
    duration = probe.get("duration")
    if duration is None:
        raise VideoValidationError(
            "Could not determine video duration. Ensure ffprobe is available, "
            "or run audio-only mode."
        )

    duration /= _deferred_speed(video_path, config)

    chunk_seconds = _get_visual_chunk_seconds(profile, config)
    overlap_seconds = _get_visual_overlap_seconds(config, chunk_seconds)
    # split_video_segments has no profile argument but must enforce its limits.
    config["_visual_profile"] = profile
    return _number_segments(
        _plan_segments(video_path, config, 0.0, duration, chunk_seconds, overlap_seconds)
    )


class _TempLimitExceeded(VideoValidationError):
    def __init__(self):
        super().__init__("Prepared video reached visual-max-temp-mb. Increase the limit or use compression.")


def _temp_budget(config: Dict) -> int:
    return int(config.get("visual_max_temp_mb", DEFAULT_CONFIG["visual_max_temp_mb"]) * _MB)


# Set the limit in a fresh interpreter, not in the threaded parent or a preexec_fn.
# exec keeps FFmpeg under subprocess.run's timeout and cancellation handling.
_LIMITED_EXEC = """
import os, resource, signal, sys
limit = int(sys.argv[1])
resource.setrlimit(resource.RLIMIT_FSIZE, (limit, limit))
# Report EFBIG to the writer rather than triggering a core dump at the cap.
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
os.execvp(sys.argv[2], sys.argv[2:])
"""


def _pipe_ffmpeg(cmd: List[str], output_path: str, remaining: int, timeout: int) -> None:
    """Without file limits, stream a non-seekable MP4 through a bounded writer."""
    read_fd, write_fd = os.pipe()

    def copy_output() -> None:
        left = remaining
        with os.fdopen(read_fd, "rb") as reader, open(output_path, "wb") as output:
            while block := reader.read(min(_MB, left + 1)):
                if len(block) > left:
                    raise _TempLimitExceeded()
                output.write(block)
                left -= len(block)

    with ThreadPoolExecutor(max_workers=1) as pool:
        copy = pool.submit(copy_output)
        try:
            with os.fdopen(write_fd, "wb") as writer:
                # One-second fragments with timing indexes preserve AAC timing
                # without seeking back to write a faststart header.
                subprocess.run(
                    [*cmd, "-movflags", "frag_keyframe+delay_moov+dash",
                     "-frag_duration", "1000000", "-f", "mp4", "pipe:1"],
                    stdout=writer, stderr=subprocess.PIPE, check=True, timeout=timeout,
                )
        finally:
            # Surface the limit error even when FFmpeg sees a broken pipe.
            copy.result()


def _bounded_ffmpeg(cmd: List[str], output_path: str, remaining: int, timeout: int) -> None:
    if remaining <= 0:
        raise _TempLimitExceeded()
    if resource is None or not hasattr(resource, "RLIMIT_FSIZE") or not hasattr(signal, "SIGXFSZ"):
        return _pipe_ffmpeg(cmd, output_path, remaining, timeout)

    soft, _ = resource.getrlimit(resource.RLIMIT_FSIZE)
    if soft != resource.RLIM_INFINITY:
        remaining = min(remaining, soft)
    launcher = [sys.executable, "-I", "-S", "-c", _LIMITED_EXEC, str(remaining)]
    result = subprocess.run([*launcher, *cmd, output_path], capture_output=True, timeout=timeout)
    # A partial final write can reach the limit without a failing exit status.
    if result.returncode == -signal.SIGXFSZ or (
        os.path.isfile(output_path) and os.path.getsize(output_path) >= remaining
    ):
        raise _TempLimitExceeded()
    result.check_returncode()


def _run_ffmpeg(
    cmd: List[str],
    output_path: str,
    *,
    remaining: int,
    label: str,
    done: str,
    failure: str,
    timeout: int,
    verbose: bool,
) -> str:
    """Run an FFmpeg command with a spinner, removing partial output on failure."""
    spinner = ProgressSpinner(label, verbose)
    try:
        spinner.start()
        _bounded_ffmpeg(cmd, output_path, remaining, timeout)
    except BaseException as exc:
        spinner.stop()
        _remove_file(output_path)
        if isinstance(exc, (subprocess.CalledProcessError, subprocess.TimeoutExpired)):
            raise AudioProcessingError(f"{failure}: {exc}")
        raise
    spinner.stop()
    print_status(done, "SUCCESS", verbose)
    return output_path


def _remove_file(path: str) -> None:
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


def _ffmpeg_seconds(seconds: float) -> str:
    text = f"{seconds:.6f}"
    return text[:-3] if text.endswith("000") else text


def _compressed_video_options(filters: List[str]) -> List[str]:
    return [
        "-vf", ",".join([*filters, "scale='min(854,iw)':-2"]),
        "-r", "24",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "30",
    ]


def _encode_segment(
    video_path: str, segment: Dict, position: str, speed: float, compress: bool, config: Dict,
    remaining: int,
) -> str:
    """Encode one segment, applying any deferred speed change in the same pass."""
    probe = _media_info(video_path, config)
    fps = probe.get("fps")
    duration = segment["duration"]
    if fps:
        # FFmpeg measures -t from the first kept frame, not the seek point. Stop just
        # short of the boundary so rounding cannot admit the next segment's frame.
        duration -= min(0.002, float(1 / (4 * fps)))
    time_range = f"{segment.get('timestamp', '')}-{segment.get('end_timestamp', '')}"
    cmd = [
        "ffmpeg", "-y",
        "-ss", _ffmpeg_seconds(segment["start"] * speed),
        "-i", video_path,
        "-t", _ffmpeg_seconds(duration),
        "-map", "0:v:0",
        "-map", "0:a?",
    ]
    filters = []
    audio_filters = []
    if speed != 1:
        video_filter, audio_filter = _build_speed_filters(speed)
        filters.append(video_filter)
        audio_filters.append(audio_filter)
        if fps:
            filters.append(f"fps={fps}")
        elif not compress:
            # Keep scaled timestamps on a fine grid. Write packets in display order
            # and scale their durations too, so MP4 holds the last sparse frame.
            cmd.extend([
                "-fps_mode", "passthrough", "-enc_time_base:v", "1:90000",
                "-bf", "0", "-bsf:v", f"setts=duration=DURATION/{speed:g}",
            ])
    if probe.get("audio_codec"):
        # Audio can start just after the seek point, which would push -t past the end.
        audio_filters.append(f"atrim=end={_ffmpeg_seconds(duration)}")
        cmd.extend(["-filter:a", ",".join(audio_filters)])
    if compress:
        cmd.extend(_compressed_video_options(filters))
    else:
        if filters:
            cmd.extend(["-filter:v", ",".join(filters)])
        cmd.extend(["-c:v", "libx264", "-preset", "veryfast", "-crf", "28"])
    cmd.extend([
        "-c:a", "aac",
        "-b:a", "64k" if compress else "96k",
        "-movflags", "+faststart",
    ])
    return _run_ffmpeg(
        cmd,
        os.path.join(config.get("_visual_work_dir") or tempfile.gettempdir(), f"visual_segment_{uuid.uuid4().hex}.mp4"),
        remaining=remaining,
        label=f"Creating visual segment {position} ({time_range})",
        done=f"Visual segment {position} ({time_range}) ready",
        failure="Failed to split video segment",
        timeout=300,
        verbose=config.get("verbose", False),
    )


def split_video_segments(
    video_path: str,
    segments: List[Dict],
    config: Dict,
) -> List[Dict]:
    """
    Split a video into physical segment files.

    A single segment reuses the original path when it needs no encoding. Multiple
    segments are re-encoded for accurate boundaries. Each file is checked before the
    next is encoded, so a segment over a provider limit is compressed or shortened on
    its own. The result can therefore hold more segments than were planned.
    """
    if not segments:
        raise VideoValidationError("No valid visual segments were created")

    speed = _deferred_speed(video_path, config)
    profile = config.get("_visual_profile")
    if len(segments) == 1 and speed == 1:
        size_mb = _media_info(video_path, config).get("size_mb")
        if not (
            profile
            and profile.get("supports_chunking")
            and _compression_enabled(config)
            and _exceeds_payload(size_mb, profile, config)
        ):
            return [{**segments[0], "path": video_path, "should_delete": False}]
        queue = [(segments[0], True)]
    else:
        queue = [(segment, False) for segment in segments]

    stop = segments[-1]["end"]
    margin = 0.0
    results = []
    created = []
    remaining = _temp_budget(config)
    if video_path == config.get("_visual_normalized"):
        remaining -= os.path.getsize(video_path)
    try:
        while queue:
            segment, compress = queue.pop(0)
            position = f"{len(results) + 1}/{len(results) + 1 + len(queue)}"
            try:
                path = _encode_segment(video_path, segment, position, speed, compress, config, remaining)
            except _TempLimitExceeded:
                if compress or not _compression_enabled(config):
                    raise
                queue.insert(0, (segment, True))
                continue
            created.append(path)

            if profile:
                info = _media_info(path, config)
                excess = (info.get("duration") or 0) - (_max_duration(profile, config) or math.inf)
                too_large = _exceeds_payload(info.get("size_mb"), profile, config)
                if excess > 0:
                    # Variable frame rates can hold the last frame past the cut.
                    # Leave more room here and in segments not encoded yet.
                    fps = _media_info(video_path, config).get("fps")
                    frame_seconds = float(1 / fps) if fps else 0.05
                    margin = max(2 * margin, margin + excess + frame_seconds)
                    chunk_seconds = _get_visual_chunk_seconds(profile, config) - margin
                    overlap = _get_visual_overlap_seconds(config, chunk_seconds + margin)
                    if chunk_seconds <= max(overlap, _MIN_SEGMENT_SECONDS):
                        validate_video_limits(path, profile, config)
                    queue = [
                        (piece, False)
                        for piece in _plan_segments(
                            video_path, config, segment["start"], stop, chunk_seconds, overlap
                        )
                    ]
                elif too_large and _compression_enabled(config) and not compress:
                    queue.insert(0, (segment, True))
                elif too_large:
                    pieces = _shorten_segment(
                        video_path, segment, info["size_mb"], profile, config
                    )
                    queue[:0] = [(piece, compress) for piece in pieces]
                if excess > 0 or too_large:
                    _remove_file(created.pop())
                    continue

            if os.path.isfile(path):
                remaining -= os.path.getsize(path)
            results.append({**segment, "path": path, "should_delete": True})
    except BaseException:
        for path in created:
            _remove_file(path)
        raise

    return _number_segments(results)


def _shorten_segment(
    video_path: str, segment: Dict, size_mb: float, profile: Dict, config: Dict
) -> List[Dict]:
    """Replan one oversized segment as shorter pieces that should fit the transport."""
    payload_mb, limit = _payload_usage(size_mb * _MB, profile, config)
    # Leave some room because bitrate varies within a segment.
    chunk_seconds = segment["duration"] * 0.9 * limit / payload_mb
    if chunk_seconds < _MIN_SEGMENT_SECONDS:
        check_payload_size(size_mb * _MB, profile, config)
    overlap = _get_visual_overlap_seconds(config, _get_visual_chunk_seconds(profile, config))
    return _plan_segments(
        video_path,
        config,
        segment["start"],
        segment["end"],
        chunk_seconds,
        min(overlap, chunk_seconds / 2),
    )


def _will_split(probe: Dict, profile: Dict, config: Dict, speed: float) -> bool:
    duration = probe.get("duration")
    return bool(
        profile.get("supports_chunking")
        and duration is not None
        and duration / speed > _get_visual_chunk_seconds(profile, config)
    )


def normalize_video(video_path: str, profile: Dict, config: Dict) -> str:
    """
    Remux non-MP4 files to MP4 when possible; optionally compress if enabled.

    When a speed change is needed on a video that will be split anyway, the original
    path is returned and split_video_segments applies the speed as it encodes each
    segment. Pass the same config to both.

    Returns:
        Path to the normalized video (may be the same as input).
    """
    verbose = config.get("verbose", False)
    speed = parse_speed(config.get("speed", 1.0))
    speed_filters = _build_speed_filters(speed)
    probe = _media_info(video_path, config)
    container = probe.get("container", "")
    supported_formats = profile.get("supported_mime_types") or profile.get("formats", set())
    has_audio = bool(probe.get("audio_codec"))
    will_split = _will_split(probe, profile, config, speed)

    config.pop("_visual_deferred_speed", None)
    config.pop("_visual_normalized", None)
    if speed_filters and will_split:
        config["_visual_deferred_speed"] = (video_path, speed)
        return video_path

    needs_remux = (
        supported_formats
        and _format_set_contains_mp4(supported_formats)
        and not _format_set_contains(container, supported_formats)
    )
    needs_compress = not will_split and _should_compress(probe, profile, config, speed)

    if not needs_remux and not needs_compress and not speed_filters:
        return video_path

    cmd = ["ffmpeg", "-y", "-i", video_path]
    timeout = 300
    if needs_compress:
        label, done, action = "Compressing video to fit limits", "Video compressed", "compress video"
        cmd.extend(_compressed_video_options(speed_filters[:1]))
        audio_bitrate = "64k"
    elif speed_filters and needs_remux:
        label, done, action = "Remuxing and speeding up video", "Video remuxed to MP4", "remux video"
        cmd.extend(["-filter:v", speed_filters[0], "-c:v", "libx264"])
        audio_bitrate = None
        timeout = 120
    elif speed_filters:
        # Speed-only change: re-encode as little as possible (no scaling/CRF/fps).
        label, done, action = "Applying playback speed", "Playback speed applied", "apply playback speed"
        cmd.extend([
            "-filter:v", speed_filters[0],
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "23",
            "-movflags", "+faststart",
        ])
        audio_bitrate = "96k"
    else:
        label, done, action = "Remuxing video to MP4", "Video remuxed to MP4", "remux video"
        cmd.extend(["-c", "copy"])
        timeout = 120

    if needs_compress or speed_filters:
        if speed_filters and has_audio:
            cmd.extend(["-filter:a", speed_filters[1]])
        _append_audio_encode_options(cmd, has_audio, bitrate=audio_bitrate)

    normalized = _run_ffmpeg(
        cmd,
        os.path.join(config.get("_visual_work_dir") or tempfile.gettempdir(), f"visual_normalized_{uuid.uuid4().hex}.mp4"),
        remaining=_temp_budget(config),
        label=label,
        done=done,
        failure=f"Failed to {action}",
        timeout=timeout,
        verbose=verbose,
    )
    config["_visual_normalized"] = normalized
    return normalized


def _compression_enabled(config: Dict) -> bool:
    return (config.get("visual_compression") or "off").lower() == "auto"


def _should_compress(probe: Dict, profile: Dict, config: Dict, speed: float) -> bool:
    """Check whether auto-compression is enabled and an unsplit video exceeds limits."""
    if not _compression_enabled(config):
        return False

    max_duration = _max_duration(profile, config)
    duration = probe.get("duration")
    if (
        not profile.get("supports_chunking")
        and max_duration is not None
        and duration is not None
        and duration / speed > max_duration
    ):
        return True
    return _exceeds_payload(probe.get("size_mb"), profile, config)


def encode_video_base64(video_path: str) -> str:
    """Return a data:video/<type>;base64,... URL for OpenAI-compatible providers."""
    ext = os.path.splitext(video_path)[1].lstrip(".").lower()
    mime_type = "mp4" if ext == "mp4" else "webm" if ext == "webm" else "quicktime" if ext in ("mov", "qt") else ext
    with open(video_path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("utf-8")
    return f"data:video/{mime_type};base64,{encoded}"
