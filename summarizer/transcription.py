"""Transcription functionality for audio and video sources."""

import importlib.util
import os
import re
import sys
import threading
from tempfile import TemporaryDirectory

from .config import API_PROVIDERS, parse_speed
from .exceptions import TranscriptError, APIKeyError, SummarizerError
from .progress import ProgressSpinner, check_interrupted, print_status
from .handlers import prepare_file_audio, shared_link_type
from .downloaders import DownloadManager, is_youtube_url
from .proxy import get_youtube_transcript_proxy_config
from .sidecars import SIDECARS, resolve_sidecar
from .transcript_cache import get_or_produce_transcript

# One loaded Whisper model for the whole process. The lock also covers inference:
# a model is not thread-safe, and parallel jobs would multiply memory use.
_local_whisper_lock = threading.Lock()
_local_whisper = None  # ((model_size, device), model)


def format_timestamp(seconds: float) -> str:
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def extract_youtube_id(url: str) -> str:
    regex = r"(?:https?:\/\/)?(?:www\.)?(?:youtube\.com\/(?:[^\/\n\s]+\/\S+\/|(?:v|e(?:mbed)?|shorts|live)\/|\S*?[?&]v=)|youtu\.be\/)([a-zA-Z0-9_-]{11})"
    match = re.search(regex, url)
    if not match:
        raise TranscriptError("Could not extract YouTube video ID from URL")
    return match.group(1)


def get_youtube_transcript(
    video_id: str,
    language: str = "auto",
    verbose: bool = False,
    use_proxy: bool = False,
) -> str:
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
        from youtube_transcript_api._errors import (
            NoTranscriptFound,
            YouTubeTranscriptApiException,
        )
    except ImportError:
        raise TranscriptError("youtube-transcript-api package not installed")

    spinner = ProgressSpinner("Fetching YouTube transcript", verbose)
    try:
        spinner.start()

        proxy_config = get_youtube_transcript_proxy_config(use_proxy)
        if proxy_config is not None:
            ytt_api = YouTubeTranscriptApi(proxy_config=proxy_config)
            print_status("Using HTTP proxy for YouTube transcript", "INFO", verbose)
        else:
            ytt_api = YouTubeTranscriptApi()

        if language == "auto":
            transcript_list = ytt_api.list(video_id)
            transcript = next(iter(transcript_list), None)
            if transcript is None:
                raise TranscriptError(
                    "No YouTube captions are available for this video. Try using --force-download instead."
                )
            transcript_data = transcript.fetch().to_raw_data()
        else:
            transcript_data = ytt_api.fetch(video_id, languages=[language]).to_raw_data()

        spinner.stop()
        print_status("YouTube transcript fetched successfully", "SUCCESS", verbose)

        return "\n".join(
            f"{format_timestamp(entry['start'])} {entry['text'].strip()}"
            for entry in transcript_data
        )
    except NoTranscriptFound as e:
        spinner.stop()
        raise TranscriptError(
            f"Requested YouTube caption language '{language}' is not available for this video. Try --language auto or --force-download instead."
        ) from e
    except TranscriptError:
        spinner.stop()
        raise
    except YouTubeTranscriptApiException as e:
        spinner.stop()
        raise TranscriptError(
            f"Failed to get YouTube transcript. Try using --force-download instead. Error: {str(e)}"
        ) from e
    except Exception as e:
        spinner.stop()
        raise TranscriptError(
            f"Failed to get YouTube transcript. Try using --force-download instead. Error: {str(e)}"
        ) from e


def transcribe_audio(
    audio_path: str,
    method: str = "Cloud Whisper",
    verbose: bool = False,
    whisper_model: str = "tiny",
    language: str = "auto",
) -> str:
    if method == "Cloud Whisper":
        return _transcribe_cloud_whisper(audio_path, verbose, language)
    elif method == "Local Whisper":
        return _transcribe_local_whisper(audio_path, verbose, whisper_model, language)
    else:
        raise TranscriptError(f"Unknown transcription method: {method}")


def _groq_api_key() -> str:
    names = API_PROVIDERS["groq"]
    for name in names:
        api_key = os.getenv(name)
        if api_key:
            return api_key
    raise APIKeyError(
        f"Cloud Whisper needs a Groq API key: set {' or '.join(names)} in .env"
    )


def _package_available(name: str) -> bool:
    return sys.modules.get(name) is not None or importlib.util.find_spec(name) is not None


def check_whisper_prerequisites(method: str) -> None:
    """Fail before downloading media that could not be transcribed."""
    if method == "Cloud Whisper":
        _groq_api_key()
        if not _package_available("groq"):
            raise TranscriptError("Cloud Whisper requires 'groq' package: pip install groq")
    elif method == "Local Whisper":
        if not _package_available("whisper"):
            raise TranscriptError(
                "Local Whisper requires 'openai-whisper' package: pip install openai-whisper"
            )
    else:
        raise TranscriptError(f"Unknown transcription method: {method}")


def _transcribe_cloud_whisper(
    audio_path: str, verbose: bool, language: str = "auto"
) -> str:
    api_key = _groq_api_key()

    spinner = ProgressSpinner("Transcribing audio with Groq API", verbose)
    try:
        spinner.start()

        try:
            from groq import Groq
        except ImportError:
            spinner.stop()
            raise TranscriptError(
                "Cloud Whisper requires 'groq' package: pip install groq"
            )

        groq_client = Groq(api_key=api_key)

        with open(audio_path, "rb") as audio_file:
            request = {
                "file": audio_file,
                "model": "whisper-large-v3",
                "response_format": "text",
                "temperature": 0.0,
            }
            if language and language != "auto":
                request["language"] = language

            response = groq_client.audio.transcriptions.create(**request)

            timestamp = format_timestamp(0)
            transcript = f"{timestamp} {response.strip()}\n"

            spinner.stop()
            print_status("Audio transcription completed", "SUCCESS", verbose)
            return transcript

    except Exception as e:
        spinner.stop()
        raise TranscriptError(f"Cloud Whisper transcription failed: {str(e)}")


def _transcribe_local_whisper(
    audio_path: str,
    verbose: bool,
    model_size: str = "tiny",
    language: str = "auto",
) -> str:
    try:
        import whisper
        import torch
    except ImportError:
        raise TranscriptError(
            "Local Whisper requires 'openai-whisper' package: pip install openai-whisper"
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if verbose:
        if device == "cuda":
            gpu_name = torch.cuda.get_device_name(0)
            print_status(f"Using GPU: {gpu_name}", "INFO", verbose)
        else:
            print_status("No GPU detected, using CPU", "INFO", verbose)

    valid_models = ["tiny", "base", "small", "medium", "large"]
    if model_size not in valid_models:
        print_status(f"Invalid model '{model_size}', using 'tiny'", "WARNING", verbose)
        model_size = "tiny"

    with _local_whisper_lock:
        model = _load_local_whisper(whisper, torch, model_size, device, verbose)
        spinner = ProgressSpinner("Transcribing with local Whisper", verbose)
        try:
            spinner.start()
            transcribe_options = {}
            if language and language != "auto":
                transcribe_options["language"] = language
            result = model.transcribe(audio_path, **transcribe_options)
        except Exception as e:
            _unload_local_whisper()  # e.g. out of memory: start clean next time.
            raise TranscriptError(f"Whisper transcription failed: {str(e)}")
        finally:
            # Another job may switch models while this result is formatted.
            del model
            spinner.stop()

    transcript = "".join(
        f"{format_timestamp(segment['start'])} {segment['text'].strip()}\n"
        for segment in result["segments"]
    )
    print_status("Local transcription completed", "SUCCESS", verbose)
    return transcript


def _load_local_whisper(whisper, torch, model_size: str, device: str, verbose: bool):
    """Return the shared model, replacing it if needed. The caller holds the lock."""
    global _local_whisper
    identity = (model_size, device)
    if _local_whisper is not None and _local_whisper[0] == identity:
        print_status(f"Reusing Whisper {model_size} model", "INFO", verbose)
        return _local_whisper[1]

    if _local_whisper is not None:
        _unload_local_whisper()  # Free memory before loading the next model.
        if device == "cuda":
            torch.cuda.empty_cache()

    spinner = ProgressSpinner(f"Loading Whisper {model_size} model", verbose)
    try:
        spinner.start()
        model = whisper.load_model(model_size, device=device)
    except Exception as e:
        spinner.stop()
        raise TranscriptError(f"Whisper model loading failed: {str(e)}")
    spinner.stop()
    print_status(f"Whisper {model_size} model loaded on {device.upper()}", "SUCCESS", verbose)
    _local_whisper = (identity, model)
    return model


def _unload_local_whisper() -> None:
    global _local_whisper
    _local_whisper = None


def get_transcript(config: dict) -> str:
    """Cache-aware transcript retrieval.

    With ``cache_transcript`` (the default), a matching transcript is reused and
    simultaneous requests for the same one share a single fetch. ``refresh``
    fetches again and replaces the stored transcript.
    """
    # A restyle must use its result's exact snapshot, without rolling the source cache back.
    if snapshot := config.get("_retained_transcript"):
        return snapshot
    if not config.get("cache_transcript", True):
        return _fetch_transcript(config)

    verbose = config.get("verbose", False)
    transcript, key, source = get_or_produce_transcript(
        config, lambda: _fetch_transcript(config)
    )
    short_key = key[:12]
    if source in ("memory", "disk"):
        print_status(
            f"Transcript cache hit ({source}, {short_key}) — skipping transcription",
            "SUCCESS",
            verbose,
        )
    elif source == "shared":
        print_status(
            f"Transcript shared with a simultaneous request ({short_key})", "SUCCESS", verbose
        )
    elif source in ("stored", "stored to disk"):
        location = "disk + memory" if source == "stored to disk" else "memory"
        print_status(f"Transcript cached ({location}, {short_key})", "INFO", verbose)
    return transcript


def _fetch_transcript(config: dict) -> str:
    """Fetch transcript from the source (no cache), using the sidecar in its configured order."""
    sidecar, order = resolve_sidecar(config)
    if sidecar == "none" or not _sidecar_accepts(config):
        return _fetch_local_transcript(config)

    module = SIDECARS[sidecar]
    sources = [
        ("Local transcription", lambda: _fetch_local_transcript(config)),
        (module.LABEL, lambda: _fetch_sidecar_transcript(module, config)),
    ]
    if order == "first":
        sources.reverse()

    errors = []
    for label, fetch in sources:
        check_interrupted()
        try:
            return fetch()
        except SummarizerError as exc:
            errors.append(f"{label}: {exc}")
            print_status(f"{label} failed: {exc}", "WARNING", config.get("verbose", False))
    raise TranscriptError(" | ".join(errors))


def _sidecar_accepts(config: dict) -> bool:
    # Only public video URLs go to a third-party service; files and private share links stay local.
    source = str(config.get("source_url_or_path") or "")
    return (
        config.get("type_of_source") in ("YouTube Video", "Video URL")
        and source.startswith(("http://", "https://"))
        and not shared_link_type(source)
    )


def _fetch_sidecar_transcript(module, config: dict) -> str:
    verbose = config.get("verbose", False)
    print_status(f"Fetching transcript from {module.LABEL}", "PROCESSING", verbose)
    segments = module.fetch(config["source_url_or_path"], config)
    transcript = "\n".join(
        f"{format_timestamp(start)} {' '.join(text.split())}"
        for start, text in segments
        if text.strip()
    )
    if not transcript:
        raise TranscriptError(f"{module.LABEL} returned an empty transcript")
    print_status(f"Transcript fetched from {module.LABEL}", "SUCCESS", verbose)
    return transcript


def _fetch_local_transcript(config: dict) -> str:
    """Fetch transcript with captions, downloads and Whisper on this machine."""
    source_type = config.get("type_of_source")
    source_path = config.get("source_url_or_path")
    transcription_method = config.get("transcription_method", "Cloud Whisper")
    whisper_model = config.get("whisper_model", "tiny")
    verbose = config.get("verbose", False)
    use_proxy = bool(config.get("use_proxy", False))
    language = config.get("language", "auto")

    if not source_type or not source_path:
        raise TranscriptError("Source type and path/URL are required")

    if source_type == "TXT":
        if not os.path.exists(source_path):
            raise TranscriptError(f"Text file not found: {source_path}")
        try:
            with open(source_path, "r", encoding="utf-8") as f:
                text = f.read()
        except UnicodeDecodeError:
            with open(source_path, "r", encoding="latin-1") as f:
                text = f.read()
        if not text or not text.strip():
            raise TranscriptError("Text file is empty")
        return text

    speed = parse_speed(config.get("speed", 1.0))

    source_type = shared_link_type(source_path) or source_type

    if (
        source_type == "YouTube Video"
        and is_youtube_url(source_path)
        and config.get("use_youtube_captions", True)
    ):
        if abs(speed - 1.0) >= 1e-9:
            print_status("Skipping captions to apply playback speed", "INFO", verbose)
        else:
            print_status("Attempting YouTube captions", "INFO", verbose)
            try:
                return get_youtube_transcript(
                    extract_youtube_id(source_path), language, verbose, use_proxy=use_proxy
                )
            except TranscriptError as exc:
                print_status(f"Captions failed: {exc}", "WARNING", verbose)
                print_status("Falling back to audio transcription", "PROCESSING", verbose)

    if source_type == "Local File" and not os.path.isfile(source_path):
        raise TranscriptError(f"Local file not found: {source_path}")
    check_whisper_prerequisites(transcription_method)

    with TemporaryDirectory(prefix="summarizer_") as temp_dir:
        if source_type in ("YouTube Video", "Video URL"):
            audio_path = DownloadManager(config.get("cobalt_base_url")).download_audio(
                source_path, temp_dir=temp_dir, verbose=verbose,
                audio_speed=speed, use_proxy=use_proxy,
            )
        elif source_type in ("Local File", "Google Drive Video Link", "Dropbox Video Link"):
            audio_path = prepare_file_audio(
                source_type, source_path, temp_dir, speed, use_proxy, verbose
            )
        else:
            raise TranscriptError(f"Unknown source type: {source_type}")

        check_interrupted()
        return transcribe_audio(audio_path, transcription_method, verbose, whisper_model, language)
