"""Scoped transcript cache with optional on-disk persistence.

Entries are keyed by the source identity plus every setting that affects the
transcript. ``cache_source_id`` identifies uploads whose temporary path changes
or disappears; other local files are identified by their content.

Memory and disk entries expire after ``cache_ttl_seconds``. When persistence is enabled,
transcripts are also stored under the configured cache directory (by default
``{output_dir}/.cache/transcripts``) and survive restarts. ``cache_max_mb``
bounds memory and that directory separately, dropping the oldest entries first.
"""

import hashlib
import json
import logging
import os
import re
import sys
import tempfile
import threading
import time
from collections import OrderedDict
from concurrent.futures import Future
from pathlib import Path
from typing import Callable, Dict, NamedTuple, Optional, Tuple

from .exceptions import TranscriptError

logger = logging.getLogger(__name__)

DEFAULT_TTL_SECONDS = 1800
DEFAULT_MAX_MB = 1024

# Files written by this module, including legacy unscoped names and leftovers of
# interrupted writes. A user-chosen cache directory may hold unrelated files.
_CACHE_FILE = re.compile(r"[0-9a-f]{64}(-[0-9a-f]{16})?(\..+\.tmp|\.txt)")
_LEGACY_FILE = re.compile(r"[0-9a-f]{64}\.txt")


class _Entry(NamedTuple):
    transcript: str
    size: int
    expires_at: float


class _Owner(NamedTuple):
    # Direct cache reads and writes can publish, but have no producer to join.
    future: Optional[Future] = None
    refresh: bool = False


_lock = threading.Lock()
_cache: "OrderedDict[str, _Entry]" = OrderedDict()
_inflight: Dict[str, _Owner] = {}


def _scope(config: dict) -> str:
    return str(config.get("cache_scope") or "local")


def _scope_suffix(scope: str) -> str:
    return "-" + hashlib.sha256(scope.encode("utf-8")).hexdigest()[:16]


def _max_bytes(config: dict) -> int:
    value = config.get("cache_max_mb")
    return int(float(DEFAULT_MAX_MB if value is None else value) * 1024 * 1024)


def _source_identity(config: dict) -> Optional[list]:
    """Identify the source, or return None when a local file cannot be verified."""
    source_id = config.get("cache_source_id")
    if source_id:
        return ["id", str(source_id)]
    source = str(config.get("source_url_or_path") or "")
    if source.lower().startswith(("http://", "https://")):
        return ["url", source]
    if config.get("type_of_source") in ("YouTube Video", "Video URL"):
        return ["url", source]  # URLs may omit the scheme.
    try:
        digest = hashlib.sha256()
        with open(source, "rb") as file:
            while block := file.read(1024 * 1024):
                digest.update(block)
    except OSError:
        return None
    return ["file", digest.hexdigest()]


def _cache_key(config: dict, identity: Optional[list]) -> str:
    scope = _scope(config)
    parts = [
        scope,
        identity,
        config.get("type_of_source"),
        config.get("language", "auto"),
        config.get("transcription_method", "Cloud Whisper"),
        config.get("whisper_model", "tiny"),
        str(config.get("speed", 1.0)),
        bool(config.get("use_youtube_captions", True)),
        str(config.get("sidecar") or "none").strip().lower(),
        str(config.get("sidecar_order") or "fallback").strip().lower(),
    ]
    digest = hashlib.sha256(json.dumps(parts, default=str).encode("utf-8")).hexdigest()
    # The suffix lets one scope be cleared without revealing its name.
    return digest + _scope_suffix(scope)


def _build_cache_key(config: dict) -> str:
    """Build a deterministic cache key from transcript-relevant config."""
    return _cache_key(config, _source_identity(config))


def _resolve_cache_dir(config: dict) -> Optional[Path]:
    """Return the active on-disk cache directory, if persistence is enabled."""
    explicit = config.get("cache_transcript_dir")
    if explicit:
        path = Path(explicit)
        path.mkdir(parents=True, exist_ok=True)
        return path

    env_dir = os.environ.get("SUMMARIZER_CACHE_DIR", "").strip()
    if env_dir:
        path = Path(env_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path

    persist = config.get("cache_transcript_persist")
    if persist is None:
        persist = os.environ.get("SUMMARIZER_CACHE_PERSIST", "").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
    if not persist:
        return None

    output_dir = config.get("output_dir", "summaries")
    path = Path(output_dir) / ".cache" / "transcripts"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _disk_cache_path(cache_dir: Path, key: str) -> Path:
    return cache_dir / f"{key}.txt"


def _memory_get(key: str) -> Optional[str]:
    """Return a live memory entry. The caller holds ``_lock``."""
    entry = _cache.get(key)
    if entry is None:
        return None
    if time.monotonic() >= entry.expires_at:
        del _cache[key]
        return None
    _cache.move_to_end(key)
    return entry.transcript


def _ttl(config: dict) -> float:
    ttl = config.get("cache_ttl_seconds")
    return float(DEFAULT_TTL_SECONDS if ttl is None else ttl)


def _memory_put(config: dict, key: str, transcript: str, remaining=None) -> None:
    """Store an entry and evict by age, then size. The caller holds ``_lock``."""
    now = time.monotonic()
    ttl = _ttl(config) if remaining is None else remaining
    _cache[key] = _Entry(transcript, sys.getsizeof(transcript), now + ttl)
    _cache.move_to_end(key)
    for old_key in [k for k, entry in _cache.items() if now >= entry.expires_at]:
        del _cache[old_key]
    total = sum(entry.size for entry in _cache.values())
    limit = _max_bytes(config)
    while _cache and total > limit:
        total -= _cache.popitem(last=False)[1].size


def _disk_get(config: dict, key: str):
    try:
        cache_dir = _resolve_cache_dir(config)
        if cache_dir is not None:
            path = _disk_cache_path(cache_dir, key)
            with path.open(encoding="utf-8") as file:
                remaining = os.fstat(file.fileno()).st_mtime + _ttl(config) - time.time()
                if remaining > 0:
                    return file.read(), remaining
    except (OSError, UnicodeDecodeError):
        pass
    return None, None


def _disk_put(config: dict, key: str, transcript: str, owner: _Owner) -> bool:
    """Persist atomically. A disk error must not discard a finished transcript."""
    temporary = None
    try:
        cache_dir = _resolve_cache_dir(config)
        if cache_dir is None:
            return False
        descriptor, temporary = tempfile.mkstemp(dir=cache_dir, prefix=f"{key}.", suffix=".tmp")
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            file.write(transcript)
        path = _disk_cache_path(cache_dir, key)
        with _lock:
            if _inflight.get(key) is not owner:
                return False
            os.replace(temporary, path)
        temporary = None
        _evict_disk(cache_dir, _max_bytes(config), _ttl(config))
        return path.exists()
    except OSError as exc:
        logger.warning("Could not persist the transcript cache: %s", exc)
        return False
    finally:
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)


def _evict_disk(cache_dir: Path, limit: int, ttl: float) -> None:
    files = []
    for path in cache_dir.iterdir():
        if _CACHE_FILE.fullmatch(path.name):
            try:
                stat = path.stat()
            except FileNotFoundError:
                continue  # Another process evicted it.
            files.append((stat.st_mtime_ns, stat.st_size, path))
    total = sum(size for _, size, _ in files)
    cutoff = (time.time() - ttl) * 1e9
    for modified, size, path in sorted(files):
        if total <= limit and modified > cutoff:
            break
        with _lock:
            try:
                if path.stat().st_mtime_ns == modified:
                    path.unlink(missing_ok=True)
                    total -= size
            except FileNotFoundError:
                continue


def get_cached_transcript(config: dict) -> Tuple[Optional[str], str, str]:
    """Look up a cached transcript, regardless of ``refresh``.

    Callers that skip work on a hit must check ``refresh`` themselves; callers
    that display the transcript of a finished job need the refreshed entry.

    Returns:
        (transcript_or_None, cache_key, cache_source)
        where cache_source is ``"memory"``, ``"disk"``, or ``"miss"``.
    """
    identity = _source_identity(config)
    key = _cache_key(config, identity)
    if identity is None:
        return None, key, "miss"

    with _lock:
        transcript = _memory_get(key)
        if transcript is not None:
            return transcript, key, "memory"
        # A display lookup must not displace or wait for a producer.
        owner = _Owner()
        _inflight.setdefault(key, owner)

    try:
        transcript, remaining = _disk_get(config, key)
        if transcript is None:
            return None, key, "miss"
        with _lock:
            if _inflight.get(key) is owner:
                _memory_put(config, key, transcript, remaining)
        return transcript, key, "disk"
    finally:
        _release(key, owner)


def put_cached_transcript(config: dict, transcript: str) -> Tuple[str, bool]:
    """Store a transcript unless a refresh already owns this key.

    Returns:
        (cache_key, wrote_to_disk)
    """
    identity = _source_identity(config)
    key = _cache_key(config, identity)
    if identity is None:
        return key, False
    with _lock:
        current = _inflight.get(key)
        if current and current.refresh:
            return key, False
        _memory_put(config, key, transcript)
        owner = _inflight[key] = _Owner()
    try:
        return key, _disk_put(config, key, transcript, owner)
    finally:
        _release(key, owner)


def get_or_produce_transcript(
    config: dict, produce: Callable[[], str]
) -> Tuple[str, str, str]:
    """Return a cached transcript or run ``produce`` once per key.

    Concurrent callers share the producer's result or error. ``refresh``
    supersedes an ordinary lookup but shares another in-flight refresh.

    Returns:
        (transcript, cache_key, cache_source) where cache_source is ``"memory"``,
        ``"disk"``, ``"shared"`` (another caller produced it), ``"stored"``,
        ``"stored to disk"`` or ``"uncached"``.
    """
    identity = _source_identity(config)
    key = _cache_key(config, identity)
    if identity is None:
        return produce(), key, "uncached"

    refresh = bool(config.get("refresh"))
    with _lock:
        current = _inflight.get(key)
        if current and current.refresh:
            shared = current.future
        elif refresh:
            shared = None
        else:
            cached = _memory_get(key)
            if cached is not None:
                return cached, key, "memory"
            shared = current.future if current else None
        if shared is None:
            future = Future()
            owner = _inflight[key] = _Owner(future, refresh)

    if shared is not None:
        return shared.result(), key, "shared"

    try:
        transcript, remaining = (None, None) if refresh else _disk_get(config, key)
        source = "disk"
        if transcript is None:
            transcript = produce()
            source = "uncached"
        # A local file replaced while it was read must not be stored under its old digest.
        storable = bool(transcript and transcript.strip()) and (
            source == "disk" or _build_cache_key(config) == key
        )
        with _lock:
            # Clear or refresh can revoke ownership while a caller is working.
            storable = storable and _inflight.get(key) is owner
            if storable:
                _memory_put(config, key, transcript, remaining)
        if storable and source != "disk":
            source = "stored to disk" if _disk_put(config, key, transcript, owner) else "stored"
    except BaseException as exc:
        _release(key, owner)
        # Interrupting one caller must not interrupt the others.
        future.set_exception(
            exc if isinstance(exc, Exception)
            else TranscriptError("The shared transcription was interrupted; try again")
        )
        raise
    _release(key, owner)
    future.set_result(transcript)
    return transcript, key, source


def _release(key: str, owner: _Owner) -> None:
    with _lock:
        if _inflight.get(key) is owner:
            del _inflight[key]


def clear_cache(scope: Optional[str] = None) -> None:
    """Drop in-memory transcripts for one scope, or for all scopes."""
    suffix = "" if scope is None else _scope_suffix(scope)
    with _lock:
        for entries in (_cache, _inflight):
            for key in [key for key in entries if key.endswith(suffix)]:
                del entries[key]


def clear_disk_cache(config: dict) -> None:
    """Delete persisted transcripts for the config's scope, if persistence is enabled."""
    cache_dir = _resolve_cache_dir(config)
    if cache_dir is None:
        return
    scope = _scope(config)
    suffix = _scope_suffix(scope)
    for path in cache_dir.iterdir():
        if not _CACHE_FILE.fullmatch(path.name):
            continue
        # Transcripts persisted before scopes existed belong to the local scope.
        legacy = scope == "local" and _LEGACY_FILE.fullmatch(path.name)
        if legacy or path.name.split(".", 1)[0].endswith(suffix):
            path.unlink(missing_ok=True)


def cache_info() -> Dict[str, int]:
    """Return basic in-memory cache statistics."""
    with _lock:
        return {
            "entries": len(_cache),
            "total_chars": sum(len(entry.transcript) for entry in _cache.values()),
        }
