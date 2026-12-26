import asyncio
import hashlib
import logging
import re
import secrets
import threading
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from concurrent.futures import Future
from contextlib import nullcontext
from pathlib import Path

import aiohttp

from .exceptions import APIError, ConfigurationError, VideoValidationError
from .openai_responses import (
    ASTRA_MODEL,
    BASE_URL,
    OpenAIError,
    read_json,
    request_summary,
)
from .progress import check_interrupted, print_status
from .proxy import get_proxy_url, should_proxy_url

logger = logging.getLogger(__name__)

# By default every upload is deleted after use and expires after an hour as a fallback.
# Setting openai_upload_ttl_seconds keeps uploads on OpenAI for that long instead. Only
# file IDs are remembered here, in memory. Clear, refresh, eviction and process exit
# forget an ID locally; OpenAI still keeps the file until its expiry.
MIN_UPLOAD_TTL = 3600
MAX_UPLOAD_TTL = 2592000
MAX_CACHED_UPLOADS = 256
# Stop reusing a file this long before it expires, so it outlives a 600-second request.
EXPIRY_MARGIN = 600

UploadKey = tuple[str, str, str]  # scope, API key fingerprint, content digest

# Jobs run in separate threads and event loops, so shared state needs a thread lock.
_lock = threading.Lock()
_uploads: OrderedDict[UploadKey, tuple[str, float]] = OrderedDict()  # file ID, reuse deadline
_pending: dict[UploadKey, Future] = {}
_fingerprint_salt = secrets.token_bytes(32)


def clear_upload_cache(scope: str) -> None:
    """Forget a scope's reusable file IDs. Remote files remain until they expire."""
    with _lock:
        for cache in (_uploads, _pending):
            for key in [key for key in cache if key[0] == scope]:
                del cache[key]


def _upload_ttl(config: dict) -> int:
    ttl = config.get("openai_upload_ttl_seconds")
    if ttl is None or (type(ttl) is int and ttl == 0):
        return 0
    if type(ttl) is not int or not MIN_UPLOAD_TTL <= ttl <= MAX_UPLOAD_TTL:
        raise ConfigurationError(
            "openai-upload-ttl-seconds must be 0 (delete after use) or an integer "
            f"from {MIN_UPLOAD_TTL} to {MAX_UPLOAD_TTL}"
        )
    return ttl


def _upload_key(config: dict, path: Path) -> UploadKey:
    digest = hashlib.sha256()
    with path.open("rb") as video:
        while block := video.read(1024 * 1024):
            digest.update(block)
    # Salted per process: separates OpenAI projects without retaining the API key.
    fingerprint = hashlib.blake2b(config["api_key"].encode(), key=_fingerprint_salt).hexdigest()
    return config.get("cache_scope", "local"), fingerprint, digest.hexdigest()


async def _reusable_file_id(
    key: UploadKey, ttl: int, refresh: bool, upload: Callable[[], Awaitable[str]]
) -> tuple[str, bool]:
    """Return a file ID and whether it was cached, sharing concurrent identical uploads."""
    while True:
        with _lock:
            file_id, deadline = _uploads.get(key, ("", 0.0))
            if not refresh and time.time() < deadline:
                _uploads.move_to_end(key)
                return file_id, True
            pending = _pending.get(key)
            if pending is None:
                future = _pending[key] = Future()
        if pending is None:
            break
        # Shielded so one cancelled job cannot cancel the upload result for the others.
        file_id = await asyncio.shield(asyncio.wrap_future(pending))
        if file_id:
            return file_id, False
        # The uploading job was cancelled, so look again and take over if needed.

    # OpenAI counts from file creation; counting from the start of the upload is safe.
    deadline = time.time() + ttl - EXPIRY_MARGIN
    try:
        file_id = await upload()
    except BaseException as exc:
        with _lock:
            if _pending.get(key) is future:
                del _pending[key]
        if isinstance(exc, Exception):
            future.set_exception(exc)
        else:
            future.set_result(None)
        raise
    with _lock:
        # If the scope was cleared meanwhile, finish this job but do not cache the ID.
        if _pending.get(key) is future:
            del _pending[key]
            _uploads[key] = (file_id, deadline)
            _uploads.move_to_end(key)
            while len(_uploads) > MAX_CACHED_UPLOADS:
                _uploads.popitem(last=False)
    future.set_result(file_id)
    return file_id, False


def _forget_upload(key: UploadKey, file_id: str) -> None:
    with _lock:
        # Another job may already have replaced the stale ID.
        if key in _uploads and _uploads[key][0] == file_id:
            del _uploads[key]


def _is_file_not_found(exc: OpenAIError) -> bool:
    # Only an HTTP rejection is safe to replay. A failed response may have been billed.
    return bool(re.search(r" HTTP 4\d\d: file_not_found$", str(exc)))


def uses_openai_files(config: dict) -> bool:
    mode = config.get("visual_input_mode")
    if (config.get("base_url") or "").rstrip("/") != BASE_URL:
        if mode == "upload":
            raise ConfigurationError(f"visual-input-mode: upload requires {BASE_URL}")
        return False
    if config.get("model") != ASTRA_MODEL:
        raise ConfigurationError(f"OpenAI visual mode requires --model {ASTRA_MODEL}")
    if mode not in (None, "upload"):
        raise ConfigurationError(
            f"Direct OpenAI does not support visual-input-mode: {mode}. Use upload instead."
        )
    return True


async def summarize_openai_video(
    config: dict, video_path: str, instructions: str, prompt: str, *, max_retries: int = 3
) -> str:
    if not config.get("api_key"):
        raise ConfigurationError("OPENAI_API_KEY is required for OpenAI visual mode")
    path = Path(video_path)
    if not path.is_file() or path.suffix.lower() != ".mp4":
        raise VideoValidationError("OpenAI visual mode requires a local MP4, not a video URL")
    if path.stat().st_size > 512 * 1024 * 1024:
        raise VideoValidationError(
            "OpenAI Files limit is 512 MB. Set visual-chunk-seconds to split the video."
        )

    ttl = _upload_ttl(config)
    verbose = config.get("verbose", False)
    proxy = get_proxy_url(should_proxy_url(BASE_URL, config.get("use_proxy", False)), BASE_URL)
    shared_session = config.get("_openai_session")
    async with (
        nullcontext(shared_session)
        if shared_session is not None
        else aiohttp.ClientSession(
            headers={"Authorization": f"Bearer {config['api_key']}"},
            timeout=aiohttp.ClientTimeout(total=600),
        )
    ) as session:

        async def upload() -> str:
            retention = f" (kept there for {ttl} seconds)" if ttl else ""
            print_status(f"Uploading video to OpenAI Files{retention}", "PROCESSING", verbose)
            return await _upload_video(session, path, ttl or MIN_UPLOAD_TTL, proxy)

        async def summarize(file_id: str) -> str:
            content = [
                {"type": "input_video_reference", "execution": "server", "file_id": file_id},
                {"type": "input_text", "text": prompt},
            ]
            return await request_summary(
                session,
                config,
                instructions,
                [{"role": "user", "content": content}],
                proxy=proxy,
                tools=[{"type": "video_read", "execution": "server"}],
                max_retries=max_retries,
            )

        if not ttl:
            file_id = await upload()
            try:
                return await summarize(file_id)
            finally:
                await _delete_video(session, file_id, proxy)

        key = await asyncio.to_thread(_upload_key, config, path)
        refresh = bool(config.get("refresh", False))
        file_id, cached = await _reusable_file_id(key, ttl, refresh, upload)
        if cached:
            print_status("Reusing video already on OpenAI Files", "PROCESSING", verbose)
        try:
            return await summarize(file_id)
        except OpenAIError as exc:
            if not _is_file_not_found(exc):
                raise
            _forget_upload(key, file_id)
            if not cached:
                raise
        file_id, _ = await _reusable_file_id(key, ttl, False, upload)
        try:
            return await summarize(file_id)
        except OpenAIError as exc:
            if _is_file_not_found(exc):
                _forget_upload(key, file_id)
            raise


async def _upload_video(
    session: aiohttp.ClientSession, path: Path, expires_after: int, proxy: str | None
) -> str:
    form = aiohttp.FormData()
    form.add_field("purpose", "user_data")
    form.add_field("expires_after[anchor]", "created_at")
    form.add_field("expires_after[seconds]", str(expires_after))
    with await asyncio.to_thread(path.open, "rb") as video:
        form.add_field("file", video, filename="video.mp4", content_type="video/mp4")
        check_interrupted()
        try:
            async with session.post(
                f"{BASE_URL}/files", data=form, proxy=proxy, allow_redirects=False
            ) as response:
                file_id = (await read_json(response, generation=False)).get("id")
        except asyncio.TimeoutError:
            raise OpenAIError("OpenAI video upload timed out") from None
        except aiohttp.ClientError as exc:
            raise OpenAIError(f"OpenAI video upload failed: {type(exc).__name__}") from None
    if not file_id:
        raise APIError("OpenAI upload returned no file ID")
    return file_id


async def _delete_video(session: aiohttp.ClientSession, file_id: str, proxy: str | None) -> None:
    try:
        async with session.delete(
            f"{BASE_URL}/files/{file_id}", proxy=proxy, timeout=30, allow_redirects=False
        ) as response:
            if response.status != 404 and not (await read_json(response, generation=False)).get("deleted"):
                raise APIError("Deletion not confirmed")
    except (APIError, aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
        logger.warning("Could not delete OpenAI file (one-hour expiry): %s", type(exc).__name__)
