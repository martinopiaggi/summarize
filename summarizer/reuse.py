"""Bounded per-source reuse across jobs, including jobs on different event loops."""

import asyncio
import hashlib
import json
import logging
import os
import tempfile
import threading
import time
from collections import OrderedDict
from concurrent.futures import Future
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path

from .config import DEFAULT_CONFIG
from .exceptions import APIError, UncertainRequest
from .progress import print_status

logger = logging.getLogger(__name__)


def digest(*parts):
    data = json.dumps(parts, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(data.encode()).hexdigest()


def source_id(config):
    kind = config.get("type_of_source")
    if identity := config.get("cache_source_id"):
        return digest(kind, identity)
    source = config["source_url_or_path"]
    if kind in ("Local File", "TXT"):
        path = Path(source).resolve()
        try:
            stat = path.stat()
        except OSError:
            return digest(kind, str(path), "missing")
        return digest(kind, str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    # Signed URLs and query parameters can determine access or change the content.
    return digest(kind, source)


@dataclass
class _Entry:
    value: object
    size: int
    expires: float


@dataclass
class _Pending:
    future: Future = field(default_factory=Future)
    reading_disk: bool = False
    superseded: bool = False

    async def wait(self):
        return await asyncio.shield(asyncio.wrap_future(self.future))


@dataclass
class _Generation:
    users: int = 0
    refreshing: int = 0


_lock = threading.RLock()
_active = {}
_entries = OrderedDict()
_pending = {}
_timer = None
_used = 0
_UNCERTAIN = object()
_REPLAY_WARNING = "Generation may have been billed. Check with the provider before retrying with --regenerate."
_SCORING_WARNING = "JEV outcome unknown; refresh the source to retry scoring"


def _discard(key):
    global _used
    _used -= _entries.pop(key).size


def _expire():
    global _timer
    with _lock:
        now = time.monotonic()
        for key in [k for k, item in _entries.items() if item.expires <= now]:
            _discard(key)
        if _timer:
            _timer.cancel()
            _timer = None
        if _entries:
            deadline = min(item.expires for item in _entries.values())
            _timer = threading.Timer(max(0.1, deadline - now), _expire)
            _timer.daemon = True
            _timer.start()


def _root(config):
    return (
        Path(config.get("output_dir") or "summaries") / ".cache" / "results" / digest(config["cache_scope"])
    )


def _checkpoint(config, key):
    if config.get("cache_results_persist"):
        return _root(config) / f"{config['_reuse_run']}-{key}.json"
    return None


def _forget(config, source=None):
    scope = config["cache_scope"]
    with _lock:
        for items in (_entries, _pending, _active):
            for key in list(items):
                if key[0] == scope and (source is None or key[1] == source):
                    if items is _entries:
                        _discard(key)
                    else:
                        del items[key]
        # Path.glob suppresses permission errors, which would make Clear report false success.
        with suppress(FileNotFoundError):
            for path in _root(config).iterdir():
                if path.match(f"{source or '*'}-*.json"):
                    path.unlink(missing_ok=True)


def clear_cache(scope="local", config=None):
    from . import transcript_cache
    from .openai_video import clear_upload_cache

    settings = dict(config or {}, cache_scope=scope)
    _forget(settings)
    clear_upload_cache(scope)
    transcript_cache.clear_cache(scope)
    default_dir = Path(settings.get("output_dir") or "summaries") / ".cache" / "transcripts"
    if default_dir.is_dir():
        settings["cache_transcript_persist"] = True
    transcript_cache.clear_disk_cache(settings)


@contextmanager
def job(config):
    source = config["_reuse_run"] = source_id(config)
    key = (config.setdefault("cache_scope", "local"), source)
    refresh = bool(config.get("refresh"))
    with _lock:
        current = _active.get(key)
        if refresh and not (current and current.refreshing):
            _forget(config, source)
        generation = config["_generation"] = _active.setdefault(key, _Generation())
        generation.users += 1
        generation.refreshing += refresh
    try:
        yield
    finally:
        with _lock:
            generation.users -= 1
            generation.refreshing -= refresh
            if not generation.users and _active.get(key) is generation:
                del _active[key]


def _budget(config):
    return config.get("cache_max_mb", DEFAULT_CONFIG["cache_max_mb"]) * 1024 * 1024


@contextmanager
def _claim(config, layer, identity, *, replace=False, path=None):
    key = (config["cache_scope"], config["_reuse_run"], layer, digest(identity))
    with _lock:
        # A job invalidated while it was running can finish, but not join or overwrite newer work.
        stale = _active.get(key[:2]) is not config.get("_generation")
        entry = None if stale else _entries.get(key)
        if entry and (entry.expires <= time.monotonic() or replace):
            _discard(key)
            entry = None
        pending = None if stale else _pending.get(key)
        if replace and pending and pending.future.done():
            pending = None
        owner = not entry and (not pending or (replace and pending.reading_disk))
        if entry:
            _entries.move_to_end(key)
            pending = _Pending()
            pending.future.set_result(entry.value)
        elif owner:
            if not stale and replace and path is not None:
                # Even a failed replacement must retire the previous answer.
                try:
                    path.unlink(missing_ok=True)
                except OSError as exc:
                    raise APIError("Could not invalidate the previous analysis checkpoint") from exc
            if pending:
                # Take over a disk lookup, keeping its waiters. Never duplicate a live provider call.
                pending.superseded = True
                pending = _Pending(pending.future)
            else:
                lookup = path is not None and not replace and not config.get("refresh")
                pending = _Pending(reading_disk=lookup)
            if not stale:
                _pending[key] = pending

    def publish(value, size, lifetime=None, checkpoint=None):
        global _used
        with _lock:
            if _pending.get(key) is pending and 0 < size <= _budget(config):
                if lifetime is None:
                    lifetime = config.get("cache_ttl_seconds", DEFAULT_CONFIG["cache_ttl_seconds"])
                if checkpoint:
                    temporary, target = checkpoint
                    try:
                        os.replace(temporary, target)
                    except OSError:
                        logger.warning("Could not publish a summary checkpoint")
                _entries[key] = _Entry(value, size, time.monotonic() + lifetime)
                _used += size
                while _used > _budget(config) or len(_entries) > 2048:
                    _discard(next(iter(_entries)))
                if not _timer or lifetime < _timer.interval:
                    _expire()
            pending.future.set_result(value)

    if not owner:
        print_status(f"Reusing {layer}", "INFO", config.get("verbose", False))
        yield pending, None
        return
    try:
        yield pending, publish
    except BaseException as error:
        with _lock:
            if not pending.superseded and not pending.future.done():
                pending.future.set_exception(error)
        raise
    finally:
        with _lock:
            if _pending.get(key) is pending:
                del _pending[key]


def media(config, layer, identity, produce):
    if not config.get("cache_media", True):
        return produce()
    with _claim(config, layer, identity) as (pending, publish):
        if not publish:
            return pending.future.result()
        result = produce()
        publish(result, result.size)
        return result


def _load(path, ttl):
    try:
        with path.open(encoding="utf-8") as file:
            remaining = os.fstat(file.fileno()).st_mtime + ttl - time.time()
            if remaining > 0:
                value = json.load(file)
                if value == {"state": "uncertain"}:
                    return _UNCERTAIN, remaining
                if isinstance(value, str):
                    return value, remaining
    except (OSError, ValueError):
        pass
    return None, 0


def _prune(directory, ttl, budget):
    files = []
    for path in directory.glob("*/*.json"):
        if len(path.parent.name) != 64 or len(path.stem) != 129 or path.stem[64] != "-":
            continue
        with suppress(FileNotFoundError):
            stat = path.stat()
            files.append((stat.st_mtime_ns, stat.st_size, path))
    used = 0
    cutoff = (time.time() - ttl) * 1e9
    for modified, size, path in sorted(files, reverse=True):
        used += size
        if used > budget or modified <= cutoff:
            with _lock, suppress(FileNotFoundError):
                if path.stat().st_mtime_ns == modified:
                    path.unlink()


def _save(path, value, size, ttl, budget, publish):
    temporary = None
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as file:
            temporary = Path(file.name)
            json.dump({"state": "uncertain"} if value is _UNCERTAIN else value, file, ensure_ascii=False)
    except OSError:
        logger.warning("Could not persist a summary checkpoint")
        publish(value, size)
    else:
        publish(value, size, checkpoint=(temporary, path))
        with suppress(OSError):
            _prune(path.parent.parent, ttl, budget)
    finally:
        if temporary:
            with suppress(OSError):
                temporary.unlink(missing_ok=True)


def _answer(value, warning=_REPLAY_WARNING):
    if value is _UNCERTAIN:
        raise UncertainRequest(warning)
    return value


async def analysis(config, identity, produce):
    if not config.get("cache_results", True):
        return await produce()
    key = digest(
        "analysis-v2",
        config.get("base_url"),
        config.get("api_key"),
        config.get("model"),
        config.get("prompt_type"),
        config.get("output_language"),
        config.get("max_output_tokens"),
        identity,
    )
    replace = config.get("regenerate", False)
    path = _checkpoint(config, key)
    with _claim(config, "analysis", key, replace=replace, path=path) as (pending, publish):
        if not publish:
            return _answer(await pending.wait())
        ttl = config.get("cache_ttl_seconds", DEFAULT_CONFIG["cache_ttl_seconds"])
        if pending.reading_disk:
            cached, remaining = await asyncio.to_thread(_load, path, ttl)
            with _lock:
                pending.reading_disk = False
                if not pending.superseded and cached is not None:
                    publish(cached, 1 if cached is _UNCERTAIN else max(1, len(cached.encode())), remaining)
            if pending.superseded:
                return _answer(await pending.wait())
            if cached is not None:
                print_status("Reusing saved analysis", "INFO", config.get("verbose", False))
                return _answer(cached)
        try:
            answer = await produce()
            size = len(answer.encode())
            if config.get("prompt_type") == "Concise Tweets":
                size = max(1, size)
        except UncertainRequest:
            answer, size = _UNCERTAIN, 1
        if path and 0 < size <= _budget(config):
            await asyncio.to_thread(_save, path, answer, size, ttl, _budget(config), publish)
        else:
            publish(answer, size)
        return _answer(answer)


async def scoring(config, provider, payload, produce):
    if not config.get("_reuse_run") or not config.get("cache_results", True):
        return await produce()
    key = digest("jev-v1", provider["base_url"], provider["api_key"], payload)
    with _claim(config, "JEV scores", key) as (pending, publish):
        if not publish:
            return _answer(await pending.wait(), _SCORING_WARNING)
        path = _checkpoint(config, key)
        ttl = config.get("cache_ttl_seconds", DEFAULT_CONFIG["cache_ttl_seconds"])
        if path and not config.get("refresh"):
            marker, remaining = await asyncio.to_thread(_load, path, ttl)
            if marker is _UNCERTAIN:
                publish(marker, 1, remaining)
                raise UncertainRequest(_SCORING_WARNING)
        try:
            result = await produce()
        except UncertainRequest:
            # Scores stay in memory; only the replay guard survives a restart.
            if path:
                await asyncio.to_thread(_save, path, _UNCERTAIN, 1, ttl, _budget(config), publish)
            else:
                publish(_UNCERTAIN, 1)
            raise UncertainRequest(_SCORING_WARNING) from None
        publish(result, len(json.dumps(result)))
        return result
