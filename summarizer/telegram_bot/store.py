"""Per-chat preferences and unfinished jobs, persisted as small JSON files.

Only values a chat changed are stored; everything else falls back to
summarizer.yaml, so editing the YAML still changes every chat's defaults.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

CHAT_SETTING_KEYS = (
    "provider",
    "prompt_type",
    "output_language",
    "language",
    "visual",
    "force_download",
    "attach_markdown",
)


class ChatSettingsStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._chats: Dict[str, Dict[str, Any]] = self._load()

    def _load(self) -> Dict[str, Dict[str, Any]]:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as exc:
            logger.warning("Ignoring unreadable chat settings %s: %s", self.path, exc)
            return {}
        chats = raw.get("chats") if isinstance(raw, dict) else None
        if not isinstance(chats, dict):
            return {}
        return {
            str(chat_id): {k: v for k, v in values.items() if k in CHAT_SETTING_KEYS}
            for chat_id, values in chats.items()
            if isinstance(values, dict)
        }

    def get(self, chat_id: int) -> Dict[str, Any]:
        with self._lock:
            return dict(self._chats.get(str(chat_id), {}))

    def update(self, chat_id: int, **changes: Any) -> Dict[str, Any]:
        """Set values for a chat; ``None`` restores the summarizer.yaml default."""
        unknown = set(changes) - set(CHAT_SETTING_KEYS)
        if unknown:
            raise KeyError(f"Unknown chat setting: {', '.join(sorted(unknown))}")
        with self._lock:
            settings = dict(self._chats.get(str(chat_id), {}))
            for key, value in changes.items():
                if value is None:
                    settings.pop(key, None)
                else:
                    settings[key] = value
            if settings:
                self._chats[str(chat_id)] = settings
            else:
                self._chats.pop(str(chat_id), None)
            self._save()
            return dict(settings)

    def reset(self, chat_id: int) -> None:
        with self._lock:
            if self._chats.pop(str(chat_id), None) is not None:
                self._save()

    def _save(self) -> None:
        """Write atomically; on failure keep the settings in memory and log."""
        _write_json(self.path, {"version": 1, "chats": self._chats}, "chat settings")


class JobJournal:
    """Unfinished jobs on disk, so a restart can say what it interrupted.

    It holds only the IDs needed to answer in the right place, never the
    source: interrupted jobs are reported, not run again.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        # Update ID -> last accepted source number. Jobs can finish and disappear
        # before the rest of their update is dispatched or confirmed by Telegram.
        self._accepted: Dict[str, int] = {}

    def load(self) -> Dict[str, Dict[str, Any]]:
        """Entries left behind by the previous run, by job ID."""
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as exc:
            logger.warning("Ignoring unreadable job journal %s: %s", self.path, exc)
            return {}
        jobs = raw.get("jobs") if isinstance(raw, dict) else None
        if not isinstance(jobs, dict):
            return {}
        with self._lock:
            accepted = raw.get("accepted")
            if isinstance(accepted, dict):
                self._accepted = {
                    key: number for key, number in accepted.items()
                    if key.isdecimal() and isinstance(number, int) and number > 0
                }
            self._jobs = {
                job_id: entry
                for job_id, entry in jobs.items()
                if re.fullmatch(r"[0-9a-f]+", job_id) and isinstance(entry, dict) and entry.get("chat_id")
            }
            return dict(self._jobs)

    def accepted(self, update_id: int, source_number: int) -> bool:
        with self._lock:
            return source_number <= self._accepted.get(str(update_id), 0)

    def confirm(self, offset: Optional[int]) -> None:
        """Forget receipts only after Telegram accepts the offset."""
        if offset is None:
            return
        with self._lock:
            confirmed = [key for key in self._accepted if int(key) < offset]
            for key in confirmed:
                del self._accepted[key]
            if confirmed:
                self._save()

    def put(
        self, job_id: str, entry: Dict[str, Any], update_id: Optional[int] = None, source_number: int = 0
    ) -> None:
        with self._lock:
            if update_id is None:
                self._jobs[job_id] = entry
                self._save()
                return
            # Publish the receipt and the interruption record in one atomic write,
            # before the worker can take the job. Do not accept it on write failure.
            jobs = {**self._jobs, job_id: entry}
            accepted = {**self._accepted, str(update_id): source_number}
            if not _write_json(self.path, {"version": 1, "jobs": jobs, "accepted": accepted}, "the job journal"):
                raise OSError("Could not record the Telegram job")
            self._jobs, self._accepted = jobs, accepted

    def remove(self, job_id: str) -> None:
        with self._lock:
            if self._jobs.pop(job_id, None) is not None:
                self._save()

    def _save(self) -> None:
        _write_json(self.path, {"version": 1, "jobs": self._jobs, "accepted": self._accepted}, "the job journal")


def _write_json(path: Path, data: Dict[str, Any], what: str) -> bool:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
        return True
    except OSError as exc:
        logger.warning("Could not save %s to %s: %s", what, path, exc)
        return False
