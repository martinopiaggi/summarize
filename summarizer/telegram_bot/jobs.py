"""Queue and run summarization jobs for the Telegram bot.

Jobs run one at a time on a worker thread through ``summarizer.core.main``,
like every other interface. One worker is deliberate: the local-file handlers
use fixed temp file names, so concurrent runs would overwrite each other.

A finished summary is stored (and saved to history) before it is sent, so a
Telegram failure never costs another model call: "Send again" delivers the rest.
"""

from __future__ import annotations

import logging
import re
import secrets
import shutil
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

from ..exceptions import SummarizerError
from ..output import save_output, saved_markdown
from ..pdf import render_pdf
from ..progress import clear_progress_callback, set_progress_callback
from ..transcript_cache import get_cached_transcript, put_cached_transcript
from .api import TelegramAPI, TelegramError
from .formatting import Footer, build_footer, prepare_markdown
from .options import BotOptions, ensure_private_dir
from .runtime import (
    build_job_config,
    build_restyle_config,
    job_provider,
    load_file_config,
    without_credentials,
)
from .sender import MessageSender, SummaryPart
from .sources import Source, short_url
from .store import ChatSettingsStore, JobJournal
from .ui import format_duration, result_keyboard, short_model, undelivered_keyboard

logger = logging.getLogger(__name__)

MAX_QUEUED_PER_USER = 5
RESULT_TRANSCRIPTS_MAX_CHARS = 50_000_000
SHUTDOWN_REQUEST_TIMEOUT = 5.0

_NOISE = (
    "Starting summarization",
    "API configuration validated",
    "Template loaded",
    "Summarization completed",
    "Finalizing summary output",
)
_ICONS = {"SUCCESS": "✓", "ERROR": "✗", "WARNING": "⚠", "PROCESSING": "›", "INFO": "·"}


@dataclass
class Job:
    chat_id: int
    user_id: int
    source: Source
    reply_to: Optional[int] = None
    thread_id: Optional[int] = None
    restyle_of: Optional["Result"] = None  # repeat this job's settings and transcript...
    prompt_type: str = ""  # ...in this style
    status_message_id: Optional[int] = None
    stage: str = "queued"  # then preparing, running, delivering; or interrupted by a shutdown
    id: str = field(default_factory=lambda: secrets.token_hex(4))

    def describe(self) -> str:
        if self.source.kind == "url":
            return f"🎬 {short_url(self.source.url)}"
        icon = {"voice": "🎙", "audio": "🎵"}.get(self.source.media, "📝" if self.source.is_text else "🎬")
        return f"{icon} {self.source.label}"

    def journal_entry(self) -> Dict[str, Any]:
        return {
            "chat_id": self.chat_id,
            "thread_id": self.thread_id,
            "reply_to": self.reply_to,
            "status_message_id": self.status_message_id,
            "stage": self.stage,
        }


@dataclass
class Result:
    """A finished summary, kept so it can be sent again and its buttons keep working."""

    id: str
    job: Job
    summary: str
    config: Dict[str, Any]  # runtime config without API keys, as it was before the run
    prompt_type: str
    provider: Optional[str] = None
    transcript: Optional[str] = None  # the one this summary was made from
    incomplete: bool = False
    elapsed: float = 0.0
    parts: Optional[List[SummaryPart]] = None  # not delivered yet; None before the first attempt
    footer: Optional[Footer] = None
    undelivered: bool = False
    sending: Any = field(default_factory=threading.Lock, repr=False)
    created: float = field(default_factory=lambda: time.time())


class ResultStore:
    def __init__(self, limit: int = 300):
        self._limit = limit
        self._items: "OrderedDict[str, Result]" = OrderedDict()
        self._lock = threading.Lock()

    def add(self, result: Result) -> None:
        with self._lock:
            self._items[result.id] = result
            chars = sum(len(item.transcript or "") for item in self._items.values())
            while len(self._items) > self._limit or (
                chars > RESULT_TRANSCRIPTS_MAX_CHARS and len(self._items) > 1
            ):
                chars -= len(self._items.popitem(last=False)[1].transcript or "")

    def get(self, result_id: str) -> Optional[Result]:
        with self._lock:
            return self._items.get(result_id)

    def undelivered(self, chat_id: int) -> List[Result]:
        with self._lock:
            return [item for item in self._items.values() if item.undelivered and item.job.chat_id == chat_id]


class JobQueue:
    def __init__(self, run_job: Callable[[Job], None], on_advance: Optional[Callable[[List[Job]], None]] = None):
        self._run_job = run_job
        self._on_advance = on_advance
        self._pending: Deque[Job] = deque()
        self._running: Optional[Job] = None
        self._cond = threading.Condition()
        self._stopped = False
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name="summarize-worker", daemon=True)
        self._thread.start()

    def stop(self) -> Tuple[Optional[Job], List[Job]]:
        """Start no more jobs; returns the running one and those that never started."""
        with self._cond:
            self._stopped = True
            waiting, self._pending = list(self._pending), deque()
            self._cond.notify_all()
            return self._running, waiting

    def join(self, timeout: float) -> None:
        if self._thread:
            self._thread.join(timeout)

    def ahead(self) -> int:
        """Jobs a newly submitted job would wait for."""
        with self._cond:
            return len(self._pending) + (1 if self._running else 0)

    def submit(self, job: Job) -> None:
        with self._cond:
            self._pending.append(job)
            self._cond.notify()

    def count_for_user(self, user_id: int) -> int:
        with self._cond:
            jobs = list(self._pending) + ([self._running] if self._running else [])
            return sum(1 for job in jobs if job.user_id == user_id)

    def cancel(self, chat_id: int, user_id: int) -> List[Job]:
        with self._cond:
            cancelled = [job for job in self._pending if job.chat_id == chat_id and job.user_id == user_id]
            self._pending = deque(job for job in self._pending if job not in cancelled)
            return cancelled

    def snapshot(self):
        with self._cond:
            return self._running, list(self._pending)

    def run_pending(self) -> None:
        """Run everything queued on the calling thread (tests, one-shot use)."""
        while True:
            with self._cond:
                if not self._pending:
                    return
                job = self._pending.popleft()
                self._running = job
            self._execute(job)

    def _loop(self) -> None:
        while True:
            with self._cond:
                while not self._pending and not self._stopped:
                    self._cond.wait()
                if self._stopped:
                    return
                job = self._pending.popleft()
                self._running = job
                waiting = list(self._pending)
            if self._on_advance and waiting:
                self._on_advance(waiting)
            self._execute(job)

    def _execute(self, job: Job) -> None:
        try:
            self._run_job(job)
        except Exception:  # the runner reports errors; never kill the worker
            logger.exception("Job %s crashed", job.id)
        finally:
            with self._cond:
                self._running = None


class StatusReporter:
    """Keeps a job's status message current from a small background thread.

    The pipeline's progress callback only records lines, so it never waits
    on Telegram; edits are throttled to stay well inside rate limits.
    """

    def __init__(self, sender: MessageSender, job: Job, interval: float = 4.0):
        self.sender = sender
        self.job = job
        self.interval = interval
        self.title: List[str] = [job.describe()]
        self._lines: Deque[str] = deque(maxlen=3)
        self._lock = threading.Lock()
        self._dirty = True
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._started = time.monotonic()

    def set_title(self, lines: List[str]) -> None:
        with self._lock:
            self.title = list(lines)
            self._dirty = True

    def progress(self, message: str, status: str = "INFO") -> None:
        text = " ".join(str(message).split())
        if not text or text.startswith(_NOISE):
            return
        with self._lock:
            self._lines.append(f"{_ICONS.get(status, '·')} {text[:200]}")
            self._dirty = True

    def render(self) -> str:
        with self._lock:
            self._dirty = False
            head = f"⏳ Summarizing… {format_duration(time.monotonic() - self._started)}"
            parts = [head, *self.title]
            if self._lines:
                parts += ["", *self._lines]
            return "\n".join(parts)

    def start(self) -> None:
        self._started = time.monotonic()
        self.flush()
        if self._stop.is_set():
            return
        thread = threading.Thread(target=self._loop, name=f"status-{self.job.id}", daemon=True)
        thread.start()
        self._thread = thread

    def flush(self) -> None:
        if self.job.status_message_id and not self._stop.is_set():
            self.sender.edit_plain(self.job.chat_id, self.job.status_message_id, self.render())

    def _loop(self) -> None:
        last_edit = last_typing = time.monotonic()
        while not self._stop.wait(1.0):
            now = time.monotonic()
            if now - last_typing >= 5:
                self.sender.typing(self.job.chat_id, self.job.thread_id)
                last_typing = now
            if (self._dirty and now - last_edit >= self.interval) or now - last_edit >= 15:
                self.flush()
                last_edit = now

    def stop(self) -> None:
        self._stop.set()
        if self._thread and self._thread is not threading.current_thread():
            self._thread.join(timeout=5)


def summary_file(result: Result) -> tuple:
    """(file name, bytes) of a summary in the CLI's saved-markdown format.

    The metadata goes in a comment at the end: readers of saved summaries
    expect the text right after the two header lines.
    """
    text = saved_markdown(result.job.source.label, result.summary, {
        "mode": "visual" if result.config.get("visual") else "transcript",
        "style": result.prompt_type,
        "model": result.config.get("model", ""),
        "generated_at": datetime.fromtimestamp(result.created),
        "incomplete": result.incomplete,
    })
    return f"{_file_stem(result)}.md", text.encode("utf-8")


def pdf_file(result: Result, settings: Optional[Dict[str, Any]] = None) -> tuple:
    """(file name, bytes) of a summary as a printable PDF; raises PdfExportError."""
    data = render_pdf(
        result.summary,
        source=result.job.source.label,
        style=result.prompt_type,
        model=result.config.get("model"),
        generated_at=datetime.fromtimestamp(result.created),
        settings=settings,
    )
    return f"{_file_stem(result)}.pdf", data


def transcript_file(result: Result) -> tuple:
    return f"{_file_stem(result)}_transcript.txt", (result.transcript or "").encode("utf-8")


def _file_stem(result: Result) -> str:
    """Unique per result: many links share a slug ("watch") within one second."""
    created = datetime.fromtimestamp(result.created)
    return f"{_slug(result.job.source)}_{created:%Y%m%d_%H%M%S}_{result.id}"


def _slug(source: Source) -> str:
    if source.kind == "url":
        name = source.url.split("?")[0].rstrip("/").split("/")[-1]
    elif source.kind == "file":
        name = Path(source.label).stem
    else:
        name = "text"
    return re.sub(r"[^\w.-]+", "_", name).strip("._")[:60] or "summary"


def error_text(exc: BaseException) -> str:
    message = str(exc).strip() or exc.__class__.__name__
    if len(message) > 900:
        message = message[:900] + "…"
    return message


class JobRunner:
    def __init__(
        self,
        options: BotOptions,
        api: TelegramAPI,
        sender: MessageSender,
        store: ChatSettingsStore,
        results: ResultStore,
        journal: JobJournal,
        core_main: Optional[Callable[[Dict[str, Any]], str]] = None,
    ):
        self.options = options
        self.api = api
        self.sender = sender
        self.store = store
        self.results = results
        self.journal = journal
        self._stage_lock = threading.Lock()
        self._reporter: Optional[StatusReporter] = None
        if core_main is None:
            from ..core import main as core_main
        self.core_main = core_main

    def run(self, job: Job) -> None:
        reporter = StatusReporter(self.sender, job)
        if not self._enter_stage(job, "preparing", reporter):
            return
        try:
            reporter.start()
            if job.stage == "interrupted":
                return
            result = self._summarize(job, reporter)
            if result and self._enter_stage(job, "delivering"):
                self.deliver(result)
        finally:
            reporter.stop()
            if job.stage != "interrupted":
                self.journal.remove(job.id)

    def _enter_stage(self, job: Job, stage: str, reporter: Optional[StatusReporter] = None) -> bool:
        with self._stage_lock:
            if job.stage == "interrupted":
                return False
            job.stage = stage
            self._reporter = reporter
            self.journal.put(job.id, job.journal_entry())
        return True

    def _check_interrupted(self, job: Job) -> None:
        with self._stage_lock:
            if job.stage == "interrupted":
                raise SummarizerError("Job interrupted during preparation")

    # ── generation ──

    def _summarize(self, job: Job, reporter: StatusReporter) -> Optional[Result]:
        """Run the pipeline and store its result; a failure is reported and returns None."""
        started = time.monotonic()
        # Results keep their job: not clearing this would keep every earlier restyle alive too.
        original, job.restyle_of = job.restyle_of, None
        try:
            chat = self.store.get(job.chat_id)
            file_config = load_file_config(self.options.config_path)
            location = job.source.url or str(self.job_dir(job.id) / job.source.local_name())
            if original:
                provider = original.provider
                config, merged = build_restyle_config(
                    file_config, original.config, provider, location, job.prompt_type
                )
            else:
                provider = job_provider(file_config, chat)
                # Audio and text have no frames to look at.
                overrides = {} if job.source.has_video else {"visual": False}
                config, merged = build_job_config(
                    file_config, chat, location, job.source.type_of_source, overrides
                )
            self._check_interrupted(job)
            config["cache_scope"] = f"telegram:{job.chat_id}"
            if job.source.kind != "url":  # the path is new for every job, the identity is not
                config["cache_source_id"] = job.source.local_name()
            kept_config = without_credentials(config)
            if original and original.transcript and config.get("cache_transcript", True):
                if get_cached_transcript(config)[0] != original.transcript:
                    # Never publish a retained snapshot as the current transcript.
                    # An explicit URL ID is distinct from a URL in the transcript
                    # cache, but keeps the same source identity for analysis reuse.
                    config["cache_source_id"] = job.source.url or f"restyle:{job.source.local_name()}"
                    self._check_interrupted(job)
                    put_cached_transcript(config, original.transcript)

            reporter.set_title(
                [job.describe(), f"{config.get('prompt_type')} · {short_model(config.get('model'))}"
                 + (" · visual" if config.get("visual") else "")]
            )
            if job.source.kind == "file" and config.get("visual"):
                # The media cache owns the downloaded file, not the per-job directory.
                def download_video():
                    self._materialize(job, config, reporter)
                    return location

                config["_download_video"] = download_video
            elif job.source.kind != "url":
                self._materialize(job, config, reporter)

            set_progress_callback(reporter.progress)
            try:
                # Commit to execution under the same lock as interrupt(), after
                # all blocking preparation. Never hold the lock over a provider call.
                if not self._enter_stage(job, "running", reporter):
                    return None
                summary = self.core_main(config)
            finally:
                clear_progress_callback()

            transcript = None
            if not config.get("visual") and config.get("cache_transcript", True):
                transcript = get_cached_transcript({**config, "refresh": False})[0]
            result = Result(
                id=secrets.token_hex(4),
                job=job,
                summary=summary,
                config=kept_config,
                prompt_type=config.get("prompt_type", ""),
                provider=provider,
                transcript=transcript,
                incomplete=bool(config.get("incomplete")),
                elapsed=time.monotonic() - started,
            )
            self.results.add(result)
            if merged.get("keep_history"):
                self._save_to_disk(result, merged.get("output_dir") or "summaries")
            logger.info("Job %s done in %s: %s", job.id, format_duration(result.elapsed), job.source.label)
            return result
        except Exception as exc:
            if not isinstance(exc, SummarizerError):
                logger.exception("Job %s failed", job.id)
            else:
                logger.info("Job %s failed: %s", job.id, exc)
            reporter.stop()
            if self._enter_stage(job, "delivering"):
                self._final_status(
                    job,
                    f"❌ Failed after {format_duration(time.monotonic() - started)}\n"
                    f"{job.describe()}\n\n{error_text(exc)}",
                )
            return None
        finally:
            reporter.stop()
            shutil.rmtree(self.job_dir(job.id), ignore_errors=True)

    def job_dir(self, job_id: str) -> Path:
        """Holds the job's input file, under a path no other job uses."""
        return self.options.work_dir / f"job_{job_id}"

    def _materialize(self, job: Job, config: Dict[str, Any], reporter: StatusReporter) -> None:
        """Put a Telegram file or pasted text where the pipeline expects it.

        A cached transcript skips the download entirely (e.g. Restyle, or the
        same file sent again).
        """
        path = config["source_url_or_path"]
        source = job.source
        if source.kind == "file" and not config.get("visual"):
            if config.get("cache_transcript", True) and not config.get("refresh"):
                if get_cached_transcript(config)[0] is not None:
                    return
        self._check_interrupted(job)
        ensure_private_dir(self.options.work_dir)
        ensure_private_dir(self.job_dir(job.id))
        if source.kind == "text":
            Path(path).write_text(source.text, encoding="utf-8")
            return
        if source.file_size and source.file_size > self.options.max_file_bytes:
            raise SummarizerError(too_big_message(source.file_size, self.options))
        reporter.progress("Downloading the file from Telegram", "PROCESSING")
        reporter.flush()
        self._check_interrupted(job)
        try:
            self.api.download_file(source.file_id, path, max_bytes=self.options.max_file_bytes)
            self._check_interrupted(job)
        except TelegramError as exc:
            if "too big" in exc.description.lower() or "larger than" in exc.description.lower():
                raise SummarizerError(too_big_message(source.file_size, self.options)) from None
            raise SummarizerError(f"Could not download the file from Telegram: {exc.description}") from None

    # ── delivery ──

    def deliver(self, result: Result) -> str:
        """Send what is still missing of a finished summary; returns a short outcome."""
        job = result.job
        if not result.sending.acquire(blocking=False):
            return "Already sending"
        try:
            if result.parts == []:
                return "Already delivered"
            try:
                if result.parts is None:
                    result.footer = build_footer(
                        [
                            result.prompt_type,
                            short_model(result.config.get("model")),
                            format_duration(result.elapsed),
                            "incomplete" if result.incomplete else "",
                        ]
                    )
                    result.parts = self.sender.split_summary(prepare_markdown(result.summary), result.footer)
                self.sender.send_summary(
                    job.chat_id,
                    result.parts,
                    result.footer,
                    reply_to=job.reply_to,
                    thread_id=job.thread_id,
                    reply_markup=result_keyboard(result.id),
                )
            except Exception as exc:
                if not isinstance(exc, TelegramError):
                    logger.exception("Could not send the summary of job %s", job.id)
                else:
                    logger.warning("Could not send the summary of job %s: %s", job.id, exc.description)
                result.undelivered = True
                self._report_undelivered(result, exc)
                return "Not delivered"
            result.undelivered = False
            self.sender.delete(job.chat_id, job.status_message_id)
            if self.store.get(job.chat_id).get("attach_markdown"):
                self._attach_markdown(result)
            return "Sent"
        finally:
            result.sending.release()

    def _report_undelivered(self, result: Result, exc: Exception) -> None:
        if getattr(exc, "ambiguous", False):
            reason = "Telegram did not confirm the last message, so check whether it arrived before sending it again."
        else:
            reason = error_text(exc)
        self._final_status(
            result.job,
            f"📭 The summary is ready, but sending it failed\n{result.job.describe()}\n\n{reason}\n\n"
            "Send again only sends what is missing. It does not run the model.",
            undelivered_keyboard(result.id),
        )

    def _attach_markdown(self, result: Result) -> None:
        job = result.job
        name, data = summary_file(result)
        try:
            self.sender.send_document(job.chat_id, name, data, reply_to=job.reply_to, thread_id=job.thread_id)
        except TelegramError as exc:
            logger.warning("Could not attach the .md file of job %s: %s", job.id, exc.description)
            try:
                self.sender.send_plain(
                    job.chat_id,
                    "⚠️ The .md file may not have been attached. The Markdown button under the summary sends it.",
                    reply_to=job.reply_to,
                    thread_id=job.thread_id,
                )
            except TelegramError:
                logger.warning("Could not report the missing attachment of job %s", job.id)

    def _final_status(self, job: Job, text: str, reply_markup: Optional[Dict[str, Any]] = None) -> None:
        """Turn the status message into the outcome, or post it when that is not possible."""
        if job.status_message_id and self.sender.edit_plain(
            job.chat_id, job.status_message_id, text, reply_markup, retries=2
        ):
            return
        try:
            sent = self.sender.send_plain(
                job.chat_id, text, reply_to=job.reply_to, thread_id=job.thread_id, reply_markup=reply_markup
            )
            job.status_message_id = sent[-1].get("message_id")
        except TelegramError as exc:
            logger.warning("Could not report the outcome of job %s: %s", job.id, exc.description)

    # ── interruptions ──

    def interrupt(self, job: Job) -> bool:
        """Give up on a job at shutdown, unless its summary is already being sent."""
        with self._stage_lock:
            if job.stage == "delivering":
                return False
            was_running, job.stage = job.stage in ("preparing", "running"), "interrupted"
            reporter = self._reporter
        if was_running and reporter:
            reporter.stop()
            shutil.rmtree(self.job_dir(job.id), ignore_errors=True)
        return True

    def report_interrupted(self, entry: Dict[str, Any]) -> bool:
        """Say that a job was lost. It is not run again: the model may already have been paid for it."""
        text = {
            "queued": "⚠️ Not started: the bot was stopped while this was still queued. Send it again to run it.",
            "delivering": "⚠️ The bot was stopped while sending this summary, so part of it may be missing.",
        }.get(
            entry.get("stage"),
            "⚠️ Interrupted: the bot was stopped while summarizing this. "
            "It is not repeated automatically, to avoid paying for it twice. Send it again to run it.",
        )
        chat_id, status_id = entry["chat_id"], entry.get("status_message_id")
        if status_id:
            return self.sender.edit_plain(chat_id, status_id, text, timeout=SHUTDOWN_REQUEST_TIMEOUT)
        try:
            self.sender.send_plain(chat_id, text, reply_to=entry.get("reply_to"), thread_id=entry.get("thread_id"))
        except TelegramError as exc:
            logger.warning("Could not report an interrupted job: %s", exc.description)
            return exc.ambiguous  # it may be there: do not post it twice
        return True

    @staticmethod
    def _save_to_disk(result: Result, output_dir: str) -> None:
        """Same file layout as the CLI and the Streamlit history."""
        try:
            _, data = summary_file(result)
            save_output(output_dir, result.job.source.label, data, ".md")
        except OSError as exc:
            logger.warning("Could not save summary to %s: %s", output_dir, exc)


def too_big_message(size: int, options: BotOptions) -> str:
    size_mb = f"{size / 1024 / 1024:.0f} MB" if size else "This file"
    return (
        f"{size_mb} is over the {options.max_file_mb:g} MB download limit. "
        "Telegram only lets bots download files up to 20 MB: send a link to the video "
        "instead (YouTube, Drive, Dropbox…), or run a local Bot API server "
        "(TELEGRAM_API_URL) to lift the limit."
    )
