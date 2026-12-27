"""FastAPI HTTP server for the summarizer package.

Exposes all CLI functionality via a REST API. Auto-generated docs at /docs.
"""

import asyncio
import hashlib
import hmac
import os
import re
import secrets
import stat
import tempfile
import time
from contextlib import suppress
from pathlib import Path
from typing import Annotated, Any, BinaryIO, Dict, List, Literal, Optional
from urllib.parse import quote

from fastapi import FastAPI, Form, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from summarizer import __version__
from summarizer.config import MAX_CHUNK_SIZE, MAX_OUTPUT_TOKENS, MAX_PARALLEL_CALLS, MIN_CHUNK_SIZE
from summarizer.config_file import load_config_file, merge_configs, find_config_file
from summarizer.core import main
from summarizer.jev import resolve_provider
from summarizer.exceptions import ConfigurationError
from summarizer.prompts import get_available_prompts, load_prompt_template
from summarizer.api_utils import (
    build_runtime_config,
    format_output,
    SOURCE_TYPES,
    OUTPUT_FORMATS,
    TRANSCRIPTION_METHODS,
    WHISPER_MODELS,
    DEFAULT_MAX_UPLOAD_MB,
    TEXT_EXTENSIONS,
    has_no_video,
    redact_config_response,
)
from summarizer.output import split_saved_meta
from summarizer.pdf import INSTALL_HINT, PdfExportError, parse_saved_summary, pdf_available, render_pdf
from summarizer.runtime_env import normalize_config_section
from summarizer.sidecars import SIDECAR_CHOICES, SIDECAR_ORDERS

# ──────────────────────────────────────────────────────────────────────────────
# Pydantic models
# ──────────────────────────────────────────────────────────────────────────────

SourceType = Literal[tuple(SOURCE_TYPES)]  # type: ignore[misc]
OutputFormat = Literal[tuple(OUTPUT_FORMATS)]  # type: ignore[misc]
TranscriptionMethod = Literal[tuple(TRANSCRIPTION_METHODS)]  # type: ignore[misc]
WhisperModel = Literal[tuple(WHISPER_MODELS)]  # type: ignore[misc]
Sidecar = Literal[SIDECAR_CHOICES]  # type: ignore[misc]
SidecarOrder = Literal[SIDECAR_ORDERS]  # type: ignore[misc]


class SummaryOptions(BaseModel, extra="forbid"):
    provider: Optional[str] = Field(None, description="Provider name from config")
    prompt_type: Optional[str] = Field(None, description="Summary style")
    chunk_size: Optional[int] = Field(
        None, ge=MIN_CHUNK_SIZE, le=MAX_CHUNK_SIZE, description="Characters per chunk"
    )
    parallel_calls: Optional[int] = Field(
        None, ge=1, le=MAX_PARALLEL_CALLS, description="Concurrent API requests"
    )
    max_tokens: Optional[int] = Field(
        None, ge=1, le=MAX_OUTPUT_TOKENS, description="Max output tokens per chunk"
    )
    language: Optional[str] = Field(None, description="Caption/transcription language")
    output_language: Optional[str] = Field(None, description="Summary output language")
    force_download: bool = Field(False, description="Skip captions, download audio")
    transcription: Optional[TranscriptionMethod] = Field(
        None, description="Cloud Whisper or Local Whisper"
    )
    whisper_model: Optional[WhisperModel] = Field(None, description="Whisper model size")
    speed: Optional[float] = Field(
        None, gt=0.0, le=10.0, description="Playback speed for audio preprocessing or visual-mode video"
    )
    output_format: OutputFormat = Field("markdown", description="markdown, json, or html")
    visual: Optional[bool] = Field(None, description="Send video directly to vision model")
    use_proxy: Optional[bool] = Field(None, description="Route through the configured HTTP proxy")
    api_key: Optional[str] = Field(None, description="Override API key")
    base_url: Optional[str] = Field(None, description="Override API base URL")
    model: Optional[str] = Field(None, description="Override model name")
    cobalt_url: Optional[str] = Field(None, description="Cobalt base URL")
    verbose: bool = Field(False, description="Verbose progress output")
    use_jev_prefiltering: Optional[bool] = None
    jev_provider: Optional[str] = None
    jev_include: Optional[str] = Field(None, max_length=2000)
    jev_exclude: Optional[str] = Field(None, max_length=2000)
    sidecar: Optional[Sidecar] = Field(None, description="External transcript service for video URLs")
    sidecar_order: Optional[SidecarOrder] = Field(
        None, description="fallback: after local transcription fails; first: before it"
    )
    regenerate: bool = Field(
        False, description="Write a new summary, but reuse cached media and transcripts"
    )
    refresh: bool = Field(
        False, description="Ignore everything cached for this source, then cache the new results"
    )


class SummarizeRequest(SummaryOptions):
    source: str = Field(..., description="Video URL or file path")
    type: SourceType = Field("YouTube Video", description="Source type")


class BatchRequest(SummaryOptions):
    sources: List[str] = Field(..., min_length=1, description="List of URLs or file paths")
    type: SourceType = Field("YouTube Video", description="Source type for all items")


class UploadRequest(SummaryOptions):
    file: UploadFile = Field(..., description="Video or text file to summarize")
    type: Optional[SourceType] = Field(None, description="Source type (auto-detected if omitted)")


class SummarizeResponse(BaseModel):
    success: bool
    source: str
    summary: str
    format: str
    model: Optional[str] = None
    prompt_type: Optional[str] = None
    processing_time_seconds: float
    incomplete: bool = Field(
        False, description="Some sections are missing; the summary marks each gap with [Incomplete: ...]"
    )
    error: Optional[str] = None
    error_type: Optional[str] = None


class BatchResult(BaseModel):
    source: str
    success: bool
    summary: Optional[str] = None
    error: Optional[str] = None
    error_type: Optional[str] = None
    processing_time_seconds: float
    model: Optional[str] = None
    prompt_type: Optional[str] = None
    incomplete: bool = Field(
        False, description="Some sections are missing; the summary marks each gap with [Incomplete: ...]"
    )


class BatchResponse(BaseModel):
    success_count: int
    incomplete_count: int = Field(0, description="Successful results with missing sections")
    total_count: int
    results: List[BatchResult]
    overall_processing_time_seconds: float


class PdfRequest(BaseModel):
    markdown: str = Field(
        ...,
        min_length=1,
        max_length=2_000_000,
        description="Summary Markdown, e.g. the summary field of /summarize (a saved summary's header is understood too)",
    )
    title: Optional[str] = Field(None, max_length=300, description="Title; default: the summary's own, else the source")
    source: Optional[str] = Field(None, max_length=2000, description="Source URL or file name shown under the title")
    prompt_type: Optional[str] = Field(None, max_length=200, description="Summary style shown above the title")
    model: Optional[str] = Field(None, max_length=200, description="Model shown under the title")


class ProviderInfo(BaseModel):
    name: str
    base_url: Optional[str] = None
    model: Optional[str] = None
    chunk_size: Optional[int] = None


class ConfigResponse(BaseModel):
    default_provider: Optional[str] = None
    providers: Dict[str, Any]
    defaults: Dict[str, Any]
    config_file_path: Optional[str] = None


# ──────────────────────────────────────────────────────────────────────────────
# Config helpers
# ──────────────────────────────────────────────────────────────────────────────

_SCOPE_KEY = secrets.token_bytes(32)


def _scope_key(config: dict) -> bytes:
    persist_results = config["cache_results"] and config["cache_results_persist"]
    transcript_dir = config["cache_transcript_dir"]
    persist_transcripts = config["cache_transcript"] and (transcript_dir or config["cache_transcript_persist"])
    if not (persist_results or persist_transcripts):
        return _SCOPE_KEY

    if persist_results or not transcript_dir:
        directory = Path(config.get("output_dir") or "summaries") / ".cache"
    else:
        directory = Path(transcript_dir)

    path = directory / ".http-scope-key"
    try:
        if not path.exists():
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            # Publish a complete, private key without replacing a concurrent worker's winner.
            with tempfile.NamedTemporaryFile(dir=directory) as temporary:
                temporary.write(secrets.token_bytes(32))
                temporary.flush()
                with suppress(FileExistsError):
                    os.link(temporary.name, path)

        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or (
            os.name == "posix" and (info.st_uid != os.geteuid() or info.st_mode & 0o077)
        ):
            raise ConfigurationError("The HTTP cache scope key must be a private, server-owned file")
        with path.open("rb") as file:
            if not os.path.samestat(info, os.fstat(file.fileno())):
                raise ConfigurationError("HTTP cache scope key changed during read")
            key = file.read(33)
        if len(key) != 32:
            raise ConfigurationError("Invalid HTTP cache scope key")
        return key
    except OSError as exc:
        # Falling back to a new identity could replay a previously billed generation.
        raise ConfigurationError("Cannot access the persistent HTTP cache scope key") from exc


def _cache_scope(request: Request, response: Response, config: dict) -> str:
    credentials = request.headers.get("authorization")
    if credentials:
        identity = "authorization:" + credentials
    else:
        token = request.cookies.get("summarize_session")
        if not token or not re.fullmatch(r"[a-f0-9]{64}", token):
            token = secrets.token_hex(32)
            root_path = quote(request.scope.get("root_path", "").rstrip("/"))
            response.set_cookie(
                "summarize_session", token, httponly=True, samesite="strict",
                secure=request.url.scheme == "https", path=f"{root_path}/summarize",
            )
        identity = "session:" + token
    return "http:" + hmac.new(_scope_key(config), identity.encode(), hashlib.sha256).hexdigest()


def _merge_request_config(req: SummaryOptions, request: Request, response: Response) -> tuple[dict, str]:
    """Read summarizer.yaml once and validate the settings shared by every source of a request."""
    overrides = req.model_dump(
        exclude={
            "source", "sources", "type", "file", "output_format", "verbose", "force_download",
            "regenerate", "refresh",
        },
        exclude_none=True,
    )
    file_config = load_config_file()
    merged = merge_configs(file_config, overrides)
    if merged.get("visual") and merged.get("use_jev_prefiltering"):
        merged["_providers"] = file_config.get("providers", {})

    if not merged.get("base_url") or not merged.get("model"):
        prov = overrides.get("provider")
        if prov:
            raise ConfigurationError(
                f"Provider '{prov}' not found in config file (or the provider section is missing base_url/model). "
                f"Check your summarizer.yaml or set base_url + model directly."
            )
        raise ConfigurationError(
            "base_url and model are required. Either use a named 'provider' that exists in summarizer.yaml, "
            "or provide base_url and model explicitly."
        )
    load_prompt_template(merged["prompt_type"])
    return merged, _cache_scope(request, response, merged)


def _run_summary(
    req: SummaryOptions,
    merged: dict,
    source: str,
    source_type: str,
    cache_scope: str,
    *,
    display_name: str | None = None,
    cache_source_id: str | None = None,
) -> SummarizeResponse:
    """Summarize one source with already merged settings. Blocking: call it from a worker thread."""
    started = time.monotonic()
    name = display_name or source
    try:
        config = build_runtime_config(
            merged=merged,
            source=source,
            type_of_source=source_type,
            verbose=req.verbose,
            force_download=req.force_download,
        )
        # Set here rather than merged, so neither the request nor the YAML can choose a scope or identity.
        config.update(
            cache_scope=cache_scope,
            cache_source_id=cache_source_id,
            regenerate=req.regenerate,
            refresh=req.refresh,
        )
        if config.get("visual") and has_no_video(source, source_type):
            config["visual"] = False
            config["jev_provider_config"] = resolve_provider(config, merged.get("_providers", {}))
        summary = main(config)
        metadata = {key: config.get(key) for key in ("model", "prompt_type")}
        if req.output_format == "json":
            metadata.update(incomplete=bool(config.get("incomplete")), sections=config.get("sections", []))
        return SummarizeResponse(
            success=True,
            source=name,
            summary=format_output(summary, name, req.output_format, metadata),
            format=req.output_format,
            model=config.get("model"),
            prompt_type=config.get("prompt_type"),
            incomplete=bool(config.get("incomplete")),
            processing_time_seconds=round(time.monotonic() - started, 2),
        )
    except Exception as exc:
        return _error_response(name, req.output_format, time.monotonic() - started, exc)


def _summarize_source(req: SummarizeRequest, request: Request, response: Response) -> SummarizeResponse:
    started = time.monotonic()
    try:
        merged, cache_scope = _merge_request_config(req, request, response)
    except Exception as exc:
        return _error_response(req.source, req.output_format, time.monotonic() - started, exc)
    return _run_summary(req, merged, req.source, req.type, cache_scope)


def _save_upload(upload: BinaryIO, path: Path) -> str:
    """Copy an upload to path and return the SHA-256 of its bytes."""
    digest = hashlib.sha256()
    with path.open("wb") as target:
        while chunk := upload.read(1024 * 1024):
            digest.update(chunk)
            target.write(chunk)
    return digest.hexdigest()


def _summarize_upload(req: UploadRequest, request: Request, response: Response) -> SummarizeResponse:
    started = time.monotonic()
    filename = req.file.filename or "upload"
    ext = Path(filename).suffix.lower()
    source_type = req.type or ("TXT" if ext in TEXT_EXTENSIONS else "Local File")
    try:
        merged, cache_scope = _merge_request_config(req, request, response)  # validate before copying
        with tempfile.TemporaryDirectory(prefix="summarizer_upload_") as folder:
            path = Path(folder, "upload" + ext)
            digest = _save_upload(req.file.file, path)
            return _run_summary(
                req, merged, str(path), source_type, cache_scope,
                display_name=filename,
                # The same bytes read as text or as media give different transcripts.
                cache_source_id=f"upload:{source_type}:{digest}",
            )
    except Exception as exc:
        return _error_response(filename, req.output_format, time.monotonic() - started, exc)


def _with_normalized_keys(section: dict | None) -> dict:
    return {**(section or {}), **normalize_config_section(section)}


def _pdf_filename(source: Optional[str]) -> str:
    """An ASCII name for Content-Disposition, e.g. watch_20260101_120000.pdf."""
    stem = (source or "").split("?")[0].rstrip("/\\")
    stem = re.split(r"[\\/]", stem)[-1].rsplit(".", 1)[0] if stem else ""
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")[:60] or "summary"
    return f"{stem}_{time.strftime('%Y%m%d_%H%M%S')}.pdf"


def _error_response(
    source: str,
    output_format: str,
    elapsed: float,
    exc: Exception,
) -> SummarizeResponse:
    """Build a structured error response."""
    return SummarizeResponse(
        success=False,
        source=source,
        summary="",
        format=output_format,
        error=str(exc),
        error_type=exc.__class__.__name__,
        processing_time_seconds=round(elapsed, 2),
    )


# ──────────────────────────────────────────────────────────────────────────────
# FastAPI app factory
# ──────────────────────────────────────────────────────────────────────────────

def create_app(allow_origins: Optional[List[str]] = None) -> FastAPI:
    """Create the FastAPI application with configurable CORS origins.

    If ``allow_origins`` is not provided, origins are read from the
    ``SUMMARIZER_CORS_ORIGINS`` environment variable.
    """
    application = FastAPI(
        title="Summarize API",
        description="Transcribe and summarize videos from any source using any OpenAI-compatible LLM.",
        version=__version__,
    )

    if allow_origins is None:
        origins_env = os.getenv("SUMMARIZER_CORS_ORIGINS", "")
        if origins_env == "*":
            allow_origins = ["*"]
        else:
            allow_origins = [o.strip() for o in origins_env.split(",") if o.strip()]

    if allow_origins:
        # Credentials cannot be used with wildcard origins.
        allow_credentials = "*" not in allow_origins
        application.add_middleware(
            CORSMiddleware,
            allow_origins=allow_origins,
            allow_credentials=allow_credentials,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    @application.get("/health")
    async def health() -> Dict[str, str]:
        """Health check endpoint."""
        return {"status": "ok", "service": "summarize"}

    @application.get("/providers")
    async def providers() -> List[ProviderInfo]:
        """List all configured providers from summarizer.yaml."""
        # asyncio's executor, because long summaries can fill the thread pool that runs them.
        file_config = await asyncio.to_thread(load_config_file)
        result = []
        for name, section in (file_config.get("providers") or {}).items():
            cfg = normalize_config_section(section)
            result.append(ProviderInfo(
                name=name,
                base_url=cfg.get("base_url"),
                model=cfg.get("model"),
                chunk_size=cfg.get("chunk_size"),
            ))
        return result

    @application.get("/prompts")
    async def prompts() -> List[str]:
        """List all available summary prompt types."""
        return get_available_prompts()

    @application.get("/config")
    async def config() -> ConfigResponse:
        """Get the active merged configuration (sensitive keys redacted).

        Settings keep their spelling in summarizer.yaml and also appear under their snake_case name.
        """
        file_config = await asyncio.to_thread(load_config_file)
        safe_config = redact_config_response(file_config)
        defaults = _with_normalized_keys(safe_config.get("defaults"))
        providers_cfg = {
            name: _with_normalized_keys(section)
            for name, section in (safe_config.get("providers") or {}).items()
        }
        default_provider = safe_config.get("default_provider")
        config_path = await asyncio.to_thread(find_config_file)
        return ConfigResponse(
            default_provider=default_provider,
            providers=providers_cfg,
            defaults=defaults,
            config_file_path=config_path.as_posix() if config_path else None,
        )

    @application.post("/summarize", response_model=SummarizeResponse)
    async def summarize(req: SummarizeRequest, request: Request, response: Response) -> SummarizeResponse:
        """Summarize a video from a URL or file path."""
        return await run_in_threadpool(_summarize_source, req, request, response)

    @application.post("/summarize/upload", response_model=SummarizeResponse)
    async def summarize_upload(
        req: Annotated[UploadRequest, Form(media_type="multipart/form-data")],
        request: Request,
        response: Response,
    ) -> SummarizeResponse:
        """Summarize an uploaded video, audio or text file."""
        if (req.file.size or 0) > DEFAULT_MAX_UPLOAD_MB * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds maximum upload size of {DEFAULT_MAX_UPLOAD_MB} MB",
            )
        return await run_in_threadpool(_summarize_upload, req, request, response)

    @application.post(
        "/pdf",
        summary="Print a summary as PDF",
        response_class=Response,
        responses={
            200: {"content": {"application/pdf": {}}, "description": "The printable PDF"},
            500: {"description": "Typst could not lay out the document"},
            501: {"description": "The pdf extra is not installed on the server"},
        },
    )
    async def pdf(req: PdfRequest) -> Response:
        """Lay out a summary as a printable PDF, in the layout set by the pdf: block of summarizer.yaml."""
        if not pdf_available():
            raise HTTPException(status_code=501, detail=INSTALL_HINT)
        text, metadata = split_saved_meta(req.markdown)
        body, saved_source, generated_at = parse_saved_summary(text)
        source = req.source or saved_source
        try:
            file_config = await asyncio.to_thread(load_config_file)
            data = await run_in_threadpool(
                render_pdf,
                body,
                title=req.title,
                source=source,
                style=req.prompt_type or metadata.get("style"),
                model=req.model or metadata.get("model"),
                generated_at=generated_at,
                settings=file_config.get("pdf"),
            )
        except (ConfigurationError, PdfExportError) as exc:
            raise HTTPException(status_code=500, detail=str(exc))
        return Response(
            content=data,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{_pdf_filename(source)}"'},
        )

    @application.post("/summarize/batch", response_model=BatchResponse)
    async def summarize_batch(req: BatchRequest, request: Request, http_response: Response) -> BatchResponse:
        """Summarize multiple sources in one request.

        Each source is processed sequentially. Results are returned in the same
        order as the input sources list. All of them use the settings read when
        the request starts.
        """
        overall_start = time.monotonic()
        config_error = None
        try:
            merged, cache_scope = await run_in_threadpool(_merge_request_config, req, request, http_response)
        except Exception as exc:
            config_error = exc
        results = []
        for source in req.sources:
            if config_error is not None:
                response = _error_response(source, req.output_format, 0.0, config_error)
            else:
                response = await run_in_threadpool(_run_summary, req, merged, source, req.type, cache_scope)
            results.append(BatchResult(
                source=source,
                success=response.success,
                summary=response.summary if response.success else None,
                error=response.error,
                error_type=response.error_type,
                processing_time_seconds=response.processing_time_seconds,
                model=response.model,
                prompt_type=response.prompt_type,
                incomplete=response.incomplete,
            ))

        success_count = sum(1 for r in results if r.success)
        overall_elapsed = time.monotonic() - overall_start

        return BatchResponse(
            success_count=success_count,
            incomplete_count=sum(1 for r in results if r.incomplete),
            total_count=len(req.sources),
            results=results,
            overall_processing_time_seconds=round(overall_elapsed, 2),
        )

    return application


# Default app instance used by uvicorn and production imports.
app = create_app()
