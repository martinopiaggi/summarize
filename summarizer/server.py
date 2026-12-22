"""FastAPI HTTP server for the summarizer package.

Exposes all CLI functionality via a REST API. Auto-generated docs at /docs.
"""

import os
import re
import tempfile
import time
from pathlib import Path
from typing import Annotated, Any, Dict, List, Literal, Optional

from fastapi import FastAPI, Form, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from summarizer.config import MAX_CHUNK_SIZE, MAX_OUTPUT_TOKENS, MAX_PARALLEL_CALLS, MIN_CHUNK_SIZE
from summarizer.config_file import load_config_file, merge_configs, find_config_file
from summarizer.core import main
from summarizer.exceptions import ConfigurationError
from summarizer.prompts import get_available_prompts
from summarizer.api_utils import (
    build_runtime_config,
    format_output,
    SOURCE_TYPES,
    OUTPUT_FORMATS,
    TRANSCRIPTION_METHODS,
    WHISPER_MODELS,
    DEFAULT_MAX_UPLOAD_MB,
    TEXT_EXTENSIONS,
    redact_config_response,
)
from summarizer.pdf import INSTALL_HINT, PdfExportError, parse_saved_summary, pdf_available, render_pdf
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
    error: Optional[str] = None
    error_type: Optional[str] = None


class BatchResult(BaseModel):
    source: str
    success: bool
    summary: Optional[str] = None
    error: Optional[str] = None
    error_type: Optional[str] = None
    processing_time_seconds: float


class BatchResponse(BaseModel):
    success_count: int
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

def _build_runtime_config_from_request(req: SummaryOptions, source: str, source_type: str) -> dict:
    overrides = req.model_dump(
        exclude={"source", "sources", "type", "file", "output_format", "verbose", "force_download"},
        exclude_none=True,
    )
    merged = merge_configs(load_config_file(), overrides)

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

    return build_runtime_config(
        merged=merged,
        source=source,
        type_of_source=source_type,
        verbose=req.verbose,
        force_download=req.force_download,
    )


async def _run_summary(
    req: SummaryOptions, source: str, source_type: str, *, display_name: str | None = None,
) -> SummarizeResponse:
    started = time.monotonic()
    name = display_name or source
    try:
        config = _build_runtime_config_from_request(req, source, source_type)
        summary = await run_in_threadpool(main, config)
        metadata = {key: config.get(key) for key in ("model", "prompt_type")}
        return SummarizeResponse(
            success=True,
            source=name,
            summary=format_output(summary, name, req.output_format, metadata),
            format=req.output_format,
            model=config.get("model"),
            prompt_type=config.get("prompt_type"),
            processing_time_seconds=round(time.monotonic() - started, 2),
        )
    except Exception as exc:
        return _error_response(name, req.output_format, time.monotonic() - started, exc)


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
        version="0.1.0",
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
        file_config = load_config_file()
        providers_cfg = file_config.get("providers", {})
        result = []
        for name, cfg in providers_cfg.items():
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
        """Get the active merged configuration (sensitive keys redacted)."""
        file_config = load_config_file()
        safe_config = redact_config_response(file_config)
        defaults = safe_config.get("defaults", {})
        providers_cfg = safe_config.get("providers", {})
        default_provider = safe_config.get("default_provider")
        config_path = find_config_file()
        return ConfigResponse(
            default_provider=default_provider,
            providers=providers_cfg,
            defaults=defaults,
            config_file_path=config_path.as_posix() if config_path else None,
        )

    @application.post("/summarize", response_model=SummarizeResponse)
    async def summarize(req: SummarizeRequest) -> SummarizeResponse:
        """Summarize a video from a URL or file path."""
        return await _run_summary(req, req.source, req.type)

    @application.post("/summarize/upload", response_model=SummarizeResponse)
    async def summarize_upload(
        req: Annotated[UploadRequest, Form(media_type="multipart/form-data")],
    ) -> SummarizeResponse:
        """Summarize an uploaded video, audio or text file."""
        started = time.monotonic()
        filename = req.file.filename or "upload"
        ext = Path(filename).suffix.lower()
        source_type = req.type or ("TXT" if ext in TEXT_EXTENSIONS else "Local File")
        try:
            with tempfile.TemporaryDirectory(prefix="summarizer_upload_") as folder:
                path = Path(folder, "upload" + ext)
                with path.open("wb") as target:
                    while chunk := await req.file.read(1024 * 1024):
                        if target.tell() + len(chunk) > DEFAULT_MAX_UPLOAD_MB * 1024 * 1024:
                            raise HTTPException(
                                status_code=413,
                                detail=f"File exceeds maximum upload size of {DEFAULT_MAX_UPLOAD_MB} MB",
                            )
                        target.write(chunk)
                return await _run_summary(req, str(path), source_type, display_name=filename)
        except HTTPException:
            raise
        except OSError as exc:
            return _error_response(filename, req.output_format, time.monotonic() - started, exc)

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
        body, saved_source, generated_at = parse_saved_summary(req.markdown)
        source = req.source or saved_source
        try:
            data = await run_in_threadpool(
                render_pdf,
                body,
                title=req.title,
                source=source,
                style=req.prompt_type,
                model=req.model,
                generated_at=generated_at,
                settings=load_config_file().get("pdf"),
            )
        except (ConfigurationError, PdfExportError) as exc:
            raise HTTPException(status_code=500, detail=str(exc))
        return Response(
            content=data,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{_pdf_filename(source)}"'},
        )

    @application.post("/summarize/batch", response_model=BatchResponse)
    async def summarize_batch(req: BatchRequest) -> BatchResponse:
        """Summarize multiple sources in one request.

        Each source is processed sequentially. Results are returned in the same
        order as the input sources list.
        """
        overall_start = time.monotonic()
        results = []
        for source in req.sources:
            response = await _run_summary(req, source, req.type)
            results.append(BatchResult(
                source=source,
                success=response.success,
                summary=response.summary if response.success else None,
                error=response.error,
                error_type=response.error_type,
                processing_time_seconds=response.processing_time_seconds,
            ))

        success_count = sum(1 for r in results if r.success)
        overall_elapsed = time.monotonic() - overall_start

        return BatchResponse(
            success_count=success_count,
            total_count=len(req.sources),
            results=results,
            overall_processing_time_seconds=round(overall_elapsed, 2),
        )

    return application


# Default app instance used by uvicorn and production imports.
app = create_app()
