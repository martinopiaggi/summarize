"""One validated processing path for CLI, HTTP, Streamlit and Telegram jobs."""

import asyncio
from contextlib import AsyncExitStack

import aiohttp

from . import jev, reuse
from .api import (
    EMPTY_ANSWER_PROMPTS,
    extract_and_clean_chunks,
    format_summary_with_timestamps,
    process_chunks,
)
from .config import DEFAULT_CONFIG, get_api_key, validate_config
from .exceptions import (
    APIError,
    ConfigurationError,
    SummarizerError,
    TranscriptError,
)
from .openai_responses import uses_responses
from .progress import print_status
from .prompts import load_prompt_template
from .sections import Sections
from .transcription import get_transcript


async def _visual(config):
    from . import media_cache, visual, visual_api

    profile = visual.get_visual_profile(config)
    visual_api.validate_provider(config)
    url = visual.resolve_visual_url(config, profile)
    if url:

        async def submit_url():
            return await visual_api.process_video(config, url, profile)

        sections = Sections(config)
        try:
            answer = await reuse.analysis(config, ("url", url, visual_api._visual_prompts(config)), submit_url)
            if not answer.strip() and config.get("prompt_type") not in EMPTY_ANSWER_PROMPTS:
                raise APIError("Empty video summary")
            sections.add(1, "", "video", answer)
        except APIError as exc:
            sections.add(1, "", "video", exc)
        return format_summary_with_timestamps(sections.finish(), config)

    with media_cache.segments(config, profile) as segments:
        summaries = await visual_api.process_video_segments(config, segments, profile)
    return format_summary_with_timestamps(summaries, config)


async def _run(config, template):
    async with AsyncExitStack() as stack:
        stack.enter_context(reuse.job(config))
        if uses_responses(config):
            config["_openai_session"] = await stack.enter_async_context(
                aiohttp.ClientSession(
                    headers={"Authorization": f"Bearer {config['api_key']}"},
                    timeout=aiohttp.ClientTimeout(total=600),
                )
            )
        elif config["base_url"] != "litellm":
            config["_http_session"] = await stack.enter_async_context(aiohttp.ClientSession())
        if config.get("visual"):
            return await _visual(config)

        transcript = get_transcript(config)
        if not transcript or not transcript.strip():
            raise TranscriptError("No transcript content to process")
        chunk_size = config.get("chunk_size", DEFAULT_CONFIG["chunk_size"])
        chunks = extract_and_clean_chunks(transcript, chunk_size)
        if not chunks:
            raise TranscriptError("Failed to create content chunks")
        print_status(
            f"Number of chunks: {len(chunks)} (chunk size: {chunk_size})",
            "INFO",
            config.get("verbose", False),
        )
        summaries = await process_chunks(chunks, template, config)
        return format_summary_with_timestamps(summaries, config)


def main(config: dict) -> str:
    verbose = config.get("verbose", False)
    config["incomplete"] = False
    config["sections"] = []
    try:
        validate_config(config)
        template = load_prompt_template(config.get("prompt_type", DEFAULT_CONFIG["prompt_type"]))
        if jev.enabled(config, template):
            jev.validate_settings(config)
            scorer = config.get("jev_provider_config")
            if not jev.supports_systemone(scorer) or not scorer.get("model"):
                raise ConfigurationError("JEV requires an OpenRouter or TypeSafe scoring provider")
            get_api_key(scorer)
        job = {**DEFAULT_CONFIG, **config, "api_key": get_api_key(config)}
        if str(job.get("cache_scope", "")).startswith("http"):
            job["cache_scope"] = reuse.digest(job["cache_scope"], job["api_key"])
        print_status(f"Starting summarization with {job['model']}", "PROCESSING", verbose)
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            summary = asyncio.run(_run(job, template))
        else:
            # Notebook callers already have an event loop; do not patch it globally.
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=1) as worker:
                summary = worker.submit(asyncio.run, _run(job, template)).result()
        if not summary or not summary.strip():
            if job.get("prompt_type") not in EMPTY_ANSWER_PROMPTS:
                raise APIError("No valid summaries generated")
            summary = "No content matched the requested style."
        config["incomplete"] = job["incomplete"]
        if config["incomplete"]:
            print_status("Partial summary: some sections did not complete", "WARNING", True)
        else:
            print_status("Summarization completed", "SUCCESS", verbose)
        return summary
    except SummarizerError as exc:
        print_status(f"Processing failed: {exc}", "ERROR", verbose)
        raise
    except Exception as exc:
        print_status(f"Processing failed: {exc}", "ERROR", verbose)
        raise SummarizerError(f"Processing failed: {exc}") from exc
