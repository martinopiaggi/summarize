"""Video-to-model requests and ordered, recoverable segment summaries."""

import os
import re

from . import reuse
from .chat import mark_incomplete, request_chat
from .config import DEFAULT_CONFIG
from .exceptions import APIError, ConfigurationError
from .openai_video import summarize_openai_video, uses_openai_files
from .progress import print_status
from .prompts import load_prompt_template


def _visual_prompts(config: dict) -> tuple[str, str]:
    template = load_prompt_template(config.get("prompt_type", DEFAULT_CONFIG["prompt_type"]))
    template = re.sub(
        r"\b(?:video transcript|transcript|input text)\b", "video", template, flags=re.IGNORECASE
    )
    template = re.sub(r"(?:Here is the (?:text|video|input)|Text|Excerpt):\s*\{text\}", "{text}", template)
    prompt = template.format(
        text=(
            "Use the attached video. Describe what is visible, including actions, scene changes and "
            "on-screen text. If there is no dialogue, rely on visual evidence. Do not invent speech, "
            "quotes or references; omit unsupported categories."
        )
    )
    start, end = config.get("visual_segment_start"), config.get("visual_segment_end")
    if start and end:
        prompt = (
            f"This is video segment {config['visual_segment_index']}/{config['visual_segment_total']}, "
            f"covering {start} to {end}. Summarize only this segment, preserving relevant visible text, "
            f"actions, scene changes and any spoken audio.\n\n{prompt}"
        )
    system = "You specialize in video analysis. Answer directly from the attached video."
    language = config.get("output_language")
    if language and str(language).strip().lower() not in ("auto", "none", ""):
        system += f" Always write your response in {language}, regardless of the language of the video."
    return system, prompt


def build_visual_messages(config, data_url):
    system, prompt = _visual_prompts(config)
    return [
        {"role": "system", "content": system},
        {
            "role": "user",
            "content": [
                {"type": "video_url", "video_url": {"url": data_url}},
                {"type": "text", "text": prompt},
            ],
        },
    ]


def _check_base64_payload_size(video_path: str, profile: dict, config: dict) -> None:
    from .visual import check_payload_size

    check_payload_size(os.path.getsize(video_path), profile, config)


def build_visual_payload(config, video_path_or_url, profile):
    from .visual import encode_video_base64

    data_url = video_path_or_url
    if not data_url.startswith(("http://", "https://", "data:")):
        _check_base64_payload_size(data_url, profile, config)
        data_url = encode_video_base64(data_url)
    return {
        "model": config.get("model", ""),
        "messages": build_visual_messages(config, data_url),
        "max_tokens": config.get("max_output_tokens", DEFAULT_CONFIG["max_output_tokens"]),
    }


def validate_provider(config):
    if not config.get("base_url") or not config.get("model"):
        raise ConfigurationError("base_url and model are required for visual mode")
    if "generativelanguage.googleapis.com" in config["base_url"].lower():
        raise ConfigurationError(
            "Direct Google Gemini's OpenAI-compatible endpoint does not support video_url content parts. "
            "Choose a video provider or disable visual mode."
        )
    if config["base_url"] == "litellm":
        raise ConfigurationError("Visual mode requires a video-capable HTTP provider, not LiteLLM")


async def process_video(config: dict, video_path: str, profile: dict, max_retries: int = 3) -> str:
    if uses_openai_files(config):
        return await summarize_openai_video(
            config, video_path, *_visual_prompts(config), max_retries=max_retries
        )
    validate_provider(config)
    payload = build_visual_payload(config, video_path, profile)
    print_status(f"Sending video to {config['model']}", "PROCESSING", config.get("verbose", False))
    return await request_chat(config, payload, timeout=300, max_retries=max_retries)


async def process_video_segments(config: dict, segments: list[dict], profile: dict, max_retries: int = 3):
    from .exceptions import IncompleteSection, ProviderRejected

    results = []
    first_error = None
    stopped = False
    successes = 0
    for segment in segments:
        start, end = segment["timestamp"], segment["end_timestamp"]
        number = f"{segment['index']}/{segment['total']}"
        if stopped:
            results.append((start, f"[Incomplete: segment {number} not attempted]"))
            continue
        job = dict(
            config,
            visual_segment_start=start,
            visual_segment_end=end,
            visual_segment_index=segment["index"],
            visual_segment_total=segment["total"],
        )
        print_status(
            f"Processing visual segment {number} ({start}-{end})", "PROCESSING", config.get("verbose", False)
        )

        async def submit(job=job, path=segment["path"]):
            return await process_video(job, path, profile, max_retries=max_retries)

        try:
            if config.get("_reuse_run"):
                identity = (
                    "segment",
                    segment.get("version"),
                    segment["index"],
                    segment.get("source_start"),
                    segment.get("source_end"),
                    _visual_prompts(job),
                )
                summary = await reuse.analysis(config, identity, submit)
            else:
                summary = await submit()
            if not summary or not summary.strip():
                if config.get("prompt_type") == "Concise Tweets":
                    continue
                raise APIError("Empty video summary")
            results.append((start, summary.strip()))
            successes += 1
        except (APIError, OSError) as exc:
            first_error = first_error or exc
            stopped = isinstance(exc, ProviderRejected)
            partial = exc.text if isinstance(exc, IncompleteSection) else ""
            reason = "truncated" if partial else "failed"
            message = str(exc) if isinstance(exc, APIError) else "could not read video segment"
            results.append((start, mark_incomplete(partial, f"segment {number}", message)))
            successes += bool(partial)
            print_status(f"Segment {number} {reason}: {exc}", "WARNING", config.get("verbose", False))
    if first_error and not successes:
        raise first_error
    if first_error:
        config["incomplete"] = True
    return results
