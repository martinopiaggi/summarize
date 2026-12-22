import asyncio
import logging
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
from .progress import print_status
from .proxy import get_proxy_url, should_proxy_url

logger = logging.getLogger(__name__)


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

    headers = {"Authorization": f"Bearer {config['api_key']}"}
    proxy = get_proxy_url(should_proxy_url(BASE_URL, config.get("use_proxy", False)), BASE_URL)
    print_status("Uploading video to OpenAI Files", "PROCESSING", config.get("verbose", False))
    async with aiohttp.ClientSession(
        headers=headers, timeout=aiohttp.ClientTimeout(total=600)
    ) as session:
        form = aiohttp.FormData()
        form.add_field("purpose", "user_data")
        form.add_field("expires_after[anchor]", "created_at")
        form.add_field("expires_after[seconds]", "3600")
        with await asyncio.to_thread(path.open, "rb") as video:
            form.add_field("file", video, filename="video.mp4", content_type="video/mp4")
            try:
                async with session.post(
                    f"{BASE_URL}/files", data=form, proxy=proxy, allow_redirects=False
                ) as response:
                    file_id = (await read_json(response)).get("id")
            except asyncio.TimeoutError:
                raise OpenAIError("OpenAI video upload timed out") from None
            except aiohttp.ClientError as exc:
                raise OpenAIError(f"OpenAI video upload failed: {type(exc).__name__}") from None
        if not file_id:
            raise APIError("OpenAI upload returned no file ID")

        try:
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
        finally:
            try:
                async with session.delete(
                    f"{BASE_URL}/files/{file_id}", proxy=proxy, timeout=30, allow_redirects=False
                ) as response:
                    if response.status != 404 and not (await read_json(response)).get("deleted"):
                        raise APIError("Deletion not confirmed")
            except (APIError, aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
                logger.warning(
                    "Could not delete OpenAI file (one-hour expiry): %s", type(exc).__name__
                )
