import asyncio
import re

import aiohttp

from .config import DEFAULT_CONFIG
from .exceptions import APIError, IncompleteSection, ProviderRejected, UncertainRequest
from .progress import check_interrupted

BASE_URL = "https://api.openai.com/v1"
ASTRA_MODEL = "gpt-6.3-astra"


class OpenAIError(APIError):
    def __init__(self, message: str, *, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable


def uses_responses(config: dict) -> bool:
    base_url = (config.get("base_url") or "").rstrip("/")
    return base_url == BASE_URL and config.get("model") == ASTRA_MODEL


def _code(value: object) -> str:
    # Provider messages can echo credentials or transcript text. Only expose codes.
    if isinstance(value, str) and re.fullmatch(r"[a-z0-9_]{1,64}", value):
        return value
    return "unknown"


async def read_json(response: aiohttp.ClientResponse, *, generation: bool = True) -> dict:
    try:
        data = await response.json()
    except (aiohttp.ContentTypeError, ValueError):
        data = None
    if not 200 <= response.status < 300:
        error = data.get("error") if isinstance(data, dict) else None
        error = error if isinstance(error, dict) else {}
        code = _code(error.get("code") or error.get("type"))
        message = f"OpenAI {response.url.path} HTTP {response.status}: {code}"
        if generation and response.status in (408, 504):
            raise UncertainRequest(message)
        if response.status in (401, 402, 403) or (
            response.status == 404 and code != "file_not_found"
        ) or code in ("insufficient_quota", "model_not_found"):
            raise ProviderRejected(message)
        raise OpenAIError(message, retryable=response.status in (429, 500, 502, 503))
    if not isinstance(data, dict):
        raise OpenAIError("OpenAI returned an invalid response")
    return data


def _summary(result: dict) -> str:
    from .chat import finish_answer

    status = _code(result.get("status"))
    try:
        parts = [
            part["text"]
            for item in result.get("output", [])
            if item.get("type") == "message"
            for part in item.get("content", [])
            if part.get("type") == "output_text"
        ]
        text = "\n".join(parts).strip()
    except (AttributeError, TypeError, KeyError):
        raise OpenAIError("OpenAI returned an invalid response") from None
    if status != "completed":
        details = result.get("incomplete_details") or result.get("error")
        details = details if isinstance(details, dict) else {}
        reason = _code(details.get("reason") or details.get("code"))
        message = f"OpenAI response {status}: {reason}"
        if status == "incomplete":
            raise IncompleteSection(text, message)
        raise OpenAIError(message)
    if not parts:
        raise OpenAIError("OpenAI returned no summary text")
    return finish_answer(text, "stop")


async def request_summary(
    session: aiohttp.ClientSession,
    config: dict,
    instructions: str,
    prompt: str | list,
    *,
    proxy: str | None,
    tools: list | None = None,
    max_retries: int = 1,
) -> str:
    payload = {
        "model": config["model"],
        "store": False,
        "max_output_tokens": config.get("max_output_tokens", DEFAULT_CONFIG["max_output_tokens"]),
        "instructions": instructions,
        "input": prompt,
    }
    if tools:
        payload["tools"] = tools
    url = f"{config['base_url'].rstrip('/')}/responses"
    for attempt in range(1, max_retries + 1):
        check_interrupted()
        try:
            async with session.post(
                url, json=payload, proxy=proxy, allow_redirects=False
            ) as response:
                return _summary(await read_json(response))
        except OpenAIError as exc:
            if not exc.retryable or attempt == max_retries:
                raise
        except asyncio.TimeoutError:
            raise UncertainRequest("OpenAI Responses request timed out") from None
        except aiohttp.ClientError as exc:
            # After a connection was established, replaying the POST may double bill.
            if not isinstance(exc, aiohttp.ClientConnectorError):
                raise UncertainRequest(f"OpenAI Responses request failed: {type(exc).__name__}") from None
            if isinstance(exc, aiohttp.ClientSSLError) or attempt == max_retries:
                raise OpenAIError(
                    f"OpenAI Responses request failed: {type(exc).__name__}"
                ) from None
        await asyncio.sleep(2 ** (attempt - 1))
    raise OpenAIError("No OpenAI request attempts configured")
