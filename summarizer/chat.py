"""Chat Completions transport and result policy shared by text and visual summaries."""

import asyncio
import logging
import re
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional

import aiohttp

from .exceptions import APIError, IncompleteSection, ProviderRejected, UncertainRequest
from .openai_responses import _code
from .progress import check_interrupted
from .proxy import get_proxy_url, should_proxy_url

logger = logging.getLogger(__name__)

# 408 and 504 are left out: the provider may have generated (and billed) the answer.
RETRYABLE_STATUSES = frozenset({429, 500, 502, 503, 529})
# Bad key, no credit, no permission, unknown model or endpoint.
REJECTED_STATUSES = frozenset({401, 402, 403, 404})

_STOP_REASONS = {
    "length": "the response reached the output token limit",
    "content_filter": "the provider's content filter stopped the response",
    "error": "a provider error interrupted the response",
}

_WRAPPER_RE = re.compile(r"```(?:json|markdown|md)?[ \t]*\n(.*)\n```", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r" {0,3}(`{3,}|~{3,})(.*)")

_MISSING_INPUT_MAX_CHARS = 500
_QUOTED_RE = re.compile(r'"[^"]*"|“[^”]*”')
_INPUT_REQUEST_RE = re.compile(
    r"\bplease (?:provide|share|paste|send|upload|attach) (?:me )?(?:with )?(?:the|your|a) "
    r"[^.!?\n]{0,40}?\b(?:transcript|text|content|excerpt|input|video)\b",
    re.IGNORECASE,
)
_REQUEST_PURPOSE_RE = re.compile(
    r"\bso (?:that )?i can\b|\band i(?:'ll| will| can)\b|\bfor me to\b"
    r"|\byou(?:'d| would)? (?:like|want) me to\b"
    r"|\bi (?:don't|do not|can't|cannot|didn't) (?:see|have|find|receive)\b"
    r"|\byou (?:haven't|have not|didn't)\b",
    re.IGNORECASE,
)
_BARE_REQUEST_RE = re.compile(
    r"please (?:provide|share|paste|send) (?:me )?(?:with )?(?:the|your|a) "
    r"(?:\w+ )?(?:transcript|text|excerpt)[.!]?",
    re.IGNORECASE,
)


def asks_for_input(text: str) -> bool:
    """Whether the model asked for the source instead of summarizing it."""
    text = text.strip().replace("’", "'")
    if len(text) > _MISSING_INPUT_MAX_CHARS:
        return False
    if _BARE_REQUEST_RE.fullmatch(text):
        return True
    unquoted = _QUOTED_RE.sub("", text)
    return bool(_INPUT_REQUEST_RE.search(unquoted) and _REQUEST_PURPOSE_RE.search(unquoted))


def finish_answer(text: str, finish_reason: Any) -> str:
    """Return a complete answer, or raise IncompleteSection when it was cut off."""
    if not isinstance(text, str):
        raise APIError("The provider returned no text content")
    text = text.strip()
    reason = _STOP_REASONS.get(finish_reason) if isinstance(finish_reason, str) else None
    if reason:
        raise IncompleteSection(text, reason)
    if asks_for_input(text):
        raise APIError("The model requested missing input")
    return text


def mark_incomplete(text: str, label: str, reason: str) -> str:
    """Append the visible gap marker to whatever text a section produced."""
    text = text.strip()
    fence = ""
    for line in text.splitlines():
        match = _FENCE_RE.match(line)
        if match and not fence:
            fence = match[1]
        elif match and match[1].startswith(fence) and not match[2].strip():
            fence = ""
    if fence:
        text += f"\n{fence}"  # otherwise the marker and later sections render as code
    reason = " ".join(reason.replace("[", "(").replace("]", ")").split())
    marker = f"[Incomplete: {label}: {reason}]"
    return f"{text}\n\n{marker}" if text else marker


def _unwrap_fence(content: str) -> str:
    """Remove a fence around the whole answer, never one that belongs to its content."""
    wrapper = _WRAPPER_RE.fullmatch(content)
    if not wrapper:
        return content
    inside = False
    for line in wrapper[1].splitlines():
        line = line.strip()
        if not line.startswith("```"):
            continue
        if inside:
            inside = line != "```"
        elif line == "```":
            return content  # the first fence closed here, so it was not a wrapper
        else:
            inside = True
    return content if inside else wrapper[1].strip()


def parse_response_content(response: Dict[str, Any], base_url: str) -> str:
    """
    Parse response content from API, handling provider-specific formatting.

    Args:
        response: Raw API response
        base_url: API base URL for provider detection

    Returns:
        Cleaned content string. Missing or non-text content is invalid.
    """
    try:
        content = response["choices"][0]["message"].get("content")
    except (KeyError, IndexError, TypeError, AttributeError):
        raise APIError("API returned an invalid response") from None
    if not isinstance(content, str):
        raise APIError("The provider returned no text content")
    content = content.strip()

    # Handle Perplexity's chain-of-thought reasoning
    if "perplexity" in base_url.lower():
        content = _unwrap_fence(content.rpartition("</think>")[2].strip())

    return content


def _status_error(status: Any, body: Any) -> APIError:
    """Describe a failure by status and code. Provider messages can echo private input."""
    error = body.get("error") if isinstance(body, dict) else None
    error = error if isinstance(error, dict) else {}
    code = _code(error.get("code"))
    if code == "unknown":
        code = _code(error.get("type"))
    detail = f"HTTP {status}" + (f": {code}" if code != "unknown" else "")
    message = f"API request failed ({detail})"
    metadata = error.get("metadata")
    # OpenRouter also answers 403 when moderation flags one particular input.
    flagged = isinstance(metadata, dict) and "flagged_input" in metadata
    if status in (408, 504):
        return UncertainRequest(message)
    if (status in REJECTED_STATUSES and not flagged) or code == "insufficient_quota":
        return ProviderRejected(message)
    return APIError(message)


def _parse_answer(result: Any, base_url: str) -> str:
    if not isinstance(result, dict):
        raise APIError("API returned an invalid response")
    if result.get("error") and not result.get("choices"):
        # Sent with HTTP 200 once generation has started, so it is never replayed.
        error = result["error"]
        code = error.get("code") if isinstance(error, dict) else None
        raise _status_error(code if isinstance(code, int) else 200, result)

    content = parse_response_content(result, base_url)
    content = finish_answer(content, result["choices"][0].get("finish_reason"))
    citations = result.get("citations")
    if content and isinstance(citations, list) and citations:
        content += "\n\nSources:\n" + "\n".join(
            f"{index}. {citation}" for index, citation in enumerate(citations, start=1)
        )
    return content


@asynccontextmanager
async def _open_session(config: Dict):
    shared = config.get("_http_session")
    if shared is not None:
        yield shared
    else:
        async with aiohttp.ClientSession() as session:
            yield session


async def request_chat(
    config: Dict, payload: Dict[str, Any], *, timeout: float, max_retries: int
) -> str:
    """
    POST a Chat Completions payload and return the finished answer.

    Only failures known to precede generation are retried: transient HTTP statuses
    and connections that never opened.

    Raises:
        ProviderRejected: The provider refuses every request with this configuration
        IncompleteSection: The answer was cut off; carries the partial text
        APIError: Any other failure
    """
    base_url = config["base_url"].rstrip("/")
    url = f"{base_url}/chat/completions"
    proxy = get_proxy_url(should_proxy_url(url, bool(config.get("use_proxy", False))), url)
    headers = {"Authorization": f"Bearer {config['api_key']}"}

    async with _open_session(config) as session:
        for attempt in range(1, max_retries + 1):
            check_interrupted()
            result: Optional[Any] = None
            try:
                async with session.post(
                    url,
                    headers=headers,
                    json=payload,
                    proxy=proxy,
                    timeout=aiohttp.ClientTimeout(total=timeout),
                    allow_redirects=False,
                ) as response:
                    status = response.status
                    try:
                        result = await response.json(content_type=None)
                    except ValueError:
                        pass  # not JSON
            except asyncio.TimeoutError:
                raise UncertainRequest(
                    f"API request timed out after {timeout:g}s (not retried: it may have been processed)"
                ) from None
            except aiohttp.ClientError as exc:
                error = APIError(f"API request failed ({type(exc).__name__})")
                never_sent = isinstance(exc, aiohttp.ClientConnectorError) and not isinstance(
                    exc, aiohttp.ClientSSLError
                )
                if not never_sent:
                    if isinstance(exc, aiohttp.ClientConnectorError):
                        raise error from None
                    raise UncertainRequest(str(error)) from None
            else:
                if 200 <= status < 300:
                    break
                error = _status_error(status, result)
                if status not in RETRYABLE_STATUSES or isinstance(error, ProviderRejected):
                    raise error

            if attempt == max_retries:
                raise APIError(f"{error} after {max_retries} attempts")
            logger.warning("%s, retrying (attempt %d/%d)", error, attempt, max_retries)
            await asyncio.sleep(2 ** (attempt - 1))
        else:
            raise APIError("No API request attempts configured")

    return _parse_answer(result, base_url)
