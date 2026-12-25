"""API interaction functionality for LLM summarization."""
import re
import asyncio
from contextlib import nullcontext
import aiohttp
import logging
from typing import Dict, List, Tuple, Any
from urllib.parse import urlsplit, urlunsplit
from .chat import (
    REJECTED_STATUSES,
    RETRYABLE_STATUSES,
    finish_answer,
    mark_incomplete,
    parse_response_content,  # noqa: F401 - part of this module's public imports
    request_chat,
)
from .config import DEFAULT_CONFIG, MIN_CHUNK_SIZE
from .exceptions import (
    APIError,
    ConfigurationError,
    IncompleteSection,
    ProviderRejected,
    SummarizerError,
    UncertainRequest,
)
from .openai_responses import request_summary, uses_responses
from .progress import ProgressBar, SimpleProgress, print_status
from .proxy import get_proxy_url, should_proxy_url

logger = logging.getLogger(__name__)

# Prompts that tell the model to answer nothing when a section has nothing to say.
EMPTY_ANSWER_PROMPTS = frozenset({"Concise Tweets"})

_SENTENCE_END_RE = re.compile(r"[.!?…][\"'”’)\]]*\s+|[。！？]")
_LAST_WORD_BREAK_RE = re.compile(r"\S\s+(?=\S*\Z)")
_LINE_TIMESTAMP_RE = re.compile(r"^\W?(\d{2}:\d{2}:\d{2})\b", re.MULTILINE)


def _split_paragraph(paragraph: str, limit: int) -> List[str]:
    """Cut an oversized paragraph after a sentence, else a word, else at the limit."""
    pieces = []
    start = 0
    while len(paragraph) - start > limit:
        window = paragraph[start:start + limit]
        sentence_ends = [match.end() for match in _SENTENCE_END_RE.finditer(window)]
        if sentence_ends and sentence_ends[-1] >= limit // 2:
            size = sentence_ends[-1]
        elif paragraph[start + limit].isspace():
            size = limit
        else:
            word_break = _LAST_WORD_BREAK_RE.search(window)
            size = word_break.end() if word_break else limit
        pieces.append(paragraph[start:start + size])
        start += size
    pieces.append(paragraph[start:])
    return pieces


def chunk_text(text: str, chunk_size: int) -> List[str]:
    """
    Split text into chunks while preserving paragraph boundaries.
    Only a paragraph longer than the chunk size is itself split.
    
    Args:
        text: Text to split
        chunk_size: Maximum size of each chunk
        
    Returns:
        List of text chunks
    """
    chunk_size = max(MIN_CHUNK_SIZE, chunk_size)
        
    paragraphs = [
        piece
        for paragraph in text.split('\n')
        for piece in _split_paragraph(paragraph, chunk_size)
    ]
    chunks = []
    current_chunk = []
    current_size = 0
    
    for para in paragraphs:
        para_size = len(para) + 1
        if current_size + para_size > chunk_size and current_chunk:
            chunks.append('\n'.join(current_chunk))
            current_chunk = [para]
            current_size = para_size
        else:
            current_chunk.append(para)
            current_size += para_size
            
    if current_chunk:
        chunks.append('\n'.join(current_chunk))
        
    # Merge small chunks
    merged_chunks = []
    temp_chunk = []
    temp_size = 0
    
    for chunk in chunks:
        if temp_size + len(chunk) < chunk_size/2:
            temp_chunk.append(chunk)
            temp_size += len(chunk)
        else:
            if temp_chunk:
                merged_chunks.append('\n'.join(temp_chunk))
            temp_chunk = [chunk]
            temp_size = len(chunk)
            
    if temp_chunk:
        merged_chunks.append('\n'.join(temp_chunk))
        
    return merged_chunks


def extract_and_clean_chunks(text: str, chunk_size: int) -> List[Tuple[str, str]]:
    """
    Split text into chunks and extract timestamps.
    
    Args:
        text: Text to split
        chunk_size: Maximum size of each chunk
        
    Returns:
        List of (timestamp, chunk_text) tuples
    """
    timestamp_pattern = re.compile(r'(\d{2}:\d{2}:\d{2})')
    chunks = chunk_text(text, chunk_size)
    chunk_data = []
    line_timestamp = ""
    
    for chunk in chunks:
        match = timestamp_pattern.search(chunk)
        # The rest of a split line belongs to the timestamp the line started with.
        timestamp = match.group(1) if match else line_timestamp
        chunk_data.append((timestamp, chunk.strip()))
        line_timestamp = (_LINE_TIMESTAMP_RE.findall(chunk) or [line_timestamp])[-1]
        
    return chunk_data


def _build_messages(chunk: str, template: str, config: Dict) -> List[Dict[str, str]]:
    """Build the messages list for a chunk summarization request."""
    processed_template = template.format(text=chunk.strip())

    system_content = (
        "You are a helpful assistant specializing in video content analysis. "
        "Always provide direct responses based on the given transcript without asking for more content."
    )
    output_language = config.get("output_language")
    if output_language and str(output_language).strip().lower() not in ("auto", "none", ""):
        system_content += (
            f" Always write your response in {output_language}, "
            f"regardless of the language of the transcript."
        )

    return [
        {"role": "system", "content": system_content},
        {"role": "user", "content": processed_template},
    ]


async def _process_chunk_litellm(
    chunk: str,
    template: str,
    config: Dict,
    max_retries: int = 3,
) -> str:
    """Process a single chunk via LiteLLM (supports 100+ providers)."""
    import litellm
    from litellm.exceptions import AuthenticationError, NotFoundError, RateLimitError, Timeout

    messages = _build_messages(chunk, template, config)
    kwargs: Dict[str, Any] = {
        "model": config["model"],
        "messages": messages,
        "max_tokens": config["max_output_tokens"],
        "drop_params": True,
        # The provider SDKs would otherwise replay timed-out generations themselves.
        "max_retries": 0,
    }
    api_key = config.get("api_key")
    if api_key and api_key != "litellm":
        kwargs["api_key"] = api_key

    for attempt in range(1, max_retries + 1):
        try:
            response = await litellm.acompletion(**kwargs)
            break
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            message = f"LiteLLM request failed: {type(exc).__name__}"
            if (
                isinstance(exc, (AuthenticationError, NotFoundError))
                or status in REJECTED_STATUSES
                or "insufficient_quota" in str(exc)
            ):
                raise ProviderRejected(message) from None
            # LiteLLM reports lost connections as 500, so a 500 may have been processed.
            transient = isinstance(exc, RateLimitError) or (
                status in RETRYABLE_STATUSES and status != 500
            )
            if isinstance(exc, Timeout) or status in (408, 500, 504):
                raise UncertainRequest(message) from None
            if not transient:
                raise APIError(message) from None
            if attempt == max_retries:
                raise APIError(f"{message} after {max_retries} attempts") from None
            logger.warning("%s, retrying (attempt %d/%d)", message, attempt, max_retries)
        await asyncio.sleep(2 ** (attempt - 1))
    else:
        raise APIError("No LiteLLM request attempts configured")

    if not response.choices:
        raise APIError("LiteLLM returned an invalid response")
    choice = response.choices[0]
    return finish_answer(choice.message.content, getattr(choice, "finish_reason", None))


async def process_chunk(
    chunk: str,
    template: str,
    config: Dict,
    max_retries: int = 3
) -> str:
    """
    Process a single chunk using the API.

    Args:
        chunk: Text chunk to process
        template: Prompt template with {text} placeholder
        config: Configuration with API details
        max_retries: Number of retry attempts

    Returns:
        Generated summary text, empty when the model had nothing to say

    Raises:
        IncompleteSection: The answer was cut off; carries the partial text
        ProviderRejected: Every other chunk would fail the same way
    """
    if not chunk.strip():
        return ""

    # Use LiteLLM when base_url is "litellm"
    if config.get("base_url") == "litellm":
        return await _process_chunk_litellm(chunk, template, config, max_retries)

    required_keys = ["api_key", "model", "base_url", "max_output_tokens"]
    for key in required_keys:
        if key not in config:
            raise ConfigurationError(f"Missing required config parameter: {key}")

    messages = _build_messages(chunk, template, config)
    if uses_responses(config):
        url = config["base_url"]
        proxy = get_proxy_url(should_proxy_url(url, config.get("use_proxy", False)), url)
        shared = config.get("_openai_session")
        async with (nullcontext(shared) if shared is not None else aiohttp.ClientSession(
            headers={"Authorization": f"Bearer {config['api_key']}"},
            timeout=aiohttp.ClientTimeout(total=600),
        )) as session:
            return await request_summary(
                session,
                config,
                messages[0]["content"],
                messages[1]["content"],
                proxy=proxy,
                max_retries=max_retries,
            )

    data = {
        "model": config["model"],
        "messages": messages,
        "max_tokens": config["max_output_tokens"]
    }

    return await request_chat(config, data, timeout=300, max_retries=max_retries)


async def process_chunks(
    chunks: List[Tuple[str, str]],
    template: str,
    config: Dict
) -> List[Tuple[str, str]]:
    """
    Process all chunks in parallel with rate limiting.
    
    Args:
        chunks: List of (timestamp, chunk_text) tuples
        template: Prompt template
        config: Configuration dictionary
        
    Returns:
        List of (timestamp, summary) tuples. A failed or cut off section keeps its
        place with an "[Incomplete: ...]" marker; one with nothing to say is left out.

    Raises:
        The first section error when no section produced any text
    """
    from .jev import prefilter_chunks

    filtered_chunks = await prefilter_chunks(chunks, config, template)
    if chunks and not filtered_chunks:
        return [("", "No relevant content matched the JEV filter.")]
    chunks = filtered_chunks
    verbose = config.get("verbose", False)
    semaphore = asyncio.Semaphore(config.get("parallel_api_calls", DEFAULT_CONFIG["parallel_api_calls"]))
    completed = [0]  # Using list to allow mutation in nested function

    # Initialize progress
    if verbose:
        progress = ProgressBar(len(chunks), "Processing chunks", 50)
    else:
        progress = SimpleProgress(len(chunks), "Summarizing")
        progress.start()

    rejection = None

    async def summarize(chunk_text: str) -> str:
        nonlocal rejection

        async def produce() -> str:
            if rejection is not None:
                raise rejection
            summary = await process_chunk(chunk_text, template, config)
            if not summary.strip() and config.get("prompt_type") not in EMPTY_ANSWER_PROMPTS:
                raise APIError("the model returned no summary")
            return summary

        async with semaphore:
            try:
                if not config.get("_reuse_run"):
                    return await produce()
                from .reuse import analysis

                identity = ("text", _build_messages(chunk_text, template, config))
                return await analysis(config, identity, produce)
            except ProviderRejected as exc:
                rejection = exc
                raise
            finally:
                completed[0] += 1
                progress.update(completed[0])

    sections = [
        (index, timestamp, text)
        for index, (timestamp, text) in enumerate(chunks, start=1)
        if text.strip()
    ]
    if not sections:
        raise APIError("No valid content chunks to process")

    print_status(f"Processing {len(sections)} chunks using {config.get('model', 'unknown model')}", "PROCESSING", verbose)
    has_text = False
    try:
        outcomes = await asyncio.gather(
            *(summarize(text) for _, _, text in sections), return_exceptions=True
        )

        results = []
        errors = []
        for (index, timestamp, _), outcome in zip(sections, outcomes):
            if isinstance(outcome, Exception):
                reason = str(outcome) if isinstance(outcome, SummarizerError) else type(outcome).__name__
                logger.error("Section %d of %d: %s", index, len(chunks), reason)
                errors.append(outcome)
                partial = outcome.text if isinstance(outcome, IncompleteSection) else ""
                has_text = has_text or bool(partial.strip())
                label = f"section {index} of {len(chunks)}"
                results.append((timestamp, mark_incomplete(partial, label, reason)))
            elif isinstance(outcome, BaseException):
                raise outcome
            elif outcome.strip():
                has_text = True
                results.append((timestamp, outcome))
    finally:
        if not verbose:
            progress.finish(has_text)

    print_status(
        f"Completed processing {len(sections) - len(errors)}/{len(sections)} chunks",
        "WARNING" if errors else "SUCCESS",
        verbose,
    )
    if errors and not has_text:
        raise rejection or errors[0]
    if errors:
        config["incomplete"] = True
    return results


def format_youtube_timestamp(timestamp: str, url: str) -> str:
    """Convert timestamp to YouTube URL format with deep link."""
    try:
        hours, minutes, seconds = map(int, timestamp.split(':'))
    except ValueError:
        return timestamp
    total_seconds = hours * 3600 + minutes * 60 + seconds
    parts = urlsplit(url)
    # The section time replaces any start time the source link already had.
    query = [item for item in parts.query.split("&") if item and item.partition("=")[0] != "t"]
    fragment = "" if parts.fragment.startswith("t=") else parts.fragment
    link = urlunsplit(parts._replace(query="&".join([*query, f"t={total_seconds}"]), fragment=fragment))
    return f"{timestamp} - {link}"


def format_summary_with_timestamps(summaries: List[Tuple[str, str]], config: Dict) -> str:
    """
    Format summaries with appropriate timestamp links.
    
    Args:
        summaries: List of (timestamp, summary) tuples
        config: Configuration dictionary
        
    Returns:
        Formatted summary string
    """
    formatted_pieces = []
    source_url = config.get("source_url_or_path", "")
    is_youtube = config.get("type_of_source") == "YouTube Video"
    
    for timestamp, summary in summaries:
        if timestamp:
            if is_youtube:
                timestamp_text = format_youtube_timestamp(timestamp, source_url)
            else:
                timestamp_text = timestamp
            formatted_pieces.append(f"{timestamp_text}\n\n{summary}")
        else:
            formatted_pieces.append(summary)
            
    return "\n\n".join(formatted_pieces)
