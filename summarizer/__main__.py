"""CLI interface for the summarizer package."""

import argparse
import os
import sys
from pathlib import Path
from typing import List, Optional
from .core import main, CONFIG
from .progress import print_status
from .config_file import (
    load_config_file,
    merge_configs,
    find_config_file,
    create_example_config,
)
from .api_utils import build_runtime_config, format_output, get_file_extension
from .exceptions import ConfigurationError
from .pdf import INSTALL_HINT, PdfExportError, check_settings, parse_saved_summary, pdf_available, render_pdf
from .sidecars import SIDECAR_CHOICES, SIDECAR_ORDERS


def parse_args():
    parser = argparse.ArgumentParser(
        description="Summarize video content from various sources",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Using config file with provider shortcut
  python -m summarizer --source "URL" --provider groq

  # Generate example config file
  python -m summarizer --init-config

  # Traditional usage
  python -m summarizer --source "URL" --base-url "https://api.groq.com/openai/v1" --model "llama-3.3-70b-versatile"

  # Start HTTP API server
  python -m summarizer serve

  # Start the Telegram bot (TELEGRAM_BOT_TOKEN in .env)
  python -m summarizer telegram

  # Summarize straight to a printable PDF, or print a saved summary
  python -m summarizer --source "URL" --output-format pdf
  python -m summarizer pdf summaries/watch_20260101_120000.md
""",
    )

    subparsers = parser.add_subparsers(dest="command")

    # ── Server subcommand ──
    serve_parser = subparsers.add_parser(
        "serve",
        help="Start the HTTP API server",
        description="Start the FastAPI HTTP server for the summarizer API.",
    )
    serve_parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Server host (default: 127.0.0.1)",
    )
    serve_parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Server port (default: 8000)",
    )

    # ── Telegram bot subcommand ──
    telegram_parser = subparsers.add_parser(
        "telegram",
        help="Run the Telegram bot",
        description=(
            "Summarize links, videos, audio and voice messages sent to a Telegram bot. "
            "Flags override the TELEGRAM_* variables from the environment or .env."
        ),
    )
    telegram_parser.add_argument("--token", help="Bot token from @BotFather (default: TELEGRAM_BOT_TOKEN)")
    telegram_parser.add_argument(
        "--allowed-users",
        help="Comma-separated user IDs allowed to use the bot; the first one is the admin "
        "(default: TELEGRAM_ALLOWED_USERS)",
    )
    telegram_parser.add_argument(
        "--allowed-chats",
        help="Comma-separated group chat IDs whose members may use the bot (default: TELEGRAM_ALLOWED_CHATS)",
    )
    telegram_parser.add_argument(
        "--admin-users",
        help="Comma-separated user IDs allowed to edit summarizer.yaml "
        "(default: TELEGRAM_ADMIN_USERS, else the first allowed user)",
    )
    telegram_parser.add_argument(
        "--config", dest="bot_config", help="Path to summarizer.yaml (default: ./summarizer.yaml)"
    )
    telegram_parser.add_argument(
        "--api-url",
        help="Bot API server, e.g. a local telegram-bot-api for files over 20 MB "
        "(default: TELEGRAM_API_URL or https://api.telegram.org)",
    )
    telegram_parser.add_argument(
        "--max-file-mb",
        type=float,
        help="Largest Telegram file to download (default: 20 on the cloud Bot API)",
    )
    telegram_parser.add_argument(
        "--state-file",
        help="Per-chat settings file (default: <output-dir>/.telegram/chat_settings.json)",
    )
    telegram_parser.add_argument(
        "--debug",
        action="store_true",
        help="Log every update Telegram delivers, to see what reaches the bot (default: TELEGRAM_DEBUG)",
    )

    # ── PDF subcommand ──
    pdf_parser = subparsers.add_parser(
        "pdf",
        help="Print saved Markdown summaries as PDFs",
        description="Lay out saved Markdown summaries (e.g. from summaries/) as printable PDFs.",
    )
    pdf_parser.add_argument("files", nargs="+", help="Markdown summaries to print")
    pdf_parser.add_argument(
        "-o",
        "--output",
        help="PDF file to write (one input only; default: the input name with .pdf)",
    )

    # ── Summarization arguments (main parser) ──
    # Config file options
    parser.add_argument(
        "--provider",
        "-p",
        help="Provider name from config file (e.g., 'groq', 'gemini')",
    )
    parser.add_argument("--config", help="Path to config file (default: auto-detect)")
    parser.add_argument(
        "--init-config",
        action="store_true",
        help="Generate example config file and exit",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="With --init-config: overwrite an existing config file",
    )
    parser.add_argument(
        "--no-config", action="store_true", help="Ignore config file, use CLI args only"
    )

    # Source configuration
    parser.add_argument(
        "--source", nargs="+", help="One or more video sources (URLs or filenames)"
    )
    parser.add_argument(
        "--type",
        choices=[
            "YouTube Video",
            "Video URL",
            "Google Drive Video Link",
            "Dropbox Video Link",
            "Local File",
            "TXT",
        ],
        default="YouTube Video",
        help="Source type",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Force audio download instead of using YouTube captions",
    )

    # API configuration (optional if using config file)
    parser.add_argument(
        "--base-url", help="Base URL for API (e.g., https://api.deepseek.com/v1)"
    )
    parser.add_argument("--model", help="Model to use (e.g., deepseek-chat)")
    parser.add_argument(
        "--api-key", help="API key. If not provided, will look in .env file"
    )
    parser.add_argument(
        "--cobalt-url",
        help="Cobalt base URL for non-YouTube platforms (default: http://localhost:9000)",
    )
    parser.add_argument(
        "--sidecar",
        choices=SIDECAR_CHOICES,
        help="External transcript service for video URLs (default: from YAML, else none)",
    )
    parser.add_argument(
        "--sidecar-order",
        choices=SIDECAR_ORDERS,
        help="fallback: use the sidecar when local transcription fails; first: try it before",
    )

    # Output configuration
    parser.add_argument(
        "--output-dir",
        help="Directory to save summaries (default: summaries)",
    )
    parser.add_argument(
        "--output-format",
        "-f",
        choices=["markdown", "json", "html", "pdf"],
        default="markdown",
        help="Output format; pdf needs the pdf extra (default: markdown)",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Print to stdout instead of saving to file",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose output with detailed progress",
    )

    # Processing settings
    # Dynamically load prompt types from prompts.json
    import json, os as _os
    _prompts_path = _os.path.join(_os.path.dirname(__file__), "prompts.json")
    try:
        with open(_prompts_path, "r", encoding="utf-8") as _f:
            _prompt_choices = list(json.load(_f).keys())
    except Exception:
        _prompt_choices = []
    parser.add_argument(
        "--prompt-type",
        choices=_prompt_choices,
        default=None,
        help="Summary style",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        help="Size of text chunks for processing",
    )
    parser.add_argument(
        "--parallel-calls", type=int, help="Number of parallel API calls"
    )
    parser.add_argument(
        "--max-tokens", type=int, help="Maximum tokens in model output"
    )
    parser.add_argument(
        "--language",
        help="Language code for captions/transcription, or 'auto' for automatic selection",
    )
    parser.add_argument(
        "--output-language",
        help="Language for the generated summary, or 'auto' to leave the prompt unchanged",
    )
    parser.add_argument(
        "--transcription",
        choices=["Cloud Whisper", "Local Whisper"],
        help="Transcription method when forcing download",
    )
    parser.add_argument(
        "--whisper-model",
        choices=["tiny", "base", "small", "medium", "large"],
        help="Whisper model size for local transcription (default: tiny for speed)",
    )
    parser.add_argument(
        "--speed",
        dest="speed",
        type=float,
        help="Playback speed for preprocessing before transcription or visual-mode video (any positive value)",
    )
    parser.add_argument(
        "--use-proxy",
        dest="use_proxy",
        action="store_true",
        default=None,
        help="Route supported requests through the configured HTTP proxy",
    )
    parser.add_argument(
        "--visual",
        action="store_true",
        default=None,
        help=(
            "Send video directly to a video-capable model instead of transcribing "
            "audio. Providers with short video limits use temporal video chunks."
        ),
    )

    jev_toggle = parser.add_mutually_exclusive_group()
    jev_toggle.add_argument("--use-jev-prefiltering", action="store_true", default=None)
    jev_toggle.add_argument("--no-use-jev-prefiltering", dest="use_jev_prefiltering", action="store_false")
    parser.add_argument("--jev-provider", help="Existing provider name used for JEV scoring, e.g. openrouter")
    parser.add_argument("--jev-include", help="Select passages about this subject; blank means general relevance")
    parser.add_argument("--jev-exclude", help="Exclude matching passages; exclusions take priority")

    return parser.parse_args()


def process_url(
    url: str,
    base_config: dict,
    output_dir: str,
    verbose: bool,
    output_format: str = "markdown",
    no_save: bool = False,
    pdf_settings: Optional[dict] = None,
) -> bool:
    """Process a single URL."""
    if verbose:
        print_status(f"Starting processing for: {url}", "PROCESSING", verbose)

    config = base_config.copy()
    config["source_url_or_path"] = url
    config["verbose"] = verbose

    try:
        summary = main(config)

        # Format output
        metadata = {
            "prompt_type": config.get("prompt_type", ""),
            "model": config.get("model", ""),
        }
        if output_format == "pdf":
            try:
                formatted = render_pdf(
                    summary,
                    source=url,
                    style=metadata["prompt_type"],
                    model=metadata["model"],
                    settings=pdf_settings,
                )
            except PdfExportError as exc:
                # The summary cost real API calls: keep it as Markdown rather than lose it.
                print_status(f"No PDF ({exc}); saving Markdown instead", "WARNING", True)
                output_format = "markdown"
                formatted = format_output(summary, url, output_format, metadata)
        else:
            formatted = format_output(summary, url, output_format, metadata)

        if no_save:
            if isinstance(formatted, bytes):
                sys.stdout.buffer.write(formatted)
                sys.stdout.flush()
            else:
                print(formatted)
            return True

        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)

        # Generate filename
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        clean_url = url.split("?")[0].split("/")[-1]
        ext = get_file_extension(output_format)
        filename = f"{clean_url}_{timestamp}{ext}"
        filepath = os.path.join(output_dir, filename)

        # Save
        if isinstance(formatted, bytes):
            Path(filepath).write_bytes(formatted)
        else:
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(formatted)

        if verbose:
            print_status(f"Summary saved to: {filepath}", "SUCCESS", verbose)
        else:
            print_status(f"Saved {filename}", "SUCCESS", verbose)

        return True

    except Exception as e:
        print_status(f"Error: {str(e)}", "ERROR", verbose)
        return False


def print_saved_summaries(files: List[str], output: Optional[str] = None, settings: Optional[dict] = None) -> int:
    """Write a PDF for each saved Markdown summary; returns the exit code."""
    if output and len(files) > 1:
        print_status("--output works with one input file only", "ERROR", True)
        return 1
    if not pdf_available():
        print_status(INSTALL_HINT, "ERROR", True)
        return 1
    try:
        check_settings(settings)
    except PdfExportError as exc:
        print_status(str(exc), "ERROR", True)
        return 1
    failures = 0
    for name in files:
        source_path = Path(name)
        target = Path(output) if output else source_path.with_suffix(".pdf")
        try:
            body, source, generated_at = parse_saved_summary(source_path.read_text(encoding="utf-8"))
            target.write_bytes(render_pdf(body, source=source, generated_at=generated_at, settings=settings))
        except (OSError, UnicodeDecodeError, PdfExportError) as exc:
            print_status(f"{name}: {exc}", "ERROR", True)
            failures += 1
            continue
        print_status(f"Saved {target}", "SUCCESS", True)
    return 1 if failures else 0


def cli():
    """Entry point for the CLI."""
    args = parse_args()
    verbose = args.verbose

    # Handle server subcommand
    if args.command == "serve":
        try:
            import uvicorn
        except ImportError:
            print(
                "Server dependencies not installed. Run: pip install 'summarizer[server]'"
            )
            sys.exit(1)
        print(f"Starting Summarize API server at http://{args.host}:{args.port}")
        print(f"API docs: http://{args.host}:{args.port}/docs")
        uvicorn.run("summarizer.server:app", host=args.host, port=args.port, reload=False)
        return

    if args.command == "telegram":
        from .telegram_bot import run_from_args

        sys.exit(run_from_args(args))

    if args.command == "pdf":
        try:
            file_config = {} if args.no_config else load_config_file(Path(args.config) if args.config else None)
        except ConfigurationError as exc:
            print_status(str(exc), "ERROR", True)
            sys.exit(1)
        sys.exit(print_saved_summaries(args.files, args.output, file_config.get("pdf")))

    # Handle --init-config
    if args.init_config:
        config_path = os.path.abspath(
            args.config if args.config else os.path.join(os.getcwd(), "summarizer.yaml")
        )
        if os.path.exists(config_path) and not args.force:
            print(
                f"Refusing to overwrite existing config: {config_path}\n"
                "Pass --force to overwrite it, or --config PATH to write elsewhere.",
                file=sys.stderr,
            )
            sys.exit(1)
        parent_dir = os.path.dirname(config_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        with open(config_path, "w", encoding="utf-8") as f:
            f.write(create_example_config())
        print(f"Created example config: {config_path}")
        return

    # Load config file
    file_config = {}
    if not args.no_config:
        config_path = args.config if args.config else None
        file_config = load_config_file(config_path if config_path else None)

        if file_config and verbose:
            found_path = find_config_file()
            print_status(f"Loaded config from: {found_path}", "INFO", verbose)

    # Build CLI args dict
    cli_args = {
        "provider": args.provider,
        "base_url": args.base_url,
        "model": args.model,
        "api_key": args.api_key,
        "prompt_type": args.prompt_type,
        "chunk_size": args.chunk_size,
        "parallel_api_calls": args.parallel_calls,
        "max_output_tokens": args.max_tokens,
        "language": args.language,
        "output_language": args.output_language,
        "transcription_method": args.transcription,
        "whisper_model": args.whisper_model,
        "speed": args.speed,
        "output_dir": args.output_dir,
        "cobalt_base_url": args.cobalt_url,
        "sidecar": args.sidecar,
        "sidecar_order": args.sidecar_order,
        "use_proxy": args.use_proxy,
        "visual": args.visual,
        "use_jev_prefiltering": args.use_jev_prefiltering,
        "jev_provider": args.jev_provider,
        "jev_include": args.jev_include,
        "jev_exclude": args.jev_exclude,
    }

    # Merge configs
    merged = merge_configs(file_config, cli_args)

    # Validate required fields
    if not merged.get("base_url") or not merged.get("model"):
        if args.provider:
            print_status(
                f"Provider '{args.provider}' not found in config file", "ERROR", True
            )
        else:
            print_status(
                "--base-url and --model are required (or use --provider with config file)",
                "ERROR",
                True,
            )
        sys.exit(1)

    if not args.source:
        print_status("--source is required", "ERROR", True)
        sys.exit(1)

    # Checked before summarizing, so no API calls are spent on an impossible output.
    if args.output_format == "pdf":
        if not pdf_available():
            print_status(INSTALL_HINT, "ERROR", True)
            sys.exit(1)
        try:
            check_settings(file_config.get("pdf"))
        except PdfExportError as exc:
            print_status(str(exc), "ERROR", True)
            sys.exit(1)
        if args.no_save and sys.stdout.isatty():
            print_status(
                "Refusing to write a PDF to the terminal: drop --no-save or redirect stdout to a file",
                "ERROR",
                True,
            )
            sys.exit(1)

    try:
        speed = float(merged.get("speed", 1.0))
    except (TypeError, ValueError):
        print_status("--speed must be a positive number", "ERROR", True)
        sys.exit(1)
    if speed <= 0:
        print_status("--speed must be greater than 0", "ERROR", True)
        sys.exit(1)

    if verbose:
        print_status("Video Summarizer CLI Started", "PROCESSING", verbose)
        print_status(f"Output directory: {merged.get('output_dir')}", "INFO", verbose)
        print_status(f"Model: {merged.get('model')}", "INFO", verbose)
        print_status(f"Prompt type: {merged.get('prompt_type')}", "INFO", verbose)
        print_status(
            f"Output language: {merged.get('output_language', 'auto')}",
            "INFO",
            verbose,
        )
        print_status(f"Output format: {args.output_format}", "INFO", verbose)
        print_status(f"Speed: {speed}x", "INFO", verbose)

    # Smart caption logic
    transcription_was_provided = any("--transcription" in arg for arg in sys.argv)
    explicit_transcription = transcription_was_provided and args.transcription in [
        "Cloud Whisper",
        "Local Whisper",
    ]
    smart_force_download = args.force_download or explicit_transcription

    if verbose and explicit_transcription and not args.force_download:
        print_status(
            f"Auto-enabling audio download for {args.transcription} testing",
            "INFO",
            verbose,
        )

    # Build shared runtime config (source will be set per-URL in process_url)
    base_config = build_runtime_config(
        merged=merged,
        source="",  # placeholder; overridden per-URL in process_url
        type_of_source=args.type,
        verbose=verbose,
        force_download=smart_force_download,
    )

    # Process each URL
    success_count = 0
    for i, source in enumerate(args.source, 1):
        if verbose:
            print_status(
                f"[{i}/{len(args.source)}] Processing source", "PROCESSING", verbose
            )
        if process_url(
            source,
            base_config,
            merged.get("output_dir", "summaries"),
            verbose,
            args.output_format,
            args.no_save,
            file_config.get("pdf"),
        ):
            success_count += 1

    # Final summary
    if success_count == len(args.source):
        if verbose:
            print_status(
                f"All {len(args.source)} sources processed successfully!",
                "SUCCESS",
                verbose,
            )
        else:
            print_status(
                f"Completed all {len(args.source)} sources", "SUCCESS", verbose
            )
    else:
        print_status(
            f"Completed {success_count}/{len(args.source)} sources", "WARNING", verbose
        )


if __name__ == "__main__":
    cli()
