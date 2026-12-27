# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.8.0] - 2026-12-27

### Added

- The `openai-vision` preset enables visual mode and defaults to **Distill Wisdom** in the example, Docker and `--init-config` configurations.
- Direct OpenAI support for `gpt-6.3-astra`. Transcript summaries use Responses. Visual mode uploads MP4 segments to Files, uses `video_read` in Responses and requests deletion after each segment by default. `openai-upload-ttl-seconds` opts into expiring uploads; reusable IDs stay in process memory only.
- [Scoped reuse](https://summarize.martino.im/features/caching) for transcripts, prepared video, JEV scores and successful analysis sections, with age and size limits, shared work for simultaneous requests and optional disk checkpoints for transcripts and results.
- Resume partial summaries with a normal run. CLI and HTTP support regeneration and source refresh. CLI and Streamlit can also clear local work. Partial outputs mark gaps with `[Incomplete: …]`; HTTP reports `incomplete` and batch `incomplete_count`.
- Telegram saves history before delivery when enabled, offers **Send again** via `/status` without new model calls, and reports interrupted jobs instead of replaying them.

### Changed

- Chat Completions, direct OpenAI Responses and LiteLLM limit automatic retries to selected transient failures. Cached uncertainty markers prevent normal reruns from replaying potentially billed generations and JEV requests. HTTP disk persistence uses a private, server-owned scope key shared across restarts. Provider-wide rejections stop queued requests.
- `--no-save` writes results to stdout and progress to stderr. Failed or incomplete CLI batches exit nonzero. `--no-visual` and `--no-use-proxy` override configured defaults.
- Installed packages ship the full starter configuration. PyPI and image publication require tests and a wheel smoke test. Image builds skip docs-only pushes to `main` and cache dependency layers.
- The CLI, HTTP API, Telegram bot and Streamlit share runtime settings and limits: 500–1,000,000 characters per chunk, 1–100 parallel calls and 1–1,000,000 output tokens. Invalid values and unknown default providers now fail early.
- The HTTP API uses FastAPI 0.128+ and Pydantic 2. Single, batch and upload requests share validation and reject unknown fields with HTTP 422.
- Audio and visual processing share Drive and Dropbox downloads and playback-speed filters. Each transcription uses a private temporary directory, and local files no longer need an intermediate WAV.
- The two Raycast commands share request handling, display and PDF export.

### Fixed

- Visual processing checks segment durations and transport sizes before inference, accounts for base64 expansion, and labels sped-up video in source time. Speed-adjusted splitting preserves dense passages in variable-rate video. Temporary-space limits cover active encodes, including retries.
- Failed regeneration no longer revives obsolete checkpoints. Streamlit identifies when a separate JEV provider may receive text and clears saved work across the session's cache directories. Telegram skips already accepted jobs when a partially handled update is redelivered.
- Repeated uploads no longer miss solely because of temporary paths, and changed local files invalidate cached inputs. Shorts and live links can use YouTube captions. Cloud Whisper accepts `GROQ_API_KEY` or `groq` and checks prerequisites before download. Local Whisper reuses a loaded model.
- Long paragraphs respect the text chunk limit. YouTube timestamps, quoted text, Perplexity Mermaid fences and Raycast Markdown survive formatting and export.
- Telegram restyles preserve the original settings and transcript association. Commands prioritize links, attachments and replies over incidental text. Streamlit keeps run controls, style choices, current results and history in sync.
- Fixed `--config PATH`, output filename collisions, repeated API batch config reads and provider discovery for hyphenated keys. Non-default Cobalt URLs take precedence over the environment. Local conversion failures stop downloads, but corrupt input can still fall back to another source.
- The HTTP config endpoint redacts `api-key` and `api_key` in both provider settings and defaults. YAML parse errors report the location without quoting configuration values.

### Removed

- The Webshare-specific proxy settings and automatic rotation. Use `PROXY_URL` or the standard proxy settings instead.
- Legacy Python re-exports, unused downloader methods, the `setup.py` shim and seven unused direct dependencies. FFmpeg is still required on `PATH`.

## [0.7.1] - 2026-12-03

### Changed

- `Mermaid Diagram` and `Distill Wisdom with diagrams` remind the model that Mermaid draws more than flowcharts (timeline, gantt, mindmap, quadrant chart, pie, xychart...) and ask for the type that fits the content

## [0.7.0] - 2026-12-03

### Added

- Print to PDF in every interface: **Print PDF** in Streamlit (Summary and Transcript tabs), `--output-format pdf` and `summarizer pdf FILE...` (prints saved summaries) on the CLI, `POST /pdf` in the HTTP API, a **🖨 Print PDF** button under Telegram summaries, and **Save as PDF** in Raycast. Summaries are typeset in process by [Typst](https://typst.app): A4, with the title, style, source, date and model on top, heading bookmarks, clickable links and timestamps, tables, highlighted code and typographic quotes; Mermaid diagrams are drawn as vector graphics by [Pele](https://github.com/obsidianmd/pele), Obsidian's Mermaid renderer, without a browser, and print as source with a mermaid.live link where Pele cannot draw them. Optional `pdf` extra (`pip install "martino-summarize[pdf]"`, also in `all`): self-contained wheels, no LaTeX, browser or system libraries. See [Print to PDF](https://summarize.martino.im/features/print-to-pdf)
- A `pdf:` block in `summarizer.yaml` sets the paper, margins, fonts, font size, line spacing and justification of printed PDFs, in every interface. A wrong value is reported by name with a likely fix, before any API call on the CLI. See [Page layout](https://summarize.martino.im/features/print-to-pdf#page-layout)

### Changed

- The Streamlit app needs Streamlit 1.52 or later, which builds the PDF only when you click **Print PDF**
- The Docker image includes the `pdf` extra and an emoji font for printed PDFs

### Fixed

- In Streamlit, **Copy to clipboard** on the Summary tab copied the summary and then the transcript, and the one on the Transcript tab did nothing

## [0.6.0] - 2026-11-18

### Added

- Telegram bot (`summarizer telegram`): send links, videos, round video messages, audio files, voice messages, text files or long text and get the summary back as a Telegram rich message, which renders the Markdown (headings, lists, tables, code) natively. Long summaries are split, with a plain-text fallback. Buttons under each summary send the `.md` file or the transcript, or redo it in another style from the cached transcript. `/settings` picks provider, style, languages, visual mode and captions per chat; admins can view, download (API keys hidden), edit (`/set`) or replace `summarizer.yaml`. In groups, reply to a video, voice message or link with `/s` (short for `/summarize`), or with just `@yourbot` when the bot may read the group (privacy mode off, or the bot is a group admin). Private by default (`TELEGRAM_ALLOWED_USERS`), no new dependencies, `docker-compose.telegram.yml` included. See [Telegram Bot](https://summarize.martino.im/integrations/telegram)

### Fixed

- `parallel-calls` and `max-tokens` under `defaults:` (or a provider) in `summarizer.yaml` were ignored by the CLI and the HTTP API; only the Streamlit app applied them
- `cache-transcript-persist` and `cache-transcript-dir` in `summarizer.yaml` were ignored by the CLI and the HTTP API, which only honored the `SUMMARIZER_CACHE_*` environment variables

## [0.5.0] - 2026-11-13

### Added

- `Concise Tweets` summary style: turns a transcript into one tweet or a short series, in the compressed voice of Naval, levelsio, and other short-form X accounts
- Optional transcript sidecar for video URLs, with [TranscriptFetch](https://transcriptfetch.com) built in: `sidecar` and `sidecar-order` (`fallback` or `first`) in `summarizer.yaml`, `--sidecar` and `--sidecar-order` on the CLI, the same fields in the HTTP API, Streamlit settings that are saved to `summarizer.yaml`, and Raycast preferences. New sidecars are one module in `summarizer/sidecars/`. See [Transcript sidecar](https://summarize.martino.im/integrations/transcript-sidecar)

### Changed

- Streamlit interface: sentence-case labels and buttons, a text-only theme switch (the emoji rendered as missing glyphs), quiet outlined secondary actions, coral reserved for Run and active states, and the provider name, chunk size and parallel calls collapsed into one monospace slate instead of three uppercase captions

### Fixed

- Dark mode: checked sidebar boxes (e.g. "Visual mode") fill with the accent color again, so the dark check mark is visible instead of black on the dark panel
- Dark mode: the help (?) icons inside checkbox labels (e.g. next to "Visual mode") no longer disappear; the check-mark rule now only targets the box so the icons keep the muted text color
- Docs: links between sections of [summarize.martino.im](https://summarize.martino.im) no longer lead to 404 pages, the summary styles list no longer includes `DNA Extractor` (it never existed), and the documented Python requirement is 3.10+, matching the package

## [0.4.0] - 2026-09-27

### Added

- FILE tab: a "PASTE FROM CLIPBOARD" button above the uploader, plus a paste field that accepts Ctrl+V when the browser blocks clipboard reads. Pasted text always enters the pipeline as a plain `.txt` source, so a copied video URL is summarized as text rather than parsed as a video; a green status line under the button confirms each paste and stays visible (reporting which upload it replaced, or that nothing changed), and a blocked clipboard read reports the failure and asks for Ctrl+V

### Changed

- The summarization pipeline runs on a worker thread owned by the session. Toggling the theme (or any other widget) reruns the page but no longer aborts and loses an in-flight run; the rerun re-attaches to the running job and keeps streaming its progress.
- The sidebar starts collapsed, and the sidebar expand/collapse arrows use the accent color in light and dark mode
- The Streamlit result panel no longer shows a redundant COMPLETE banner; the status bar already says Complete and the summary is the signal that work finished

### Fixed

- Switching theme mid-run no longer duplicates the Processing status box: new and resumed jobs share one status renderer outside the URL/FILE tabs
- Dark-mode contrast for the expandable status bar (circular spinner + "Processing..."), which kept Streamlit's white summary background behind theme-colored text
- Dark-mode contrast for the header Stop button, which was dark text over the dark header
- Light-mode contrast for checkboxes (e.g. Visual mode), which were white over white

## [0.3.2] - 2026-09-25

### Changed

- Streamlit and Fern docs use the RaggioProietto palette, including matching dark surfaces, coral accents, and the header logo
- Streamlit theme control is a full-width Auto / Light / Dark segmented switch

### Fixed

- Dark-mode contrast for Streamlit widgets that Streamlit 1.64 no longer styles with the old selectors, including the file upload button, help tooltips, and primary buttons
- Fern docs contrast for the dark filled button and light-mode code comments, numbers, and strings

## [0.3.1] - 2026-09-22

### Fixed

- Dark-mode transcript field contrast. The field now uses the theme text and background colors.

## [0.3.0] - 2026-09-22

### Added

- Optional JEV transcript prefiltering, including include-only and exclude selection before the summary model
- Documentation page: [JEV Prefiltering](https://summarize.martino.im/features/jev-prefiltering)
- Streamlit OUTPUT and TRANSCRIPT tabs with download, clipboard, and Tinypaste actions for each result

### Changed

- Fern dark colors match the Streamlit dark theme

## [0.2.0] - 2026-06-28

### Added

- PyPI distribution as **`martino-summarize`** (`pipx install martino-summarize`; CLI command remains `summarizer`)
- Published Docker image at `ghcr.io/martinopiaggi/summarize`
- `pyproject.toml` for modern Python packaging
- `CONTRIBUTING.md`and GitHub issue/PR templates
- PyPI and GHCR publish workflows (triggered by GitHub Releases)

### Changed

- Default documented install path: Docker pull → `pipx install` → clone for contributors
- Version bumped from `0.1.0` to `0.2.0`

### Notes

- No breaking changes to `summarizer.core.main()` or `summarizer.yaml` config schema
- `brew install summarize` installs [steipete/summarize](https://github.com/steipete/summarize), not this project

## [0.1.0] - prior releases

Initial public development: multi-source video ingest, transcript + visual summarization paths, CLI, FastAPI, Streamlit, Docker, Raycast extension, and agent skill.

[Unreleased]: https://github.com/martinopiaggi/summarize/compare/v0.8.0...HEAD
[0.8.0]: https://github.com/martinopiaggi/summarize/releases/tag/v0.8.0
[0.7.1]: https://github.com/martinopiaggi/summarize/releases/tag/v0.7.1
[0.7.0]: https://github.com/martinopiaggi/summarize/releases/tag/v0.7.0
[0.6.0]: https://github.com/martinopiaggi/summarize/releases/tag/v0.6.0
[0.5.0]: https://github.com/martinopiaggi/summarize/releases/tag/v0.5.0
[0.4.0]: https://github.com/martinopiaggi/summarize/releases/tag/v0.4.0
[0.3.2]: https://github.com/martinopiaggi/summarize/releases/tag/v0.3.2
[0.3.1]: https://github.com/martinopiaggi/summarize/releases/tag/v0.3.1
[0.3.0]: https://github.com/martinopiaggi/summarize/releases/tag/v0.3.0
[0.2.0]: https://github.com/martinopiaggi/summarize/releases/tag/v0.2.0