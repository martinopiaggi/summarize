# Video Summarizer

<p align="center">
    <img alt="Video summarizer demo" src="./summarize_sample.gif">
</p>

> Turn any video — a lecture, TikTok, or Drive recording — into distilled markdown: Q&A, fact-checks, tutorials, Mermaid diagrams, essays, and more. 

- **11+ sources**: Local-first summarization for YouTube, Instagram, TikTok, X, Reddit, Facebook, Drive, Dropbox, local files
- **Bring your own API keys**: Works with any OpenAI-compatible LLM, Perplexity models, LiteLLM
- **CLI · Streamlit · HTTP API · Telegram bot · Docker · Raycast · Agent skill**
- **Print to PDF** from every interface: typeset A4 documents with clickable timestamps, no LaTeX needed
- **Resume partial summaries** or try a different style using cached transcripts and prepared video
- Optional JEV prefiltering, Cobalt fallback for yt-dlp, and visual mode
- **Optional transcript sidecar**: [TranscriptFetch](https://transcriptfetch.com) fetches YouTube, TikTok, and Instagram transcripts from servers where YouTube blocks downloads

https://github.com/user-attachments/assets/d59e4879-f527-47c0-bdcc-bc512a87ce94

## Documentation
 
https://summarize.martino.im

## Background

[more on this project](https://martino.im/Summarize.html)

## Quick Start

Requires Python 3.10+, **ffmpeg** on `PATH`, and an OpenAI-compatible API key in `.env`. 
Recommended: install with `pipx` for an isolated environment.

[Groq](https://groq.com/) (`GROQ_API_KEY`) offers a free tier; `OPENAI_API_KEY` works with `--provider openai`.

```bash
pipx install martino-summarize
summarizer --init-config
echo "GROQ_API_KEY=your_key_here" > .env
summarizer --source "https://www.youtube.com/watch?v=arj7oStGLkU"
```

The CLI prints the filename it saved under `summaries/`. For scripts, `--no-save -f json` sends the result to stdout and progress to stderr. A failed or incomplete run exits nonzero; partial summaries mark gaps with `[Incomplete: …]`.

For videos without dialogue, the `openai-vision` preset uploads the video to OpenAI instead of transcribing audio. It uses `OPENAI_API_KEY` and defaults to **Distill Wisdom**.

```bash
summarizer --type "Local File" --source "./clip.mp4" --provider openai-vision
```

Upgrading from an earlier release? Your existing `summarizer.yaml` stays in place. To use the preset, merge the `openai` and `openai-vision` entries from the [starter config](summarizer.example.yaml) into your `providers` section. Keep your own keys and defaults.

By default, the app requests deletion from OpenAI after each segment. [Opting into retention](https://summarize.martino.im/features/visual-mode#openai-upload-retention) with `openai-upload-ttl-seconds` keeps files on OpenAI until expiry. File IDs stay in process memory only; clearing the local cache does not delete retained uploads.

### Running again

Run unchanged to resume from cached sections, change `--prompt-type` to restyle, use `--regenerate` for new answers, or `--refresh` to fetch the source again. Check the provider before forcing a retry after a timeout: the original request may have been billed.

Reuse lasts up to 30 minutes by default **within one process**. For separate CLI invocations, enable `cache-transcript-persist` and `cache-results-persist` under `defaults` in `summarizer.yaml`. See [Caching](https://summarize.martino.im/features/caching) for storage, limits and `--clear-cache`.

### [Telegram bot](https://summarize.martino.im/integrations/telegram)

https://github.com/user-attachments/assets/1c443b1c-c443-4dfb-a9e2-73ba32a1a52c

### Docker

```bash
git clone https://github.com/martinopiaggi/summarize.git && cd summarize
cp summarizer.docker.yaml summarizer.yaml
echo "GROQ_API_KEY=your_key_here" > .env
docker compose up -d    # → http://localhost:8501
```

Or pull the pre-built image: `docker pull ghcr.io/martinopiaggi/summarize:latest`. 




## Contributing

```bash
git clone https://github.com/martinopiaggi/summarize.git && cd summarize
pip install -e ".[all]" pytest && pytest tests/
```

See [CONTRIBUTING.md](CONTRIBUTING.md). License: [MIT](LICENSE).
