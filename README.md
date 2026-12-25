# Video Summarizer

<p align="center">
    <img alt="Video summarizer demo" src="./summarize_sample.gif">
</p>

> Turn any video — a lecture, TikTok, or Drive recording — into distilled markdown: Q&A, fact-checks, tutorials, Mermaid diagrams, essays, and more. 

- **11+ sources**: Local-first summarization for YouTube, Instagram, TikTok, X, Reddit, Facebook, Drive, Dropbox, local files
- **Bring your own API keys**: Works with any OpenAI-compatible LLM, Perplexity models, LiteLLM
- **CLI · Streamlit · HTTP API · Telegram bot · Docker · Raycast · Agent skill**
- **Print to PDF** from every interface: typeset A4 documents with clickable timestamps, no LaTeX needed
- **Transcript cache** + optional JEV prefiltering + optional Cobalt sidecar for yt-dlp fallbacks + optional vision mode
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

Output: `summaries/watch_YYYYMMDD_HHMMSS.md`. 

Configuration lives in `summarizer.yaml` and `.env`.

For videos without dialogue, the `openai-vision` preset uploads the video to OpenAI instead of transcribing audio. It uses `OPENAI_API_KEY` and defaults to **Distill Wisdom**.

```bash
summarizer --type "Local File" --source "./clip.mp4" --provider openai-vision
```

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
