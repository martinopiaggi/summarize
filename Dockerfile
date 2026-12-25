FROM python:3.12-slim

LABEL org.opencontainers.image.title="martino-summarize"
LABEL org.opencontainers.image.description="Local-first multi-source video summarization with any OpenAI-compatible LLM"
LABEL org.opencontainers.image.source="https://github.com/martinopiaggi/summarize"
LABEL org.opencontainers.image.url="https://summarize.martino.im"
LABEL org.opencontainers.image.licenses="MIT"

# Install system dependencies
# ffmpeg: required for audio/video processing (handlers.py, transcription.py)
# fonts-noto-color-emoji: emoji in printed PDFs (Typst embeds the text fonts itself)
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg curl fonts-noto-color-emoji \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies go in their own layer, so source changes do not reinstall them.
# The layer is reused until pyproject.toml or DEPS_REFRESH changes; CI passes the
# current week, since yt-dlp and friends need regular updates.
ARG DEPS_REFRESH=
COPY pyproject.toml ./
RUN echo "Dependency refresh: ${DEPS_REFRESH:-none}" \
    && python -c "import tomllib; p = tomllib.load(open('pyproject.toml', 'rb'))['project']; print(*p['dependencies'], *p['optional-dependencies']['pdf'], sep='\n')" > /tmp/requirements.txt \
    && pip install --no-cache-dir -r /tmp/requirements.txt "streamlit>=1.52.0" \
    && rm /tmp/requirements.txt

# Install the package itself (non-editable)
COPY README.md ./
COPY summarizer/ summarizer/
RUN pip install --no-cache-dir --no-deps .

# Copy application files
COPY app.py .
COPY webapp/ webapp/
COPY .streamlit/ .streamlit/

# Docker-optimized config (persist history + transcript cache by default)
COPY summarizer.docker.yaml ./summarizer.yaml

# Create output and cache directories
RUN mkdir -p /app/summaries/.cache/transcripts

# Volume for persisting output
VOLUME ["/app/summaries"]

# Streamlit default port
EXPOSE 8501

# Health check for container orchestrators (CasaOS, Portainer, etc.)
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

# Default: run Streamlit GUI
# Override with: docker run summarizer python -m summarizer --source "URL" ...
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
