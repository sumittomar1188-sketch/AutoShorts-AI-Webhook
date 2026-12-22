FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TMPDIR=/app/storage/temp \
    STORY_AUDIO_STORAGE_DIR=/app/storage/audio \
    STORY_VIDEO_STORAGE_DIR=/app/storage/videos \
    STORY_VIDEO_SCENE_STORAGE_DIR=/app/storage/scenes

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system app && useradd --system --gid app --home-dir /app app

WORKDIR /app
COPY requirements-runtime.txt ./requirements-runtime.txt
RUN python -m pip install --no-cache-dir -r requirements-runtime.txt
COPY pyproject.toml ./
COPY telegram_ai_agent ./telegram_ai_agent
COPY alembic.ini ./
COPY alembic ./alembic

RUN mkdir -p /app/storage/audio /app/storage/videos /app/storage/scenes /app/storage/temp \
    && chown -R app:app /app
USER app

EXPOSE 8012
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8012/health/ready', timeout=3).read()"

CMD ["python", "-m", "telegram_ai_agent.main"]
