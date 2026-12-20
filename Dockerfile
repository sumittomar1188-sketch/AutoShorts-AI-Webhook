FROM --platform=linux/amd64 python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system app && useradd --system --gid app --home-dir /app app

WORKDIR /app
COPY requirements-runtime.txt ./requirements-runtime.txt
RUN python -m pip install --no-cache-dir -r requirements-runtime.txt
COPY pyproject.toml README.md ./
COPY telegram_ai_agent ./telegram_ai_agent
COPY alembic.ini ./
COPY alembic ./alembic

RUN mkdir -p /var/lib/autoshorts/audio /var/lib/autoshorts/video \
    && chown -R app:app /app /var/lib/autoshorts
USER app

EXPOSE 9000
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import os,urllib.request; port=os.getenv('X_ZOHO_CATALYST_LISTEN_PORT','9000'); urllib.request.urlopen(f'http://127.0.0.1:{port}/health/ready',timeout=3).read()"

CMD ["python", "-m", "telegram_ai_agent"]
