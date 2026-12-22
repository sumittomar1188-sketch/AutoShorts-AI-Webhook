# Docker deployment

This project runs as one Linux container: FastAPI, the Telegram webhook,
LangGraph/PostgreSQL, and the existing Story, audio, video, YouTube, and media
retention workers share one process. Docker Compose does not start a database.
The application connects to the remote PostgreSQL service configured by
`DATABASE_URL` (Supabase for this deployment). The image includes FFmpeg and
FFprobe from Debian's `ffmpeg` package.

Docker is unavailable in the current workspace, so the commands below are for
the second laptop. They have not been run here.

## Transfer and prerequisites

Transfer or clone the complete project source, including `Dockerfile`,
`docker-compose.yml`, `.dockerignore`, `.env.example`, `requirements-runtime.txt`,
`pyproject.toml`, `alembic.ini`, `alembic/`, and `telegram_ai_agent/`. Keep the
actual `.env`, database dumps, backups, generated media, and credentials out of
Git and ordinary file transfer. Create `.env` securely on the second laptop.

Install Docker Desktop with the Linux container engine enabled. Check the
installation from PowerShell:

```powershell
docker version
docker compose version
```

## Configure the environment

From the project directory on the second laptop:

```powershell
Copy-Item .env.example .env
notepad .env
```

Fill in the required Telegram, Groq, Tavily, and remote PostgreSQL settings.
Set `DATABASE_URL` to the existing Supabase PostgreSQL connection string and
its required TLS options. Do not use `localhost`, a local PostgreSQL database,
or a containerized PostgreSQL service. Keep the current schema and migration
history; Compose does not apply migrations automatically.

Set `TELEGRAM_WEBHOOK_URL` to the public HTTPS base URL that forwards to this
machine's port 8012. Keep `/telegram/webhook` in
`TELEGRAM_WEBHOOK_PATH`. Keep the existing Telegram webhook secret in
`TELEGRAM_WEBHOOK_SECRET`. Do not add the path to the base URL; startup appends
the configured path. Startup registers and verifies the webhook while
preserving pending updates. Shutdown leaves the registration in place.

Compose sets the storage paths and bind address regardless of the values in
`.env`:

| Purpose | Container path |
| --- | --- |
| Audio | `/app/storage/audio` |
| Videos and video job artifacts | `/app/storage/videos` |
| Scene images | `/app/storage/scenes` |
| Temporary files | `/app/storage/temp` |

All four directories live in the `autoshorts-storage` named volume mounted at
`/app/storage`. R2 stays disabled; leave `R2_ENABLED=false` and its credentials
empty. No R2 credentials are needed.

Optional features retain their existing gates. Gemini TTS needs
`GEMINI_API_KEY`. Story video additionally needs both video flags, a timezone
aware `STORY_VIDEO_ENQUEUE_AFTER`, and Cloudflare image-generation credentials.
YouTube upload needs its existing OAuth, encryption, redirect, and cutoff
settings. The video and YouTube workers remain disabled unless their full
configuration is valid.

## Build and start

Keep the HTTPS tunnel running and `TELEGRAM_WEBHOOK_URL` pointed at its current
public URL before starting the container. For a Cloudflare quick tunnel, run
this on the second laptop in a separate PowerShell window:

```powershell
cloudflared tunnel --url http://127.0.0.1:8012
```

Use the resulting HTTPS base URL in `.env`. If it changes, update `.env` and
recreate the service so the startup lifecycle registers the new URL.

Build and start the one application container:

```powershell
docker compose build
docker compose up -d
docker compose ps
```

The application does not run Alembic automatically. Before any separately
approved schema change, inspect `alembic current` and `alembic heads`, verify
the target database, and take a database-owner-approved backup. Do not run
`alembic upgrade head` as a routine container startup step.

## Verify the deployment

```powershell
Invoke-RestMethod http://127.0.0.1:8012/health/live
Invoke-RestMethod http://127.0.0.1:8012/health/ready
docker compose ps
docker compose logs --tail=100 autoshorts-bot
docker compose exec autoshorts-bot ffmpeg -version
docker compose exec autoshorts-bot ffprobe -version
```

`/health/ready` becomes healthy only after application persistence and startup
complete, including successful webhook registration and URL verification.
Logs use sanitized application formatting; do not enable HTTP debug logging or
print `.env` contents while troubleshooting.

To inspect Telegram's registration without printing the token or URL, run:

```powershell
@'
import asyncio
from telegram import Bot
from telegram_ai_agent.config import get_settings

async def main():
    settings = get_settings()
    bot = Bot(settings.telegram_bot_token.get_secret_value())
    await bot.initialize()
    try:
        info = await bot.get_webhook_info()
        expected = settings.telegram_webhook_url.rstrip("/") + settings.telegram_webhook_path
        print(f"registered_url_matches_config={info.url == expected}")
        print(f"pending_update_count={info.pending_update_count}")
    finally:
        await bot.shutdown()

asyncio.run(main())
'@ | docker compose exec -T autoshorts-bot python -
```

## Stop and storage

Stop the service gracefully:

```powershell
docker compose stop
```

This gives workers up to the configured container grace period to stop. The
Telegram webhook remains registered so Telegram can retain and deliver pending
updates after restart. Start it again with `docker compose start`.

The named volume survives container recreation and normal `docker compose
down`. Do not use `docker compose down --volumes` unless intentionally deleting
all persisted local media. PostgreSQL remains remote and is not affected by
container or volume commands.

## Troubleshooting

- **Container exits during startup:** inspect `docker compose logs --tail=200
  autoshorts-bot`. Check the remote database hostname/TLS reachability from the
  container and confirm `TELEGRAM_WEBHOOK_URL` is a valid public HTTPS base.
- **Readiness stays unhealthy:** the lifespan did not finish. Registration
  errors are logged by exception class without printing the bot token or
  webhook secret. Confirm the tunnel is reachable and the Telegram secret
  setting is present and valid.
- **Tunnel URL changed:** update `TELEGRAM_WEBHOOK_URL`, then run
  `docker compose up -d --force-recreate`.
- **Audio worker is disabled:** confirm Gemini credentials and storage path.
  **Video worker is disabled:** confirm audio prerequisites, feature flags,
  activation cutoff, Cloudflare settings, database schema, and FFmpeg/FFprobe.
  **YouTube is disabled:** confirm the full YouTube configuration and that the
  video worker initialized.
- **Media disappears after container recreation:** confirm `docker compose
  config` shows the named volume mounted at `/app/storage`; do not start the
  service with a replacement compose project name that selects a new volume.

Only one live application instance should own the Telegram token and
PostgreSQL advisory lock. Do not scale the Compose service horizontally.
