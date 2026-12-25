# AutoShorts AI

**A PostgreSQL-backed Telegram assistant for persistent AI chat and queued Hindi, Hinglish, or English story production.**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/Agents-LangGraph-1C3C3C)](https://www.langchain.com/langgraph)
[![PostgreSQL](https://img.shields.io/badge/Database-PostgreSQL-4169E1?logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![Docker](https://img.shields.io/badge/Deploy-Docker-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)

AutoShorts AI receives Telegram updates through a FastAPI webhook. Its LangGraph chat agent uses Groq models and PostgreSQL-backed checkpoints; a separate durable story workflow creates and validates timed stories. Optional workers can synthesize narration, render seven-scene videos, and guide approved YouTube uploads. Optional media archiving can use Cloudflare R2 when configured.

> Optional services are opt-in. Story audio requires Gemini TTS configuration; video additionally requires Cloudflare image generation and both video switches; YouTube publishing requires the full OAuth setup. A configured PostgreSQL database and migrations are required for the application.

## Contents

- [Quick start](#quick-start)
- [Features](#features)
- [Architecture](#architecture)
- [Telegram commands](#telegram-commands)
- [Requirements and technology](#requirements-and-technology)
- [Project layout](#project-layout)
- [Installation](#installation)
  - [Windows PowerShell](#windows-powershell)
  - [Linux and macOS](#linux-and-macos)
  - [Database migrations](#database-migrations)
- [Configuration reference](#configuration-reference)
- [Run locally and check health](#run-locally-and-check-health)
- [Telegram webhook setup](#telegram-webhook-setup)
- [Docker Compose](#docker-compose)
- [Story-to-video pipeline](#story-to-video-pipeline)
- [YouTube publishing](#youtube-publishing)
- [Cloudflare R2](#cloudflare-r2)
- [Tests](#tests)
- [Troubleshooting](#troubleshooting)
- [Security](#security)
- [FAQ](#faq)
- [Contributing](#contributing)
- [License](#license)

## Quick start

This service requires Python 3.12, PostgreSQL, a public HTTPS webhook address, and API credentials for Telegram, Groq, and Tavily. The steps below assume PostgreSQL is already available and the database URL is valid.

```powershell
# From a clone of this repository, in PowerShell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` and set `TELEGRAM_BOT_TOKEN`, `TELEGRAM_WEBHOOK_SECRET`, `TELEGRAM_WEBHOOK_URL`, `GROQ_API_KEY`, `TAVILY_API_KEY`, and `DATABASE_URL`. Use a public HTTPS base URL for the webhook; do not append the route path to it. Apply migrations and start the service:

```powershell
alembic upgrade head
python -m telegram_ai_agent.main
```

The app registers the webhook during startup. Check the live and ready endpoints at `http://127.0.0.1:8012/health/live` and `http://127.0.0.1:8012/health/ready`.

## Features

- 💬 **Persistent AI chat:** natural language conversation through Telegram, with `/newchat` for a fresh conversation and `/start` to initialize the user.
- 🧠 **Conversation context and saved history:** LangGraph checkpoints and application conversation/message records are stored in PostgreSQL. `/newchat` starts a separate conversation while leaving the previous one saved. There is no Telegram command for browsing or searching old conversations; web search is a separate agent tool. Context is bounded by configurable token limits.
- 🔎 **Web search:** the agent can call Tavily for current or verifiable facts. It returns compact result summaries and source URLs, which are formatted with answers. Search can be requested naturally, for example: `Find recent updates to Python 3.12 and cite sources.`
- ✍️ **Story Studio:** guided genre and idea selection, followed by a requested duration from 1 to 150 seconds. Stories support English, Hindi, and Hinglish requests; output-language checks and duration validation can trigger bounded revisions.
- 🔊 **Narration:** when Gemini and persistent audio storage are configured, a background worker generates and validates WAV narration, then delivers it in Telegram.
- 🎞️ **Story videos:** optional background processing creates a seven-scene plan, generates scene images with Cloudflare, and renders a square 1280×1280 MP4 with FFmpeg/FFprobe. The finished video is sent to Telegram. Local scene music is optional and is never downloaded by the app.
- ▶️ **YouTube workflow:** optional approval, format and made-for-kids prompts, Google OAuth connection, encrypted token storage, resumable uploads, and retry/recovery handling.
- 🗃️ **Durable job handling:** PostgreSQL job records, leases, retries, delivery state, and update receipts support safe recovery after interruption.
- 💚 **Health endpoints:** separate liveness and readiness routes; readiness stays unavailable until application startup and webhook registration finish.

## Architecture

```mermaid
flowchart LR
    U[Telegram user] --> T[Telegram Bot API]
    T -->|HTTPS update + secret header| F[FastAPI webhook]
    F --> H[Update receipt and handler]
    H --> A[LangGraph chat agent]
    A --> G[Groq model]
    A --> S[Tavily web search]
    A --> P[(PostgreSQL messages and checkpoints)]
    H --> J[Story job worker]
    J --> P
    J --> G
    J --> N[Optional Gemini TTS worker]
    N --> V[Optional video worker]
    V --> C[Cloudflare image API]
    V --> FF[FFmpeg and FFprobe]
    N --> M[(Persistent local media)]
    V --> M
    M --> Y[Optional YouTube approval and upload worker]
    Y --> O[Google OAuth and YouTube Data API]
    H --> R[Telegram replies and media delivery]
    N --> R
    V --> R
```

```mermaid
sequenceDiagram
    participant User as Telegram user
    participant TG as Telegram
    participant API as FastAPI
    participant Agent as LangGraph / Groq
    participant DB as PostgreSQL
    participant Worker as Story workers
    User->>TG: Send message or /story request
    TG->>API: POST configured webhook path
    API->>API: Check secret, parse update, claim receipt
    API->>DB: Load conversation or enqueue durable story job
    alt Chat message
        API->>Agent: Invoke with conversation thread ID
        Agent->>DB: Read and save checkpoint
        Agent-->>API: Answer (optionally with search sources)
        API-->>TG: Formatted Telegram response
    else Story request
        Worker->>DB: Claim job and persist stage/results
        Worker->>Agent: Generate and validate story
        opt Audio or video enabled
            Worker->>Worker: Render narration and optionally scene video
        end
        Worker-->>TG: Deliver story and available media
    end
    API->>DB: Mark Telegram update receipt complete
```

## Telegram commands

| Command | Behavior |
| --- | --- |
| `/start` | Initializes or greets the user and explains the bot entry point. |
| `/newchat` | Creates and activates a new conversation. Existing conversation records remain in PostgreSQL. |
| `/story` | Starts Story Studio or submits a story request. The guided flow selects a genre, idea, and duration. A direct request can include those details, such as `/story 90 seconds a mystery in an old train station`. |
| `/storylast` | Retrieves the latest saved story result for the user. |
| `/cancelstory` | Cancels the user's active, cancellable story request. |

Plain text that is not a command is sent to the chat agent unless it is an answer in an active Story Studio step. Story and YouTube buttons are inline callback actions, not slash commands.

## Requirements and technology

- Python **3.12** (`pyproject.toml` requires `>=3.12,<3.13`).
- PostgreSQL with a database created for the application. PostgreSQL is not bundled in Compose.
- Telegram bot token and a public HTTPS endpoint reachable by Telegram.
- Groq and Tavily API keys for chat and web search.
- FFmpeg and FFprobe for video rendering (included in the repository Docker image).
- Optional: Gemini API key for audio, Cloudflare account token for video images, Google OAuth credentials for YouTube, Cloudflare R2 credentials for media archive.

Runtime dependencies include FastAPI, Uvicorn, python-telegram-bot, LangChain, LangGraph, `langchain-groq`, `langchain-tavily`, SQLAlchemy, asyncpg, psycopg, Alembic, Google GenAI, boto3, and cryptography. `requirements.txt` adds pytest dependencies to `requirements-runtime.txt`; the Docker image installs runtime dependencies only.

## Project layout

```text
.
├── alembic/                         # Versioned PostgreSQL schema migrations
├── docs/deployment.md               # Container deployment details
├── telegram_ai_agent/
│   ├── agents/                      # Chat agent, tools, prompts, context policy
│   ├── bot/                         # Telegram commands, handlers, webhook receipts
│   ├── database/                    # Models, connection, and repository
│   ├── stories/                     # Story, audio, video, YouTube pipelines/workers
│   ├── config.py                    # Environment-backed settings and validation
│   ├── health_server.py             # Liveness/readiness and OAuth callback proxy
│   ├── main.py                      # Uvicorn entry point
│   └── webhook.py                   # FastAPI app and Telegram webhook route
├── tests/                           # Unit and integration-style tests
├── .env.example                     # Safe configuration template
├── alembic.ini                      # Alembic configuration
├── docker-compose.yml               # Single application service and media volume
├── Dockerfile                       # Python 3.12 image with FFmpeg
├── pyproject.toml                   # Package and Python metadata
├── requirements-runtime.txt         # Production/runtime dependencies
└── requirements.txt                 # Runtime plus test dependencies
```

## Installation

### Windows PowerShell

Install Python 3.12 and PostgreSQL using your preferred installer. Ensure `py` and `psql` are available in PowerShell. Open `psql` as a PostgreSQL administrator and create a role and database (choose a local password):

```sql
CREATE ROLE autoshorts_app LOGIN PASSWORD 'choose-a-local-password';
CREATE DATABASE autoshorts_ai OWNER autoshorts_app;
```

Use that role and database in `DATABASE_URL`; the role must be able to create and alter the application's tables. Then:

```powershell
git clone <repository-url>
Set-Location AutoShorts-AI-Webhook
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` with a text editor. Configure the required values described in [Configuration reference](#configuration-reference). For a local PostgreSQL install, `DATABASE_URL` has the general form `postgresql://USER:PASSWORD@127.0.0.1:5432/DATABASE`; URL-encode special characters in credentials. Do not commit `.env`.

Apply the checked-in schema migrations, then start the app:

```powershell
alembic upgrade head
python -m telegram_ai_agent.main
```

If PowerShell blocks activation, use `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that PowerShell session, then activate the virtual environment again.

### Linux and macOS

Install Python 3.12, PostgreSQL client/server tools, and (for local video rendering) FFmpeg/FFprobe. Create a PostgreSQL role and database with schema privileges. Then run:

```bash
git clone <repository-url>
cd AutoShorts-AI-Webhook
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
```

Edit `.env`, then initialize and start:

```bash
alembic upgrade head
python -m telegram_ai_agent.main
```

### Database migrations

The application does **not** apply migrations on startup. Run `alembic upgrade head` manually against the intended database before launching a new installation. The checked-in migrations create the conversation, checkpoint-support, Telegram receipt, story-job, audio/video, and YouTube workflow tables. Do not point migration commands at a production database unless that change is planned and backed up.

## Configuration reference

Copy `.env.example` to `.env`. Required values are `TELEGRAM_BOT_TOKEN`, `TELEGRAM_WEBHOOK_SECRET`, `TELEGRAM_WEBHOOK_URL`, `GROQ_API_KEY`, `TAVILY_API_KEY`, and `DATABASE_URL`. Values below are configuration names and purposes; no credentials are included here. Defaults are those in `.env.example` or application settings.

### Core service and AI

| Variable | Purpose | Required |
| --- | --- | --- |
| `TELEGRAM_BOT_TOKEN` | Telegram bot API credential. | Yes |
| `TELEGRAM_WEBHOOK_SECRET` | Secret checked against Telegram's webhook request header. | Yes |
| `TELEGRAM_WEBHOOK_URL` | Public HTTPS base URL; startup appends the configured path. | Yes |
| `TELEGRAM_WEBHOOK_PATH` | FastAPI POST route, default `/telegram/webhook`. | No |
| `WEBHOOK_HOST` | Local bind address; Compose overrides to `0.0.0.0`. | No |
| `WEBHOOK_PORT` | HTTP port, default `8012`. | No |
| `TMPDIR` | Temporary-file directory. | No |
| `GROQ_API_KEY` | Groq chat/story model credential. | Yes |
| `GROQ_MODEL` | Groq model identifier. | No |
| `TAVILY_API_KEY` | Tavily web search credential. | Yes |
| `DATABASE_URL` | PostgreSQL connection URL. | Yes |
| `TEST_DATABASE_URL` | Optional isolated test database; tests require the database name `telegram_ai_agent_test`. | Tests only |
| `LOG_LEVEL` | Application log level. | No |
| `LLM_TIMEOUT_SECONDS` | Model request timeout. | No |
| `MAX_MESSAGE_LENGTH` | Maximum inbound text length accepted by the chat handler. | No |
| `LANGGRAPH_STRICT_MSGPACK` | Strict LangGraph checkpoint serialization setting. | No |
| `MAX_CONTEXT_TOKENS` | Overall bounded chat context budget. | No |
| `KEEP_RECENT_CONTEXT_TOKENS` | Recent conversation context budget. | No |
| `CONTEXT_RESERVED_TOKENS` | Context reserved for instructions and tools. | No |
| `GROQ_MAX_RETRIES` | Bounded model retry count. | No |
| `GROQ_MAX_INLINE_RETRY_AFTER_SECONDS` | Maximum wait handled inline for a provider rate limit. | No |
| `GROQ_MAX_CONCURRENT_REQUESTS` | Shared concurrent Groq request limit. | No |
| `GROQ_RETRY_BASE_SECONDS` | Base delay for model retries. | No |
| `GROQ_RETRY_MAX_SECONDS` | Maximum model retry delay. | No |
| `GROQ_MAX_OUTPUT_TOKENS` | Chat response token cap. | No |
| `STORY_MAX_OUTPUT_TOKENS` | Story generation token cap. | No |

### Search and story jobs

| Variable | Purpose | Required |
| --- | --- | --- |
| `TAVILY_MAX_RESULTS` | Maximum compact search results. | No |
| `TAVILY_RESULT_MAX_CHARS` | Character limit per result summary. | No |
| `TAVILY_TIMEOUT_SECONDS` | Tavily request timeout. | No |
| `TAVILY_MAX_RETRIES` | Bounded retry count for transient Tavily failures. | No |
| `STORY_ENGLISH_NARRATION_WPM` | English story duration estimate in words per minute. | No |
| `STORY_HINDI_NARRATION_WPM` | Hindi/Hinglish duration estimate in words per minute. | No |
| `STORY_MAX_REVISION_ATTEMPTS` | Duration revision limit. | No |
| `STORY_MAX_LANGUAGE_CORRECTION_ATTEMPTS` | Language correction limit. | No |
| `STORY_MAX_EMOTION_ATTEMPTS` | Emotion-analysis attempt limit. | No |
| `STORY_MAX_CONCURRENT_JOBS` | Story worker concurrency. | No |
| `STORY_MAX_JOB_ATTEMPTS` | Maximum story job attempts. | No |
| `STORY_JOB_LEASE_SECONDS` | Story job lease duration. | No |
| `STORY_WORKER_POLL_SECONDS` | Story worker polling interval. | No |

### Audio and video

| Variable | Purpose | Required |
| --- | --- | --- |
| `GEMINI_API_KEY` | Gemini TTS credential. | Audio only |
| `STORY_AUDIO_STORAGE_DIR` | Persistent local WAV storage directory. | Audio only |
| `GEMINI_TTS_TIMEOUT_SECONDS` | TTS request timeout. | No |
| `GEMINI_TTS_MAX_ATTEMPTS` | Bounded TTS attempts. | No |
| `GEMINI_TTS_RETRY_BASE_SECONDS` | TTS retry delay base. | No |
| `STORY_AUDIO_MAX_CONCURRENT_JOBS` | Audio worker concurrency. | No |
| `STORY_AUDIO_JOB_LEASE_SECONDS` | Audio job lease duration. | No |
| `STORY_VIDEO_ENABLED` | First required video feature switch. | Video only |
| `STORY_VIDEO_WORKER_ENABLED` | Second required video worker switch. | Video only |
| `STORY_VIDEO_ENQUEUE_AFTER` | Timezone-aware cutoff to prevent historical auto-enqueue. | Video only |
| `STORY_VIDEO_STORAGE_DIR` | Persistent final-video and job artifact directory. | Video only |
| `STORY_VIDEO_SCENE_STORAGE_DIR` | Persistent generated scene image directory. | No |
| `STORY_VIDEO_MAX_CONCURRENT_JOBS` | Video worker concurrency. | No |
| `STORY_VIDEO_MAX_ATTEMPTS` | Video job attempt limit. | No |
| `STORY_VIDEO_LEASE_SECONDS` | Video job lease duration. | No |
| `STORY_VIDEO_POLL_SECONDS` | Video worker polling interval. | No |
| `STORY_VIDEO_HTTP_TIMEOUT_SECONDS` | Image provider request timeout. | No |
| `STORY_VIDEO_FFMPEG` | FFmpeg executable name/path. | No |
| `STORY_VIDEO_FFPROBE` | FFprobe executable name/path. | No |
| `STORY_VIDEO_MUSIC_DIR` | Optional local genre-named audio files for background music. | No |
| `CLOUDFLARE_ACCOUNT_ID` | Cloudflare account used for scene image generation. | Video only |
| `CLOUDFLARE_API_TOKEN` | Cloudflare image API token. | Video only |

Audio starts only when Gemini and audio storage are configured. Video also requires both enable flags, the cutoff, storage, and Cloudflare settings. Worker startup checks database schema and local dependencies; incomplete prerequisites leave the worker disabled.

### YouTube publishing

| Variable | Purpose | Required |
| --- | --- | --- |
| `YOUTUBE_UPLOAD_ENABLED` | Enables the YouTube upload workflow. | YouTube only |
| `YOUTUBE_DEFAULT_PRIVACY_STATUS` | Default publication privacy: `private`, `unlisted`, or `public`. | No |
| `YOUTUBE_UPLOAD_ENQUEUE_AFTER` | Timezone-aware cutoff for eligible video jobs. | YouTube only |
| `YOUTUBE_OAUTH_CLIENT_ID` | Google OAuth client ID. | YouTube only |
| `YOUTUBE_OAUTH_CLIENT_SECRET` | Google OAuth client secret. | YouTube only |
| `YOUTUBE_OAUTH_REDIRECT_URI` | Public HTTPS callback ending in `/youtube/oauth/callback`. | YouTube only |
| `YOUTUBE_TOKEN_ENCRYPTION_KEY` | Fernet key used to encrypt saved account tokens. Preserve it across restarts. | YouTube only |
| `YOUTUBE_OAUTH_BIND_HOST` | Local OAuth callback listener address. | No |
| `YOUTUBE_OAUTH_BIND_PORT` | Local OAuth callback listener port. | No |
| `YOUTUBE_HTTP_TIMEOUT_SECONDS` | YouTube request timeout. | No |
| `YOUTUBE_MAX_UPLOAD_ATTEMPTS` | Bounded upload attempt count. | No |

YouTube requires the video pipeline and all OAuth/encryption/cutoff settings. See [YouTube publishing](#youtube-publishing) before enabling it.

### R2 and retention

| Variable | Purpose | Required |
| --- | --- | --- |
| `R2_ENABLED` | Enables optional private R2 archive storage. | No |
| `R2_ACCOUNT_ID` | Cloudflare account ID for S3-compatible R2 access. | R2 only |
| `R2_BUCKET_NAME` | R2 bucket name. | R2 only |
| `R2_ACCESS_KEY_ID` | Scoped R2 S3-compatible access key ID. | R2 only |
| `R2_SECRET_ACCESS_KEY` | Scoped R2 S3-compatible secret. | R2 only |
| `MEDIA_RETENTION_DAYS` | Archive retention window; zero disables automatic deletion. | No |
| `LOCAL_SCENE_RETENTION_DAYS` | Local scene cleanup window; zero retains scenes. | No |

### Screenshots

No repository screenshots are currently included. Add genuine, current screenshots here when available; this section intentionally contains no mock images.

## Run locally and check health

Start the application from the activated virtual environment:

```powershell
python -m telegram_ai_agent.main
```

The default listener is `127.0.0.1:8012`. Verify liveness and readiness from another PowerShell window:

```powershell
Invoke-RestMethod http://127.0.0.1:8012/health/live
Invoke-RestMethod http://127.0.0.1:8012/health/ready
```

`/health/live` reports that the process responds. `/health/ready` returns `503` until startup has initialized its Telegram application and verified webhook registration. The app expects a public HTTPS URL even when testing locally; use a tunnel or deployed HTTPS reverse proxy.

## Telegram webhook setup

1. Create a bot with Telegram's BotFather and set its token as `TELEGRAM_BOT_TOKEN`.
2. Generate a webhook secret locally, for example with `python -c "import secrets; print(secrets.token_urlsafe(32))"`, and store it as `TELEGRAM_WEBHOOK_SECRET`.
3. Start an HTTPS tunnel or configure a public reverse proxy to forward the webhook path to the app's port. For Cloudflare Quick Tunnel, the deployment guide uses `cloudflared tunnel --url http://127.0.0.1:8012`.
4. Set `TELEGRAM_WEBHOOK_URL` to the tunnel's HTTPS **base URL** and keep the path in `TELEGRAM_WEBHOOK_PATH` (default `/telegram/webhook`).
5. Start the app. Its startup calls Telegram `setWebhook`, preserves pending updates, and verifies the registered URL. No separate set-webhook command is implemented or needed.
6. Send `/start` to the bot and check `/health/ready` locally.

Requests to the route must include Telegram's `X-Telegram-Bot-Api-Secret-Token` header. The application validates that header, bounds the JSON body, records update receipts in PostgreSQL, and processes each update through the registered handlers.

## Docker Compose

Docker Compose starts one application container and a named volume for local media. It does not start PostgreSQL. Configure `DATABASE_URL` to a reachable PostgreSQL service; from inside the container, `localhost` refers to the container itself. For deployment context and operational caveats, see [`docs/deployment.md`](docs/deployment.md).

```powershell
Copy-Item .env.example .env
# Edit .env and configure required credentials, database, and public webhook URL
docker compose build
docker compose up -d
docker compose ps
Invoke-RestMethod http://127.0.0.1:8012/health/live
Invoke-RestMethod http://127.0.0.1:8012/health/ready
docker compose logs --tail=100 autoshorts-bot
```

Compose binds port `8012` to loopback on the host, maps the media directories into the `autoshorts-storage` named volume, and checks `/health/ready`. To stop the service, use `docker compose stop`. The volume survives ordinary container recreation and `docker compose down`; `docker compose down --volumes` deletes it. Do not scale this service horizontally: only one live instance should own the Telegram token and PostgreSQL advisory lock.

## Story-to-video pipeline

The story queue persists work in PostgreSQL. When the configured story worker completes a story, eligible jobs can be queued for media workers. Audio generation calls Gemini TTS and stores validated WAV files. Video is independently opt-in and also requires audio. Its worker:

1. Builds or reuses a validated seven-scene plan for the story.
2. Generates each scene image through the Cloudflare image API and validates image files.
3. Uses FFmpeg to build a square 1280×1280 video whose scene timings follow the narration duration and whose audio includes the original narration. Optional local genre music may be mixed when a matching file exists.
4. Validates the final MP4 with FFprobe, persists job state, and sends the video to Telegram.

Workers use leases, bounded retries, saved intermediate artifacts, and recovery checks. Install FFmpeg and FFprobe locally when enabling this feature outside Docker. Configuration gates and cutoff fields are documented above; an unset or incomplete gate leaves the worker off.

## YouTube publishing

YouTube is an optional, user-approved path for eligible generated videos. A user can approve or decline upload in Telegram, select Shorts or long-video format, and answer the made-for-kids prompt. The bot then asks the user to connect a channel using Google OAuth. The upload worker stores encrypted OAuth tokens, prepares metadata, and uses resumable upload/recovery state. An upload failure does not remove the Telegram video; the bot can offer reconnect or a bounded retry.

To configure Google Cloud:

1. Create or select a Google Cloud project and enable the **YouTube Data API v3**.
2. Configure the OAuth consent screen and create an OAuth client suitable for the deployment.
3. Register the exact HTTPS `YOUTUBE_OAUTH_REDIRECT_URI`, which must end in `/youtube/oauth/callback`.
4. Set the client ID/secret, redirect URI, a stable valid Fernet `YOUTUBE_TOKEN_ENCRYPTION_KEY`, and a timezone-aware `YOUTUBE_UPLOAD_ENQUEUE_AFTER` cutoff.
5. Enable `YOUTUBE_UPLOAD_ENABLED` only after the video prerequisites and required YouTube database migrations are present.

The callback is served through the application route and proxied to the configured local OAuth listener. The public domain must route that callback to the app. Keep the encryption key stable; replacing it makes previously encrypted saved tokens unreadable. Uploads default to private unless configured otherwise.

## Cloudflare R2

R2 support is optional and disabled by default. When enabled with a bucket and scoped S3-compatible credentials, the implementation archives the original WAV and final MP4 media objects and can restore them for recovery. The database stores object metadata and checksums. R2 is not the default storage backend; local persistent storage remains important for active pipeline artifacts. `MEDIA_RETENTION_DAYS` must remain zero unless R2 is enabled; zero means no automatic archive deletion.

## Tests

Install test dependencies with `python -m pip install -r requirements.txt`. The test suite uses pytest and pytest-asyncio. Database tests are designed to reject database names other than `telegram_ai_agent_test`; set `TEST_DATABASE_URL` only to a dedicated test database. Never point tests at a production database.

```powershell
python -m pytest -q
```

## Troubleshooting

| Symptom | Check |
| --- | --- |
| `/health/ready` remains unavailable | Inspect sanitized startup logs. Check database connectivity/schema and confirm public HTTPS webhook settings; readiness requires successful Telegram registration and URL verification. |
| Telegram webhook registration fails | Confirm the HTTPS base URL is externally reachable, the secret is present and valid, the proxy forwards the configured path, and the tunnel URL has not changed. |
| Database connection fails | Check PostgreSQL reachability, credentials, database name, TLS parameters, and that migrations were applied to this database. Do not use `localhost` in a container for a host database. |
| Search is unavailable | Check `TAVILY_API_KEY`, network access, provider limits, and logs. A failed search does not produce fabricated sources. |
| Audio worker is disabled | Check `GEMINI_API_KEY`, `STORY_AUDIO_STORAGE_DIR`, write access, and the audio schema migration. |
| Video worker is disabled | Check both video flags, timezone-aware enqueue cutoff, audio prerequisites, Cloudflare settings, writable persistent paths, FFmpeg/FFprobe, and video schema migrations. |
| YouTube worker is disabled | Check full OAuth/encryption/cutoff settings, video worker readiness, and YouTube migrations. |
| Media is missing after container recreation | Confirm the named volume is mounted and the Compose project name is unchanged. Avoid `docker compose down --volumes` when retaining media. |

For container details, consult [`docs/deployment.md`](docs/deployment.md). Avoid HTTP debug logging and never print `.env` contents while diagnosing issues.

## Security

- Keep `.env`, tokens, OAuth secrets, encryption keys, database URLs, and R2 credentials out of Git and logs.
- Use a strong, private webhook secret and HTTPS. The route validates Telegram's secret header using a constant-time comparison.
- Restrict database and R2 credentials to the required services and permissions. Keep PostgreSQL network access limited to trusted hosts.
- Preserve `YOUTUBE_TOKEN_ENCRYPTION_KEY` securely and back it up separately; it is needed to decrypt stored OAuth tokens.
- Use persistent storage with access limited to the service account. Do not expose the local health/OAuth listener unnecessarily.
- The included `.gitignore` excludes `.env`; verify that no secrets are staged before publishing changes.

## FAQ

<details>
<summary>Does Docker Compose include PostgreSQL?</summary>

No. Compose runs the application only. Configure `DATABASE_URL` for an existing reachable PostgreSQL instance.

</details>

<details>
<summary>Do I need to register the Telegram webhook manually?</summary>

No. The app registers and verifies it during startup using `TELEGRAM_WEBHOOK_URL`, `TELEGRAM_WEBHOOK_PATH`, and `TELEGRAM_WEBHOOK_SECRET`.

</details>

<details>
<summary>Are audio, video, YouTube, and R2 enabled by default?</summary>

No. Each is optional. Audio needs Gemini and storage; video needs audio plus both video switches, Cloudflare settings, and its cutoff; YouTube needs video and complete OAuth settings; R2 requires its own enable flag and credentials.

</details>

<details>
<summary>Does the app automatically create or migrate its database?</summary>

No. Create the PostgreSQL database and run `alembic upgrade head` before first startup. Compose does not run migrations.

</details>

<details>
<summary>Can I run multiple app containers?</summary>

The deployment guide specifies one live application instance per Telegram token/database advisory lock. Do not horizontally scale this Compose service.

</details>

## Contributing

Contributions are welcome. Open an issue to discuss substantial changes, then submit a focused pull request with a clear description. Keep credentials and generated media out of commits. For code changes, run the relevant tests and include the result in the pull request. Update documentation when commands, configuration, or runtime behavior changes.

## License

No license file or license declaration is present in the repository. All rights remain with the respective copyright holder until a license is added.
