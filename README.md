# Telegram AI Agent — Phase 1

An async, multi-user Telegram assistant built with Python 3.12, LangChain/LangGraph, Groq, Tavily, SQLAlchemy, Alembic, and PostgreSQL. Telegram users have independent conversations. LangGraph checkpoints and the searchable conversation/message records are stored in PostgreSQL; `/newchat` creates a fresh checkpoint thread and retains the old history.

## Architecture

`telegram_ai_agent/bot` handles Telegram updates, `agents` owns model and tool configuration, and `database` owns SQLAlchemy persistence. The graph receives a stable conversation `thread_id`; the LangGraph PostgreSQL checkpointer owns conversational state while the application tables provide user-facing audit/history records. An in-process FIFO queue preserves same-user update ordering, and PostgreSQL advisory locks coordinate turns across processes. The separate workflow modules leave room for later agent workflows without coupling them to Telegram handlers.

## Windows PowerShell setup

Run these commands from the project directory. Python 3.12 and PostgreSQL must be installed.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
```

Create a PostgreSQL role and database. The first command opens `psql` and prompts for the PostgreSQL administrator password:

```powershell
& 'C:\Program Files\PostgreSQL\18\bin\psql.exe' -U postgres -h localhost -d postgres
```

At the `psql` prompt, run:

```sql
CREATE ROLE telegram_bot LOGIN PASSWORD 'replace-with-a-strong-password';
CREATE DATABASE telegram_ai_agent OWNER telegram_bot;
CREATE DATABASE telegram_ai_agent_test OWNER telegram_bot;
\q
```

Set `TELEGRAM_BOT_TOKEN`, `GROQ_API_KEY`, `GROQ_MODEL`, `TAVILY_API_KEY`, and `DATABASE_URL` in `.env`. Use `postgresql://telegram_bot:...@localhost:5432/telegram_ai_agent` for `DATABASE_URL`. Keep `.env` private; it is ignored by Git.

Apply migrations and run the local FastAPI webhook server:

```powershell
python -m alembic upgrade head
python -m telegram_ai_agent
```

Set `TELEGRAM_WEBHOOK_SECRET` to a random 32-byte URL-safe token and `TELEGRAM_WEBHOOK_URL` to the public HTTPS base URL before startup. The app registers `TELEGRAM_WEBHOOK_URL` plus `/telegram/webhook` with Telegram, verifies the registered URL, and preserves pending updates. It keeps the webhook registered when the local process stops. Health routes are `/health/live` and `/health/ready`; the YouTube OAuth callback remains at `/youtube/oauth/callback`.

For a local request smoke test, start the server in one PowerShell window and run in another (replace the secret with the value in `.env`):

```powershell
$headers = @{ 'X-Telegram-Bot-Api-Secret-Token' = $env:TELEGRAM_WEBHOOK_SECRET }
Invoke-RestMethod http://127.0.0.1:8012/health/live
Invoke-WebRequest -Method Post -Uri http://127.0.0.1:8012/telegram/webhook -Headers $headers -ContentType 'application/json' -Body '{"update_id":1}'
```

To receive actual Telegram updates locally, expose this port through a trusted HTTPS tunnel and set `TELEGRAM_WEBHOOK_URL` to that tunnel's HTTPS base URL. Startup registers it using the configured secret; shutdown does not call `deleteWebhook`.

For tests that exercise PostgreSQL, create a separate test database and set `TEST_DATABASE_URL` in the current PowerShell session before running:

```powershell
$env:TEST_DATABASE_URL = 'postgresql+asyncpg://telegram_bot:password@localhost:5432/telegram_ai_agent_test'
python -m pytest -q
```

The database integration fixture creates and drops a uniquely named schema in that test database. It does not use `DATABASE_URL` or touch the application database.

For the single-container Docker deployment on another laptop, follow [docs/deployment.md](docs/deployment.md). Compose uses the remote PostgreSQL URL from `.env`, a persistent named storage volume, and the FastAPI webhook entry point; it does not start a PostgreSQL container.

## Behavior and operations

- `/start` creates or resumes the active conversation.
- `/newchat` deactivates the current conversation and creates another without deleting saved rows or checkpoints.
- Text messages are validated and committed before model invocation; a model failure therefore does not discard the user message.
- `MAX_CONTEXT_TOKENS`, `KEEP_RECENT_CONTEXT_TOKENS`, and `CONTEXT_RESERVED_TOKENS` set the approximate message budget, recent-history retention, and space reserved for system/tool instructions. Old checkpointed turns are summarized as the budget approaches; an additional pre-model limiter drops whole oldest turns when needed.
- `GROQ_MAX_RETRIES`, `GROQ_RETRY_BASE_SECONDS`, `GROQ_RETRY_MAX_SECONDS`, `GROQ_MAX_CONCURRENT_REQUESTS`, and `LLM_TIMEOUT_SECONDS` control bounded retries and per-process request concurrency. 429/connection/timeout/transient server errors may be retried; non-retryable errors such as 413 are not. Retries and a local concurrency cap cannot prevent account-level rate limits.
- `GROQ_MAX_OUTPUT_TOKENS` caps chatbot output. `STORY_MAX_OUTPUT_TOKENS` independently reserves a larger completion budget for full-length Story Agent narration and revisions. Tavily uses basic search, a small result count, truncated snippets, a timeout, and at most one tool call per agent turn.
- Tavily failures produce an explicit tool error with no synthetic results or citations. Automated tests mock Tavily; a live search still requires a valid key and network access.
- Factual/current questions require a Tavily tool call unless the user opts out; greetings suppress search. Outgoing replies use escaped Telegram HTML, and links are accepted only when the matching URL appeared in a Tavily result from that turn.
- The assistant identifies itself as AutoShorts AI and is instructed to preserve uncertainty for unsupported factual claims and to answer in Hindi, English, or Hinglish as appropriate.
- `/story <idea>` queues a direct story request; `/story` opens a per-user Story Studio with genre buttons, an idea step, and optional instructions. `/cancelstory` requests cancellation of the user's latest active job. Story jobs run in a separate checkpointed LangGraph workflow and are stored in PostgreSQL for restart recovery.
- Story durations support 1–150 seconds and default to 150 seconds when omitted. English and Hindi narration estimates use their own configurable words-per-minute rates. Stories are revised at most `STORY_MAX_REVISION_ATTEMPTS` times, then analyzed for emotions in a separately validated JSON stage.
- `STORY_MAX_CONCURRENT_JOBS`, `STORY_MAX_JOB_ATTEMPTS`, `STORY_JOB_LEASE_SECONDS`, and `STORY_WORKER_POLL_SECONDS` bound background work and allow expired claims to be recovered after restart. Emotion analysis is retried at most `STORY_MAX_EMOTION_ATTEMPTS` times.
- Hindi and Hinglish story output is checked for Devanagari prose before duration validation. A mismatched result is corrected up to `STORY_MAX_LANGUAGE_CORRECTION_ATTEMPTS`; story text, numbers, names, and limited borrowed words are considered by the validator.
- Telegram story delivery uses an at-most-once recovery policy. Each acknowledged chunk is recorded; a stale `sending` job is marked failed and the user is notified with `/storylast` recovery instructions. A crash after Telegram accepts a chunk but before its database acknowledgement can leave that chunk's outcome uncertain. The worker does not replay uncertain chunks, avoiding automatic duplicate story sends.
- Alembic `0003` creates only the Story tables; `0004` adds lease, claim-token, and delivery-progress fields. Downgrading `0003` drops Story jobs and Studio drafts; downgrading `0004` removes Story delivery/claim metadata. Neither migration changes existing chat tables or deletes chat history. Back up Story data before downgrades.
- Telegram credentials and API keys are loaded as secret settings and are not written to logs.
- Run `python -m alembic revision --autogenerate -m "describe schema change"` when changing ORM models, inspect the generated file, then apply with `python -m alembic upgrade head`.

