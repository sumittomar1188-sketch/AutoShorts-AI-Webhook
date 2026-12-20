# AutoShorts AI deployment preparation

## Runtime and image

The supported interpreter is Python 3.12.x (`pyproject.toml` rejects 3.13+).
`requirements-runtime.txt` is the production dependency list; `requirements.txt`
adds pytest only. There is no dependency lock file, so pin an approved lock or
image digest before a production release. Faster Whisper is not used and is not
installed; subtitle generation remains disabled.

The Dockerfile builds a Linux AMD64 image on Python 3.12 Debian Bookworm and
installs FFmpeg/FFprobe. The image never copies `.env`, backups, dumps, local
media, credentials, or test artifacts. Use the platform environment store for
secrets. The process exposes only a dependency-free `/health/live` and
`/health/ready` listener. It binds `X_ZOHO_CATALYST_LISTEN_PORT`, then `PORT`,
then 9000. Readiness becomes healthy only after PostgreSQL/checkpointer startup.
Compose uses Docker's rotating `json-file` log driver. In hosted deployments,
route stdout/stderr to the platform log service and set a retention policy.

## Local Docker test (owner-controlled)

Docker Compose intentionally puts the bot behind the `polling` profile. Do not
start it while another process uses the same Telegram token. Use an isolated
test Telegram bot and the dedicated `telegram_ai_agent_test` database.

```powershell
Set-Location C:\Users\hp\Desktop\telegram_bot
Copy-Item .env.example .env.docker
# Edit .env.docker locally with isolated test credentials and
# DATABASE_URL for telegram_ai_agent_test; never commit or print that file.
docker compose --profile polling build
docker compose --profile polling up
Invoke-WebRequest http://127.0.0.1:9000/health/live
Invoke-WebRequest http://127.0.0.1:9000/health/ready
```

The last three commands start the application and its long-polling owner. They
are not run by this preparation task. Stop with Ctrl+C; Compose allows 45
seconds for worker cleanup. The Compose volume is for local persistence only.

## PostgreSQL and migration

The new additive migration `0010_story_media_objects` creates one metadata-only
table containing the exact user/story association, one of two allowed media
kinds, private object key, checksum, size, duration, status and optional expiry.
It does not rewrite story, audio, video, checkpoint, approval, or publication
rows. Its downgrade drops only this new table and index; do not downgrade after
R2 data has been written unless the object metadata has been independently
preserved. Apply this migration only through an owner-approved staging change;
this task does not apply it to any database.

## R2

R2 is disabled unless `R2_ENABLED=true` and all four R2 settings are valid. Use
a private bucket and an API token restricted to that bucket. The client uses
the account endpoint `https://<account-id>.r2.cloudflarestorage.com`, region
`auto`, and S3-compatible credentials. Object names are deterministic:

```text
users/{telegram_user_id}/{story_job_id}/narration.wav
users/{telegram_user_id}/{story_job_id}/final_video.mp4
```

No scene image is uploaded. A pending metadata record is committed before each
PUT; completed object metadata records checksum, size, duration and expiration.
On restart, workers download only objects associated with the exact user and
story and verify byte count and SHA-256 before reuse. A pending upload whose
object already exists can be finalized from a verified download. WAV is
reused rather than regenerated when its stored object is valid. Final MP4 is
reused only after checksum, FFprobe format/codec/dimensions/FPS/audio-duration
checks and full FFmpeg decode succeed.

`MEDIA_RETENTION_DAYS=0` and `LOCAL_SCENE_RETENTION_DAYS=0` retain indefinitely.
If configured, R2 deletion is restricted to expired assets after a durable NO
or unavailable consent state and only when no YouTube publication row exists.
Local scene cleanup removes only generated scene image files for the same
terminal state; it preserves scene plans, narration and MP4. Existing published
or recoverable YouTube records are excluded. Review retention settings against
your user-data and YouTube recovery policy before enabling deletion.

## Polling ownership and AppSail

The existing local token-hash file lock remains. A PostgreSQL session advisory
lock is now acquired in PTB `post_init`, before `Application.start()` and before
`Updater.start_polling()`. The owning connection is held for the process
lifetime. A second instance fails startup. A heartbeat loss requests PTB to
stop; normal shutdown releases the lock after workers stop and before engine
disposal. A process/container crash releases the session lock when PostgreSQL
closes the connection.

This is a PostgreSQL **session advisory lock**, not a TTL lease row. Renewal is
a bounded `SELECT 1` heartbeat; a stalled heartbeat stops the PTB application.
PostgreSQL releases a session lock when it detects that the connection has
closed. This has no application-defined expiry timer. The database/network
stack determines how quickly a dead TCP session is detected, and no database
lock can fence a process that remains alive but is partitioned from PostgreSQL
while still able to reach Telegram. Keep one configured replica, use bounded
heartbeat timeouts, monitor ownership-loss shutdowns, and deploy behind a
supervisor that terminates unhealthy instances. Do not claim a strict
split-brain guarantee from this lock.

Zoho's current AppSail documentation says instances can scale out at the
request threshold, scale down when load reduces, inactive instances are scaled
down after five minutes, a service has five instances by default, the listener
must start within ten seconds, and each inbound request must finish within 30
seconds. See [AppSail Basics](https://docs.zoho.com/en/serverless/help/appsail/appsail-basics/)
and [AppSail configuration](https://docs.zoho.com/en/serverless/help/appsail/appsail-configurations/).
Those limits do not establish a supported always-on, single-process worker
contract. Treat AppSail as a non-production experiment only until Zoho confirms
an always-on single instance, no scale-out, and shutdown behavior acceptable for
the poller and workers. A health listener alone does not prove poller uptime.
Recommended production hosting is a single always-on Linux container/VM with
restart supervision and persistent PostgreSQL; keep the same distributed lock.
This implementation does not switch to webhooks.

For the experiment, build (do not run) an AMD64 image locally, push it to an
owner-controlled registry, create a Custom Runtime AppSail service, set the
service port to use `X_ZOHO_CATALYST_LISTEN_PORT`, configure only one instance
if the console permits it, and configure all secrets in Catalyst's environment
settings. Do not include `.env.docker` in the image. Verify `/health/ready` and
worker startup from sanitized logs before allowing any real bot token. An
AppSail public OAuth callback is routed through the health listener on the
platform port to the local aiohttp callback port; register the exact public
HTTPS URL ending `/youtube/oauth/callback` in Google Cloud Console. The internal
callback listener is not exposed directly.

## Google OAuth public access

The application currently requests exactly:

* `https://www.googleapis.com/auth/youtube.upload` for `videos.insert` and
  resumable upload.
* `https://www.googleapis.com/auth/youtube.readonly` for `channels.list` with
  `mine=true` to verify and associate the user's channel.

No OpenID/profile/email scope is requested. Google documents these as YouTube
Data API permissions and says scope categories are shown in Cloud Console;
confirm the exact sensitive/restricted classification for this OAuth project
there. Google warns that unapproved sensitive/restricted requests can show an
unverified warning and a lifetime 100-new-user cap even after publishing the
External app as In production: [scope list](https://developers.google.com/identity/protocols/oauth2/scopes),
[audience and user cap](https://support.google.com/cloud/answer/15549945?hl=en_).

Owner-only Google Cloud Console steps: use an External production project;
enable YouTube Data API v3; configure the production branding, app homepage,
public privacy policy and verified domain; add only the two scopes above; enter
the exact public HTTPS callback URI; submit verification if Console classifies
either scope as sensitive/restricted; provide scope-specific justification and
an unlisted verification demo showing consent, channel verification and the
user-approved upload. Do not publish or switch the live OAuth project until the
owner confirms the project, callback and review status. Existing refresh tokens
remain encrypted and user-scoped; this code does not migrate or revoke them.

An External app in **Testing** is limited to 100 listed test users, and Google
states that testing authorizations and refresh tokens expire after seven days.
Publishing the consent app as **In production** removes the testing-user list
restriction but does not itself verify sensitive/restricted scopes; an
unverified warning and a lifetime new-user cap may still apply. Check the live
Cloud Console scope classification and complete verification before inviting
general Telegram users. [Google's audience guidance](https://support.google.com/cloud/answer/15549945?hl=en_).

## Staged smoke-test order

Use a staging database and isolated bot/account, with each optional feature
enabled only for its own test. Do not process existing production jobs.

1. Verify PostgreSQL connectivity and Alembic head in a disposable staging DB.
2. Confirm exactly one owner acquires the advisory lock; a second process must
   fail before polling. Stop the test owner cleanly and verify reacquisition.
3. With an isolated bot, verify Bot API connectivity and one controlled update.
4. Verify Groq generation and Tavily with explicitly synthetic prompts.
5. Verify Gemini Kore WAV generation, checksum persistence and R2 round-trip.
6. Verify Cloudflare FLUX with one synthetic scene and FFmpeg/FFprobe with a
   synthetic seven-scene fixture.
7. Verify OAuth callback/state with a staging Google project; do not upload.
8. Upload only a newly created, explicitly approved test publication, never an
   existing queued or published video. Confirm YouTube URL and Telegram notice.

The automated suite must use mocks for all providers and only
`telegram_ai_agent_test` for PostgreSQL integration tests. These tests do not
prove live provider delivery or AppSail suitability.

## PostgreSQL configuration and test isolation

`DATABASE_URL` is the application connection string. The container must use a
database host reachable from inside the container: for PostgreSQL running on
the same Docker Desktop machine use `host.docker.internal`, not `localhost`; for
hosted PostgreSQL use the provider's DNS name and port. Permit inbound access
only from the deployment network and use a database role with only the app's
required privileges. URL-encode reserved characters in usernames/passwords.
For hosted PostgreSQL use the provider's TLS settings and CA instructions. The
application converts a libpq-style `sslmode` query option to asyncpg's `ssl`
option; `checkpoint_database_url` retains the psycopg-compatible `sslmode`.
Use `verify-full` with a trusted CA where supported rather than disabling TLS.
The connection pool is bounded (`pool_size=20`, `max_overflow=20`, 10-second
pool/connect timeouts, and `pool_pre_ping`). Set the provider's connection cap
to accommodate one application instance plus maintenance/checkpointer
connections; keep a single polling instance.

Automated database tests read only the process environment variable
`TEST_DATABASE_URL`; they do not load it from `DATABASE_URL` or from `.env`.
It must point to a separately provisioned `telegram_ai_agent_test` database
using credentials that authenticate to that database. The tests create uniquely
named schemas and drop only those schemas inside that test database. Never
derive its password from the production URL. On Windows, enter the dedicated
test URL into a hidden prompt for one test process:

```powershell
$secureTestUrl = Read-Host -AsSecureString "Dedicated telegram_ai_agent_test URL"
$env:TEST_DATABASE_URL = [System.Net.NetworkCredential]::new("", $secureTestUrl).Password
try {
    .\.venv\Scripts\python.exe -m pytest -q --ignore=tests/temp
} finally {
    Remove-Item Env:TEST_DATABASE_URL -ErrorAction SilentlyContinue
}
```

The PostgreSQL service can be reachable while authentication still fails. A
PostgreSQL authentication error must be resolved by the database owner using a
test-only role and credential; do not change `pg_hba.conf`, reuse production
credentials, or reset a shared role as a workaround. `tests/temp` contains
legacy test-run artifacts with an ACL-protected child. Do not change that ACL
or delete the directory to make collection pass. Inspect it with the owner or
administrator; if it contains source tests, grant this account read/list access
to that specific test-owned subtree before running an unfiltered suite.

If `telegram_ai_agent_test` already exists, the database administrator can
grant only the privileges needed for disposable, schema-scoped tests:

```sql
GRANT CONNECT, CREATE ON DATABASE telegram_ai_agent_test TO test_role;
```

Do not create a missing database or change a shared role without the database
owner's approval. The test role should not have access to the application DB.

## Migration and database backup/recovery

Migration `0010_story_media_objects` is the current source-code head. Its
upgrade creates only a media metadata table and expiry index. It has a
restricting foreign key to `story_jobs`; it does not rewrite existing records.
The downgrade drops this new metadata table and index, so do not downgrade
after R2 object metadata has been written unless the metadata has been backed
up and recovery implications accepted. No production migration was run as part
of this preparation.

Before a deployment migration, verify the connection target by printing only
the database name, review `alembic current` and `alembic heads`, and make a
custom-format dump. Use a protected PostgreSQL password file (`PGPASSFILE`)
with an ACL restricted to the deployment account; never place passwords in the
command line or source tree:

```powershell
$env:PGPASSFILE = Join-Path $env:APPDATA "postgresql\pgpass.conf"
$backup = Join-Path (Get-Location) ("backups\telegram_ai_" + (Get-Date -Format yyyyMMdd_HHmmss) + ".dump")
New-Item -ItemType Directory -Force (Split-Path $backup) | Out-Null
pg_dump --format=custom --file=$backup --host=<postgres-host> --port=5432 --username=<backup-role> --dbname=<database-name>
if ($LASTEXITCODE -ne 0) { throw "pg_dump failed" }
if ((Get-Item -LiteralPath $backup).Length -le 0) { throw "Backup is empty" }
pg_restore --list $backup | Out-Null
if ($LASTEXITCODE -ne 0) { throw "pg_restore could not read the archive" }
```

For a restore drill, provision a **separate recovery database** and restore
there only. Do not use `--clean` against an application database:

```powershell
createdb --host=<recovery-host> --port=5432 --username=<recovery-role> <recovery-database>
pg_restore --no-owner --host=<recovery-host> --port=5432 --username=<recovery-role> --dbname=<recovery-database> $backup
```

Keep the source backup, dump, environment secret recovery, R2 access recovery,
and Google OAuth encryption key in separate protected storage. The Fernet key
must be restored exactly or existing encrypted YouTube refresh tokens cannot
be decrypted. Do not report a restore tested until it has succeeded against a
separate recovery database.

## Second-laptop transfer and staging deployment

This workspace has no Git repository/remote. Create or use an owner-controlled
private repository only after reviewing the ignored-file list; do not commit
`.env`, `.env.docker`, backups, dumps, media, or tokens. These commands are a
template and do not run on this laptop:

```powershell
# On the source laptop, after reviewing the staged files for secrets:
Set-Location C:\Users\hp\Desktop\telegram_bot
git init -b main
git add .
git status --short
git commit -m "Prepare AutoShorts AI deployment"
# Add a remote only after its owner and access policy are approved.

# On the second laptop:
git clone <approved-private-repository-url> telegram_bot
Set-Location .\telegram_bot
Copy-Item .env.example .env.docker
notepad .env.docker
# Fill the file with that environment's secrets and a staging DATABASE_URL.
# Do not commit it. Do not use production credentials for staging tests.
```

On the second laptop, download `Docker Desktop Installer.exe` from the official
[Windows installation instructions](https://docs.docker.com/desktop/setup/install/windows-install/).
For the recommended per-user install, run the downloaded installer and start
Docker Desktop. The current documented PowerShell form is:

```powershell
Start-Process '.\Docker Desktop Installer.exe' -Wait -ArgumentList 'install', '--user'
Start-Process "$env:LOCALAPPDATA\Programs\DockerDesktop\Docker Desktop.exe"
docker version
```

Wait until the Linux container engine is ready. Then use these **staging-only**
commands:

```powershell
docker version
docker compose --profile polling build
docker compose run --rm --no-deps autoshorts-bot python -m alembic current
docker compose run --rm --no-deps autoshorts-bot python -m alembic heads
```

Before `upgrade head`, confirm the effective `DATABASE_URL` names the intended
staging database, make and verify a backup, and confirm the only pending change
is understood. Then (staging only):

```powershell
docker compose run --rm --no-deps autoshorts-bot python -m alembic upgrade head
docker compose --profile polling up -d
docker compose ps
Invoke-RestMethod http://127.0.0.1:9000/health/live
Invoke-RestMethod http://127.0.0.1:9000/health/ready
docker compose logs --tail=100 autoshorts-bot
docker compose --profile polling stop
docker compose --profile polling start
docker compose --profile polling down
```

`up` starts Telegram polling and workers. Run it only when the staging token is
isolated and no other process owns that token. Never use a command above to
migrate production until the production database identity, backup, pending
migration, and approval have been checked separately.
