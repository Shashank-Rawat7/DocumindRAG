# DocuMind

DocuMind is a document question-answering application. A user registers, uploads documents
(`.pdf`, `.txt`, `.md`, `.docx`), the backend extracts their text and indexes passages as vector
embeddings in PostgreSQL (pgvector), and the user asks questions that are answered from their own
documents, with citations that point back to the source text.

- **Backend:** FastAPI, SQLAlchemy, Alembic, PostgreSQL with pgvector.
- **Embeddings:** `intfloat/multilingual-e5-small`, loaded from a local Hugging Face cache (never downloaded by the application).
- **Answer generation:** the Groq API (optional: upload and indexing work without it).
- **Frontend:** React, Vite and React Router, in [`frontend/`](frontend/README.md).

This README describes how to set the project up, run it and test it on a developer machine. It makes
no claim that the project is deployed or production-ready.

## How to read the commands in this document

Commands are written for **Windows PowerShell, run from the project root**, and call the virtual
environment's programs directly (`venv\Scripts\python.exe`), so activating the environment is not
required. POSIX equivalents have not been verified and are not given.

No command in this document was executed while it was written. Paths, options and names were checked
against the source code and configuration files. Where a command comes from existing project
documentation or a script docstring, that is said. Every other command is labelled
**(proposed, untested)**: treat it as a starting point and report any difference you find.

## Tested development environment

| Component | Version |
|---|---|
| Python | 3.12.4 |
| Node.js | 26.5.0 |
| npm | 11.17.0 |

These are the versions of the Windows development environment the project is developed and tested
in. They are **not** minimum supported versions, and compatibility with other Python or Node.js
versions has not been established.

The Python dependency set is **not completely pinned**: `requirements.txt` pins most packages
exactly, but `python-jose`, `email-validator`, `pydantic-settings`, `slowapi` and `alembic` are
unpinned, so a fresh install can resolve different versions from the ones used so far.

## Architecture

```
upload --> stored file --> text extraction --> automatic indexing --> ask
(API)      (UPLOAD_DIR)    (background task)   (chunks + embeddings)   (retrieval + answer + citations)
```

| Path | Contents |
|---|---|
| `app/api/` | HTTP routes: health, auth, documents, indexing, chat (`/ask`), conversations |
| `app/core/` | settings, database engine, security, storage, text extraction, rate limiting, middleware |
| `app/crud/`, `app/models/`, `app/schemas/` | database access, SQLAlchemy models, request and response schemas |
| `app/rag/` | chunking, embedder, indexing, retrieval, the chat pipeline, the indexing backfill, the evaluation framework and its command-line tools |
| `migrations/` | Alembic migrations (`alembic.ini` at the root) |
| `scripts/` | thin command-line wrappers around code in `app/rag/` |
| `tests/` | the backend test suite (pytest) |
| `eval/` | the evaluation corpus and the public part of the evaluation dataset |
| `docs/` | runbooks and evaluation notes (listed at the end of this file) |
| `frontend/` | the React application and its tests, including the Playwright browser tests |

All API routes live under `/api/v1`. The application allows cross-origin browser requests only from
the frontend origin `http://localhost:5173` (`app/main.py`).

## Prerequisites

- Windows with PowerShell.
- Docker with the `docker compose` command (runs PostgreSQL with pgvector).
- Python and Node.js with npm. See [Tested development environment](#tested-development-environment).
- Network access and disk space to install the Python packages (`torch` and `transformers` are large) and to download the embedding model once.
- A Groq API key, only if you want live chat answers.

## Quick start

### 1. Start PostgreSQL

```powershell
docker compose up -d
```

`docker-compose.yml` runs the image `pgvector/pgvector:0.8.7-pg16-trixie`, publishes it only on
`127.0.0.1:5434`, keeps data in the named volume `pgdata`, and creates the database `documind_db` on
first start. The user `documind_user` and password `documind_pass` in that file are **local
development defaults** for this container. Other databases (the test database, scratch databases)
are not created for you; see [Backend tests](#backend-tests).

### 2. Create the Python environment and install the dependencies (proposed, untested)

```powershell
python -m venv venv
venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

`requirements-dev.txt` includes `requirements.txt` and adds the test tools (`pytest`, `httpx`,
`psutil`). Use `requirements.txt` alone if you do not intend to run the tests.

### 3. Create `.env`

```powershell
Copy-Item .env.example .env
```

Edit `.env` (it is listed in `.gitignore`; never commit it or paste its contents anywhere). Two
values have no default and must be set:

| Variable | Meaning |
|---|---|
| `DATABASE_URL` | SQLAlchemy URL of the database the application uses. For the compose database: `postgresql://documind_user:documind_pass@localhost:5434/documind_db` |
| `SECRET_KEY` | signing key for access tokens, at least 32 characters |

To generate a key (proposed, untested):

```powershell
venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(48))"
```

The database that `DATABASE_URL` in `.env` names is your **local development database**. Other
commands in this document can be pointed at a different database by setting `DATABASE_URL` in the
PowerShell process; see [Migrations](#5-run-the-database-migrations).

Optional settings, with their defaults (`app/core/config.py`):

| Variable | Default | Meaning |
|---|---|---|
| `APP_NAME` | `DocuMind API` | application title |
| `ENVIRONMENT` | `development` | environment name |
| `ALGORITHM` | `HS256` | token signing algorithm |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | `60` | token lifetime |
| `UPLOAD_DIR` | `uploads` | where uploaded files are stored; read once when the backend starts |
| `MAX_UPLOAD_MB` | `10` | upload size limit |
| `EMBEDDING_MODEL_ID` | `intfloat/multilingual-e5-small` | embedding model |
| `EMBEDDING_MODEL_REVISION` | `614241f622f53c4eeff9890bdc4f31cfecc418b3` | pinned model commit (40 lowercase hex characters) |
| `EMBEDDING_BATCH_SIZE` | `1` | inputs per embedding pass (at least 1) |
| `INDEXING_LEASE_MINUTES` | `15` | how long an indexing worker holds a document (at least 1) |
| `EMBEDDING_WARMUP_ENABLED` | `false` | load the embedding model in the background at start-up; see [Start the backend](#6-start-the-backend-proposed-untested) |

The chat variables (`GROQ_API_KEY`, `CHAT_DAILY_TOKEN_LIMIT`, `CHAT_MODEL`) can also be set in
`.env`; see [Chat configuration](#chat-configuration). The settings object rejects unknown keys, so
a key that it does not define stops the application from starting. A value set in the PowerShell
process environment takes precedence over the same name in `.env`.

### 4. Download the embedding model

Indexing and retrieval load the model **only** from the local Hugging Face cache, at the pinned
revision, with remote downloads disabled. If the model is not cached, the embedder raises `EmbedderUnavailableError` ("cannot load
`<model>@<revision>` from the local cache") and the document is not indexed. Nothing in the
application downloads it, and the repository has no other script for it.

Download it once (proposed, untested; needs network access):

```powershell
venv\Scripts\hf.exe download intfloat/multilingual-e5-small --revision 614241f622f53c4eeff9890bdc4f31cfecc418b3
```

This downloads **the complete pinned revision**: every file in that repository revision, without
any file filter. Its size has not been measured, and it may include files the application does not
use. The command uses the `hf` program installed with the pinned `huggingface-hub` (2.4.0 in the
tested environment).

**Where the cache is.** Neither the application nor the embedder passes a `cache_dir`, and
`transformers` (5.22.1) then falls back to the hub cache of `huggingface_hub`. That library
(`huggingface_hub/constants.py`, 2.4.0) resolves the hub cache, when it is imported, in this order:

1. the `HF_HUB_CACHE` environment variable, if set;
2. otherwise the legacy `HUGGINGFACE_HUB_CACHE` environment variable, if set;
3. otherwise `<HF_HOME>\hub`;
4. where `HF_HOME` is the `HF_HOME` environment variable if set, and otherwise
   `<XDG_CACHE_HOME>\huggingface` if `XDG_CACHE_HOME` is set, and otherwise
   `~\.cache\huggingface` (`~` is your Windows user profile folder).

With none of these variables set, the cache is therefore `~\.cache\huggingface\hub`. The variables
are read when the library is imported, so the download command and the backend must run with the same
values; if you set one of them, set it in both PowerShell windows.

To list what is cached, without network access or any application call (**proposed, untested**; its
exact output format has not been verified):

```powershell
venv\Scripts\hf.exe cache ls --revisions
```

Alternatively, look for the folder
`models--intfloat--multilingual-e5-small\snapshots\614241f622f53c4eeff9890bdc4f31cfecc418b3`
inside the hub cache. Both checks only show what is stored. **Neither proves that the files are
complete or that the application can load the model.** Do not use `hf cache verify` for this: it
compares checksums with the remote and needs the network.

### 5. Run the database migrations

> **Warning: migrations run against whatever `DATABASE_URL` resolves to.** If `DATABASE_URL` is not
> set in your PowerShell process, `alembic` uses the value in `.env`, which is your local
> development database. Migrations create the schema (and the pgvector extension) in an existing
> database; they do **not** create the database itself. Know which database you are targeting
> before you run them.

Optional check of the target before migrating (proposed, untested). It prints only the database
name, makes no database connection and does not print the URL:

```powershell
venv\Scripts\python.exe -c "from app.core.config import settings; from sqlalchemy.engine import make_url; print(make_url(settings.database_url).database)"
```

To target a different database for the current PowerShell window only, create it first and then set
the variable (the `CREATE DATABASE` form is the one this project already uses for its test database):

```powershell
docker compose exec db psql -U documind_user -d documind_db -c "CREATE DATABASE my_scratch_db;"
$env:DATABASE_URL = "postgresql://documind_user:documind_pass@localhost:5434/my_scratch_db"
```

Then migrate (proposed, untested):

```powershell
venv\Scripts\python.exe -m alembic upgrade head
```

`migrations/env.py` ignores the `sqlalchemy.url` line in `alembic.ini` and always uses the
application's `DATABASE_URL`.

### 6. Start the backend (proposed, untested)

```powershell
venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

`--host 127.0.0.1` makes the server listen on the loopback interface only. Port 8000 is what the
frontend expects by default. When it is up, `GET http://localhost:8000/api/v1/health`
answers `{"status": "ok"}`. That route touches no database and no model. The command is derived
from the application's module layout; no script or document in the repository states it.

The embedding model is loaded on first use, which makes the first question after a start slow. For
local development, set `EMBEDDING_WARMUP_ENABLED=true` in `.env` to load it in a background thread
at start-up. The server answers requests during the load; a question sent before the log shows
`embedding warm-up ready` waits for the load to finish. If the log shows `embedding warm-up failed`,
the backend keeps running and the next request that needs the model tries to load it again. Each
server process (including each restart by `--reload`) loads its own copy.

### 7. Start the frontend

```powershell
cd frontend
npm install
npm run dev -- --port 5173 --strictPort
```

The port must be exactly 5173, because the backend allows only that origin. See
[`frontend/README.md`](frontend/README.md) for the frontend's scripts and settings.

## Using the application

The frontend covers these steps in a browser. The same routes can be called directly.

**Route paths in this section are relative to `/api/v1`.** For example, `POST /auth/register` is
served at `/api/v1/auth/register`, and `GET /documents` at `/api/v1/documents`.

### Accounts and authentication

- `POST /auth/register` with `{"email", "password"}` creates an account (201). The email is trimmed and lowercased; the password must be 8 to 72 characters. A duplicate email gives 400.
- `POST /auth/login` returns `{"access_token", "token_type": "bearer"}`. Wrong credentials give 401.
- Send the token as `Authorization: Bearer <token>`. It is a JWT whose subject is the account's email address, signed with `SECRET_KEY`, and it expires after `ACCESS_TOKEN_EXPIRE_MINUTES`. An invalid or expired token gives 401 "Invalid or expired token"; a token for an account that no longer exists gives 401 "User not found".
- `DELETE /auth/me` (204) deletes the account, its documents, chunks, conversations and chat records, and then removes its stored files. File removal happens after the database commit and failures there are only logged, so a 204 does not prove the files are gone.

### Uploading documents

- `POST /documents/upload` takes a multipart `file` and an optional `description` (at most 1,000 characters) and returns the document (201).
- Allowed types are `.pdf`, `.txt`, `.md` and `.docx`, decided **by file extension only**; another extension gives 415. The default size limit is 10 MB (`MAX_UPLOAD_MB`); larger files give 413.
- Files are stored under `UPLOAD_DIR` with a random name. The document's API representation shows `id`, `filename`, `description`, `content_type`, `size_bytes`, `processing_status`, `processing_error`, `created_at` and `searchable`, not the stored name.
- Also available: `GET /documents` (`skip`, `limit` 1 to 100, default 10), `GET`, `PATCH` and `DELETE /documents/{id}`, and `GET /documents/{id}/download`.

### Extraction and indexing

1. **Extraction** runs as a background task after the upload response. `processing_status` moves through `pending`, `processing`, then `completed` or `failed`. A failure keeps a short message in `processing_error`.
2. **Indexing** is queued automatically after extraction, but only for a document whose extraction completed. It splits the text into chunks, embeds them with the pinned model and publishes them. `indexing_status` is empty (never queued) or one of `pending`, `indexing`, `indexed`, `failed`.
3. `GET /documents/{id}/indexing` reports `indexing_status`, `indexing_error`, `indexing_attempt`, `indexed_at`, `index_current`, `published_chunks_present` and `in_progress`. These are facts about stored rows, not a promise that retrieval will return the chunks.
4. `POST /documents/{id}/indexing` queues indexing manually. It answers 409 while extraction is unfinished or failed, 202 with `outcome` `queued` or `already_running`, and 200 with `already_indexed` when there is nothing to do.
5. Background tasks are not durable. If the server stops, or the indexing task never runs, a document can stay `completed` with indexing empty or `pending` until a manual request or the backfill picks it up. If the server stops during an indexing run, the status stays `indexing` until the lease expires; after that a manual request or the backfill can recover it. See [`docs/backfill_indexing_runbook.md`](docs/backfill_indexing_runbook.md) for the backfill.

### Asking questions

- `POST /ask` takes `{"question": "<text>", "conversation_id": <optional integer>}`. Unknown fields are rejected and the types are strict. A question may be at most 2,000 characters.
- The **`Idempotency-Key` header is required** (missing gives 422). Repeating a finished request with the same key replays its result.
- A 200 response has `status` `answered` (with `replayed`, `conversation_id`, the user and assistant messages, and the assistant message's citations) or `no_answer` (nothing relevant was found, with a `detail`). Failures use the fixed error texts in `app/api/chat_errors.py` (404, 409, 429, 500, 502, 503, 504).
- Live chat needs the chat settings below and the cached embedding model.

### Conversations and citations

- `GET /conversations` (`skip`, `limit` 1 to 100, default 20), `GET /conversations/{id}`, `GET /conversations/{id}/messages` and `DELETE /conversations/{id}` (204).
- Each answer's citations record the source document and the text span that supports the answer. `GET /conversations/{conversation_id}/messages/{message_id}/citations/{ordinal}/span` returns the exact source text of one citation after integrity checks. It answers 404 when the citation is not yours or does not exist, 410 when the source document is gone, 409 when its text is missing or no longer matches, and 500 when the stored snapshot fails verification.

### Rate limits

Account creation, login, upload, manual indexing, `/ask` and the citation span route are
rate-limited per client IP address, with counters kept in the server process (so they reset when it
restarts). Limited responses carry no `Retry-After` header. The exact limits are set in the route
decorators and are not repeated here. Everyone behind one IP address shares the counters.

### Chat configuration

The chat settings are part of the application's central `Settings` (`app/core/config.py`), like
every other setting. Each one can be set in `.env` or in the process environment, and a value in the
process environment overrides the same name in `.env`.

| Variable | Required for chat | Meaning |
|---|---|---|
| `CHAT_DAILY_TOKEN_LIMIT` | yes, no default | positive integer in plain ASCII digits (no sign, spaces, separators, decimal point or leading zero), at least the largest single-request reservation (4524) and at most 2147483647 |
| `GROQ_API_KEY` | yes, no default | Groq API key; must not be empty or contain whitespace; never commit a real key |
| `CHAT_MODEL` | no | model name, defaults to `openai/gpt-oss-20b` |

For example, in `.env` (use your own values; leave the key out of anything you share):

```
GROQ_API_KEY=<your key>
CHAT_DAILY_TOKEN_LIMIT=<positive integer>
CHAT_MODEL=openai/gpt-oss-20b
```

or, in the PowerShell window that starts the backend:

```powershell
$env:GROQ_API_KEY = "<your key>"
$env:CHAT_DAILY_TOKEN_LIMIT = "<positive integer>"
```

The application starts without these values: document upload and indexing do not need them. Only
live chat is refused, until the required settings are valid. A chat route validates them through
`get_ready_chat_settings()` (`app/core/chat_readiness.py`), which caches a successful result and
never caches a failure, so a fix is picked up on the next request. A chat request that fails this
check gets 503 "Chat is currently unavailable", and the server log records only
`chat is not ready: <error class>`; neither names the invalid variable. Copying `.env.example` as it
is leaves `GROQ_API_KEY` and `CHAT_DAILY_TOKEN_LIMIT` empty, which the application accepts at start;
live chat then answers 503.

Unknown keys in `.env` are still rejected: a name that `Settings` does not define stops the
application from starting. Two groups of variables are **read from the process environment only**
and must not be put in `.env`: the LangSmith tracing variables listed below, and
`OBSERVABILITY_JSONL_PATH` (see [docs/observability.md](docs/observability.md)).

Live chat is also refused while LangSmith tracing is enabled (`LANGSMITH_TRACING` or
`LANGCHAIN_TRACING_V2`, and the two other names LangSmith reads), because live questions, retrieved
passages and answers must not be sent to LangSmith. Tracing is never switched off silently: unset
the variable. Questions are limited to 2,000 characters (Unicode code points) before a request is
registered (`validate_question` in `app/rag/chat_request_validation.py`); the embedding model's own
512-token limit is still enforced afterwards by the pipeline.

## Running the tests

### Backend tests

> **Warning: pytest resets the `public` schema of its test database.** At the start of every run it
> drops and recreates that schema, then rebuilds it with `alembic upgrade head`. It refuses to run
> unless the database name ends in `_test`, and it checks the name three ways first, but the
> contents of the database it targets are destroyed. Never set `TEST_DATABASE_URL` to a database
> you want to keep.

The suite uses real PostgreSQL (not SQLite or mocks), because the rules we care about live in the
database: cascades, CHECK constraints, unique emails.

**One-time setup** (from the existing documentation; `docker compose up -d` must be running):

```powershell
venv\Scripts\python.exe -m pip install -r requirements-dev.txt
docker compose exec db psql -U documind_user -d documind_db -c "CREATE DATABASE documind_test;"
```

**Run:**

```powershell
venv\Scripts\python.exe -m pytest                       # everything
venv\Scripts\python.exe -m pytest -v                    # one line per test
venv\Scripts\python.exe -m pytest tests\test_auth.py    # one file
venv\Scripts\python.exe -m pytest -k upload             # tests whose name contains "upload"
venv\Scripts\python.exe -m pytest -x --lf               # stop at first failure / rerun last failures
```

**How it works** (`tests/conftest.py`, `pytest.ini`):

- `tests/conftest.py` points the app at the test database *before* the app is imported. The default is `documind_test` on `localhost:5434` with the compose credentials; set `TEST_DATABASE_URL` to use a different server. The database name must end in `_test`.
- The schema is built once per run by running `alembic upgrade head`, so the tests also verify the migrations.
- Tables are truncated after every test. Uploads go to a temporary folder per test. Rate limiting is off by default and switched on only in the tests that check it.
- Background tasks run inside the test client, so after an upload returns, processing has already finished. Automatic indexing after upload is replaced by a no-op in tests, so uploads do not load the embedding model.
- `tests/fixtures/sample.pdf` is a small real PDF used for text-extraction tests.
- Several test files set `HF_HUB_OFFLINE`, and some may need the cached embedding model. Which ones has not been verified.

**What is covered.** The test files in `tests/`, by area:

| Area | Examples |
|---|---|
| Accounts, documents, uploads, extraction | `test_auth.py`, `test_documents.py`, `test_uploads.py`, `test_processing.py` |
| HTTP behaviour and the API contract | `test_http_behavior.py` (rate limits, error handler, CORS, request ID and security headers), `test_openapi_contract.py`, `test_app_routes.py` |
| Schema and migrations | `test_environment.py`, `test_rag_schema.py`, `test_migration_roundtrip.py`, `test_chat_migration_roundtrip.py` |
| Chunking, embedding, indexing, retrieval | `test_chunking.py`, `test_embedder.py`, `test_indexing*.py`, `test_retrieval*.py` |
| Chat pipeline, idempotency, quota, citations | `test_chat_*.py`, `test_citation_span*.py` |
| Conversations | `test_conversations_api.py` |
| Indexing backfill | `test_backfill_*.py` |
| Evaluation framework and its command-line tools | `test_evaluation_*.py`, `test_corpus_ingest*.py`, `test_pilot_cli.py`, `test_baseline_*.py` |

Some evaluation tests depend on material that is not part of a public checkout (see
[Evaluation](#evaluation)). **A public checkout is not expected to pass the full evaluation test
suite.**

### Frontend tests

From `frontend/` (details in [`frontend/README.md`](frontend/README.md)):

```powershell
npm test          # Vitest, single run
npm run lint      # ESLint
npm run build     # production build
```

### Browser (Playwright) smoke tests

The Playwright tests drive a real browser against a manually started backend and frontend and create
real accounts. They need a scratch database and special precautions, described in
[`docs/e2e-smoke-testing.md`](docs/e2e-smoke-testing.md). Read it before running them.

## Evaluation

The repository contains a retrieval evaluation framework (`app/rag/evaluation/`) and the public part
of an evaluation dataset (`eval/`).

**Methodology** (see [`eval/dataset/guidelines.md`](eval/dataset/guidelines.md)). A question's gold
evidence is a set of *evidence units*; all units are required, and a unit is satisfied by any one of
its alternative quoted spans in the corpus. A retrieved chunk counts as relevant to a span when it
covers at least half of that span (`half_coverage`). The metrics are Hit@k and Unit Recall@k, with
descriptive intervals.

**Public artifacts.** The corpus (`eval/corpus/`, six documents, with a manifest and licence file),
the development split, its draft sources, the labelling guidelines, the dataset metadata, the freeze
record, and the evaluation, labelling, ingestion and pilot code with its scripts. The dataset is
hash-anchored by `eval/dataset/freeze_record.json`.

**What is withheld.** This repository is a **partial public release**. The held-out test split and
every artifact that would expose its questions, answers or evidence are not published. See
[`eval/dataset/PUBLIC_RELEASE.md`](eval/dataset/PUBLIC_RELEASE.md). A public checkout cannot
reproduce the full frozen dataset and is not a complete evaluation environment.

**Results.** [`docs/evaluation/e2_dense_baseline_results.md`](docs/evaluation/e2_dense_baseline_results.md)
is the checked-in note for a retrieval-only dense baseline on the development split. It is not the full
RAG baseline and says nothing about answer quality or held-out performance. The report file that note
describes was written outside the repository and is **not** part of it; this repository does not
make that file available. The official V1 baseline was completed, accepted and frozen on
2026-11-27. The labelling limitations
(a non-independent second-pass audit, a single Hindi reviewer, AI-only semantic review of the
unanswerable questions) are listed in `PUBLIC_RELEASE.md`.

**Command-line tools** in `scripts/` (each file's docstring has its options): `e16_label.py`
(dataset labelling and checks), `e15_ingest_corpus.py` and `e15_snapshot.py` (corpus ingestion and
database snapshots), `e17_run_pilot.py` and `e24_run_baseline.py` (the pilot and the baseline run),
`benchmark_embedder.py` (embedder measurements, no database) and `c97_chat_smoke.py` (a live Groq
smoke test; it makes real provider calls only with `--execute-live`). The ingestion tool creates the
corpus documents (with `--execute`); they are then indexed with `scripts/backfill_indexing.py`. The
pilot and baseline tools need a database with the ingested and indexed corpus. The ingestion, pilot
and baseline tools need values kept outside the repository, and
the baseline run also needs the freeze record's SHA-256 supplied from outside the repository and a clean,
committed working tree. Whether each
tool works on a public checkout has not been verified; do not assume it does.

**Licensing.** The corpus documents come from Docker's documentation (Apache-2.0), FastAPI (MIT),
the PostgreSQL 18.6 manual (PostgreSQL License) and the Python 3.14 documentation (PSF License, with
Zero-Clause BSD for code examples). Do not redistribute a corpus file without
[`eval/corpus/LICENSES.md`](eval/corpus/LICENSES.md), which also lists excluded images and assets
whose licensing was not examined.

## Known limitations

**File storage (local disk)**
- File type is checked by extension only; content is not sniffed.
- A crash between the database commit and file deletion can leave an orphaned file on disk; there is no cleanup job yet. Deleting an account logs, but does not report, a failure to remove a stored file.
- Oversized request bodies are buffered before the size check runs; rejecting them early is a reverse-proxy job (for example nginx `client_max_body_size`).
- Files live on one machine's disk; moving to object storage means replacing `app/core/storage.py`.

**Background processing (FastAPI `BackgroundTasks`)**
- Not durable: a server restart can leave extraction stuck in `pending` or `processing`. There is no automated recovery and no endpoint that reruns extraction (manual indexing answers 409 and the backfill skips the document), so uploading the file again may be necessary. A restart can also leave indexing empty, `pending` or `indexing`. A manual indexing request or the backfill can recover these, `indexing` only after its lease expires. A startup sweep or a real queue (Celery/RQ) would be the fix.
- No retries: `failed` is final for extraction. Bursts of large files share the request thread pool.
- No OCR: scanned PDFs fail with a clear message.
- DOCX extraction covers body paragraphs and tables only (not headers, footers, footnotes or text boxes).

**HTTP behaviour**
- Rate limits are per client IP, so users behind one shared address share the counter. Counters live in the server process. Limited responses carry no `Retry-After` header.
- Unhandled (500) errors are produced outside the middleware stack, so those responses lack the security and CORS headers. A browser frontend may show them as CORS errors during development. Handled API errors do carry the request ID, security headers and CORS headers; unhandled exceptions return a generic 500 with an `X-Request-ID` header and are logged with request details.

**Dependencies and environment**
- The Python dependency set is not completely pinned (see above).
- The embedding model must be cached locally by hand; the application never downloads it.
- Only Windows and PowerShell have been used to develop and test the project.

**Evaluation**
- A public checkout lacks the withheld test material and cannot run the full evaluation.

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| Backend fails at start with a validation error naming `database_url` or `secret_key` | `DATABASE_URL` or `SECRET_KEY` is missing (or `SECRET_KEY` is shorter than 32 characters) in `.env` and the process environment. |
| Backend fails at start with an "extra inputs are not permitted" style error | `.env` contains a key the settings do not define, for example a typo such as `GROQ_API_KEYS`, a LangSmith tracing variable or `OBSERVABILITY_JSONL_PATH`. Remove or correct it; the tracing variables and `OBSERVABILITY_JSONL_PATH` belong in the process environment only. The chat variables themselves (`GROQ_API_KEY`, `CHAT_DAILY_TOKEN_LIMIT`, `CHAT_MODEL`) are allowed in `.env`. |
| Connection refused on port 5434 | The database container is not running: `docker compose up -d`. The port is 5434, not 5432. |
| A document stays `completed` with indexing empty, `pending` or `failed`, or stays `indexing` past its lease | The embedding model may not be in the local cache, the background task never ran, or the server stopped during a run. Check the cache (step 4), then request indexing with `POST /documents/{id}/indexing`. |
| `/ask` returns 422 | The `Idempotency-Key` header is missing or invalid, or the question breaks the length rules. |
| `/ask` answers 503 "Chat is currently unavailable" | `GROQ_API_KEY` or `CHAT_DAILY_TOKEN_LIMIT` is missing, empty or invalid (in `.env` and in the process environment; a process environment value wins), `CHAT_MODEL` is set to an invalid name, or LangSmith tracing is enabled. Neither the response nor the log names which. |
| `pytest` stops with "Cannot reach the test database" | Docker is not running, or `documind_test` was not created (see the test setup). |
| The browser shows CORS errors | The frontend is not on `http://localhost:5173`, or the backend returned an unhandled 500 (see limitations). |
| HTTP 429 | A rate limit was reached. Wait for the window to pass; do not retry in a loop. |

## More documentation

- [`frontend/README.md`](frontend/README.md): frontend scripts, settings and tests.
- [`docs/e2e-smoke-testing.md`](docs/e2e-smoke-testing.md): the Playwright smoke tests and their safety precautions.
- [`docs/backfill_indexing_runbook.md`](docs/backfill_indexing_runbook.md): re-indexing existing documents.
- [`docs/evaluation/e2_dense_baseline_results.md`](docs/evaluation/e2_dense_baseline_results.md): the checked-in retrieval baseline note.
- [`eval/dataset/guidelines.md`](eval/dataset/guidelines.md), [`eval/dataset/PUBLIC_RELEASE.md`](eval/dataset/PUBLIC_RELEASE.md) and [`eval/corpus/LICENSES.md`](eval/corpus/LICENSES.md): the evaluation dataset.
