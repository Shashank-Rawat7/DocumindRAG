# Playwright smoke testing

How to run the Playwright browser tests in `frontend/e2e/` safely. They drive a real Chromium against
a **manually started** backend and frontend, create **real accounts and uploaded files**, and
exercise the real login, upload and indexing code. Read the whole document before the first run.

Commands are for Windows PowerShell. No command in this document was executed while it was written;
names, paths and behaviour were checked against `frontend/playwright.config.js`, `frontend/e2e/`,
`app/core/config.py` and the backend routes. Commands marked **(proposed, untested)** are the
documented procedure, not a record of a tested command line.

## Safety rules

1. **Never run against the database named in `.env`.** That is your local development database. The
   backend must be started with an explicit scratch `DATABASE_URL` in its own PowerShell window, and
   you must verify the target before starting it (see below). If you forget to set it, the backend
   silently falls back to `.env`.
2. **Use disposable accounts only.** The tests register accounts with generated e-mail addresses
   and a generated password. Never use a real person's credentials, and never reuse a password you
   use anywhere else.
3. **Stop at the first 429 or any unexpected failure.** Do not retry, and do not start the run
   again to get past it. See [Stopping](#stopping-on-failure).
4. **Do not expose passwords, tokens or trace contents.** Treat `frontend/test-results/` as secret,
   because it can contain credentials, and never paste or share it, or a password or token, when
   asking for help. See [Traces and screenshots](#traces-and-screenshots).
5. **`PLAYWRIGHT_NO_COPY_PROMPT=1` is mandatory for every Playwright run, smoke runs included.**
6. **Cleanup is a separate, separately approved operation.** This document does not provide a
   cleanup script on purpose. See [Cleanup](#cleanup).

## What the tests do

The Playwright config (`frontend/playwright.config.js`) uses one worker, serial execution
(`fullyParallel: false`, and the smoke scenarios are one serial group), no retries, Chromium only,
the list reporter, a 120 s test timeout and a 20 minute global timeout. It **does not start any
server**.

Before any test, `e2e/global-setup.js` sends two plain GET requests: the frontend page
(`http://localhost:5173/`) and `GET http://localhost:8000/api/v1/health` (a route that touches no
database, model or provider). It fails if either is unreachable or is not the DocuMind frontend.

There are two test files:

- **Preflight** (`e2e/preflight.spec.js`): one test. It opens the app and checks that an
  unauthenticated visitor is redirected to the login page. The page sends no application API
  request.
- **Smoke group** (`e2e/smoke-3b.spec.js`): six serial scenarios, skipped unless `E2E_STAGE=b`.
  1. S1a: register user A.
  2. S1b: log in with a wrong password and see the error.
  3. S1c: log in as A.
  4. S2: upload a small generated text file (`smoke-<run id>.txt`, created in memory) and wait up to 60 s for extraction.
  5. S3: reload until the document shows `Index status: Indexed` (up to 180 s). **This requires `intfloat/multilingual-e5-small` at the pinned revision `614241f622f53c4eeff9890bdc4f31cfecc418b3` to be present in the local Hugging Face cache.**
  6. S6: log out, register and log in user C, delete C with `DELETE /auth/me`, then confirm C's old token is refused with 401 "User not found", the app redirects to `/login?next=/conversations` and the stored token is gone.

If a scenario fails, the rest of the group is skipped. The smoke group makes no chat (`/ask`)
requests and no provider calls.

## Setup

Use three PowerShell windows: backend, frontend, Playwright.

### 1. Scratch database (backend window)

Create a database that is used only for smoke testing (the `CREATE DATABASE` form is the one this
project already uses for its test database; the name below is a placeholder):

```powershell
docker compose exec db psql -U documind_user -d documind_db -c "CREATE DATABASE documind_smoke_scratch;"
```

### 2. Dedicated upload directory (backend window)

Choose a **new, empty directory outside the repository**, for example
`C:\DocuMindSmoke\run_<date>`. The backend creates it on the first upload. Use a fresh directory
for each run, so that after the run it contains only that run's files. Never point the backend at
the repository's `uploads` folder or at a directory that holds other files.

### 3. Point the backend at the scratch database (backend window)

```powershell
$env:DATABASE_URL = "postgresql://documind_user:documind_pass@localhost:5434/documind_smoke_scratch"
$env:UPLOAD_DIR = "C:\DocuMindSmoke\run_<date>"
```

Both variables apply only to this window. `UPLOAD_DIR` is read **once**, when the backend starts. A
process environment value overrides `.env`, and `.env` still supplies `SECRET_KEY`. Do not start
the backend from a window that has these variables unset.

**Verify the target before you continue** (proposed, untested). It prints only the database name:

```powershell
venv\Scripts\python.exe -c "from app.core.config import settings; from sqlalchemy.engine import make_url; print(make_url(settings.database_url).database)"
```

The output must be your scratch database name. If it is anything else, stop and close the window.

### 4. Migrate and start the backend (backend window; proposed, untested)

```powershell
venv\Scripts\python.exe -m alembic upgrade head
venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

`alembic` uses the same `DATABASE_URL`, so this creates the schema in the scratch database.

### 5. Start the frontend (frontend window)

```powershell
cd frontend
npm run dev -- --port 5173 --strictPort
```

The frontend must be served from exactly `http://localhost:5173` (`--strictPort` makes Vite fail
instead of choosing another port): the backend's CORS rule currently permits only that origin, and
`http://127.0.0.1:5173` or another port would not be accepted. Open the app (and let Playwright open
it) as `http://localhost:5173`.

### 6. Install Chromium (Playwright window, once; standard Playwright command, untested here)

```powershell
cd frontend
npx playwright install chromium
```

The `install` command exists in the installed Playwright (1.65.1, `devDependencies` in
`package.json`). The browser download is not part of the repository and was not run while writing this
document.

### 7. Environment variables (Playwright window only)

| Variable | Requirement |
|---|---|
| `PLAYWRIGHT_NO_COPY_PROMPT` | must be `1`. It stops Playwright from writing a failure snapshot that can contain the values of input fields, including password fields. The config does not enforce it. |
| `E2E_STAGE` | exactly `b` for the smoke group; unset (or anything else) skips it |
| `E2E_RUN_ID` | 10 to 20 characters, lowercase letters and digits only. **New for every run.** |
| `E2E_PASSWORD` | 12 to 72 printable ASCII characters, no spaces |

The tests validate these values and name only the variable in an error, never its value. The test
accounts are `smoke-<run id>-a@example.com` (A) and `smoke-<run id>-c@example.com` (C); `-b` is
reserved but unused in this group. Generate throwaway values rather than typing a password you
know (proposed, untested):

```powershell
$env:PLAYWRIGHT_NO_COPY_PROMPT = "1"
$env:E2E_STAGE = "b"
$env:E2E_RUN_ID = -join ((1..16) | ForEach-Object { '{0:x}' -f (Get-Random -Maximum 16) })
$env:E2E_PASSWORD = -join ((33..126) | Get-Random -Count 24 | ForEach-Object { [char]$_ })
```

Do not print the password, and keep this window open until the run is cleaned up: the cleanup needs
the same `E2E_RUN_ID` and `E2E_PASSWORD`. Never reuse a run id: its accounts and file may still exist.

## Running

From `frontend/` in the Playwright window (proposed, untested; standard Playwright usage):

**Preflight first.** It needs only `PLAYWRIGHT_NO_COPY_PROMPT=1`; the `E2E_*` variables are not used by it:

```powershell
npx playwright test preflight
```

**Then the smoke group:**

```powershell
npx playwright test smoke-3b --max-failures=1
```

`npm run test:e2e -- smoke-3b --max-failures=1` is equivalent. Running `npx playwright test` with no
file filter runs the preflight and, when `E2E_STAGE=b`, the smoke group as well. The run takes a few
minutes: scenarios are paced and S3 may wait up to 180 s.

## Serial execution, no retries and pacing

Scenarios share users and the backend's per-IP rate limits, so they run one at a time, with no
retries (`workers: 1`, `retries: 0`). The registration, login, upload and manual-indexing routes are
limited to a small number of requests per minute per client IP, and the counters live in the backend
process. `e2e/support/guard.js` therefore keeps **at least 13.5 seconds between two calls to the same
limited route** (`MIN_GAP_MS`) and never repeats a request.

## Stopping on failure

The guard halts the whole group, **persistently**, when it observes any of:

- a 429 response from any API route;
- a 5xx response, or a failed request, on a limited route;
- two calls to a limited route closer together than the minimum gap.

After a halt, every later scenario fails immediately; nothing is retried. If a run stops:

1. Do not start the run again at once, and never retry in a loop to get past a 429. Wait for the
   rate-limit window to pass.
2. Read the first failure. Failure diagnostics are limited to the method, path and status of API
   calls; no request or response body, password or token is printed.
3. Remember what the run may have left behind (below), and use a **new** `E2E_RUN_ID` for any re-run.

## Traces and screenshots

- **Traces: global setting versus the smoke file.** A trace records every request and response of a
  failed test, including headers and bodies, so passwords and bearer tokens can be inside it.

  | Where | Setting | Effect |
  |---|---|---|
  | `playwright.config.js` (global) | `trace: 'retain-on-failure'` | a trace is kept for a failed test unless a file overrides it |
  | `e2e/preflight.spec.js` | none (inherits the global setting) | a failed preflight keeps a trace; it sends no credentials |
  | `e2e/smoke-3b.spec.js` | `test.use({ trace: 'off' })`, at the top level of the file | **the smoke group records no trace**, so none is kept even on failure |

  The override has to sit at the top level of the spec file: Playwright rejects `trace` inside a
  `describe` block, because the option is worker-scoped. Do not move it. The comment at the top of
  `playwright.config.js` explains the global setting only and does not mention the smoke file's
  override; that comment is a known documentation gap, to be corrected separately. The config's
  `video` setting is `'off'`.
- **Screenshots.** `screenshot: 'only-on-failure'` saves a picture of the page when a test fails.
  Password fields are cleared best-effort before that, but treat every screenshot as sensitive.
- **Failure snapshots.** Playwright's `error-context.md` snapshot can include the values of input
  fields. `PLAYWRIGHT_NO_COPY_PROMPT=1` prevents it.
- **Where they go.** Everything is written to `frontend/test-results/`, which is ignored by Git. Do
  not attach, upload or share it. Delete the folder after you have looked at a failure.
- Only disposable smoke accounts may ever produce these files.

## What a run leaves behind

The smoke group deletes only user C (inside scenario S6). It **does not clean up anything else**. After
a complete run, the scratch environment still holds:

| Left behind | Where |
|---|---|
| user A (`smoke-<run id>-a@example.com`) | scratch database |
| A's uploaded document `smoke-<run id>.txt` and its extracted text and indexed chunks | scratch database |
| the stored copy of that file, under a random name | the dedicated upload directory |
| failure screenshots, if a test failed | `frontend/test-results/` |

If a run stops part-way, other accounts may also exist: a state is only treated as deleted after C's
`DELETE /auth/me` returned 204. At the end of the group (also after a failure) the test prints a
**leftover report** to the terminal, and attaches it to the test result when attaching is possible.
The report is informational: it is written conservatively (an account whose creation is uncertain is
listed as possibly created) and **nothing is deleted because of it**.

## Cleanup

Cleaning up a smoke run deletes data, and some of it cannot be undone. It is therefore a **separate
operation that needs explicit approval for each run**, and this repository deliberately provides no
automatic cleanup script. Before approving one, know the following (from the backend source):

- It must target only that run's account A, its one document and its one stored file, and nothing
  else, in the scratch database and the dedicated upload directory. Never the database in `.env`.
- Authenticating as A takes a fresh login, which counts against the per-IP login limit, and needs
  the same `E2E_PASSWORD`. If that password is gone, there is no safe way to log in as A; any
  alternative needs its own approval.
- `DELETE /auth/me` removes the account, its documents and chunks from the database, and then removes
  the stored files. File removal happens after the database commit and its failures are only logged,
  so **a 204 does not prove the file is gone**. Check the upload directory yourself.
- The link between the document and the stored file is not shown by the API (the stored name is
  not returned), so identify the file by the run's dedicated, otherwise empty directory.
- Do not use broad directory-removal commands, and never remove anything outside that directory.
- Dropping the scratch database, deleting `frontend/test-results/` and clearing the `E2E_*`
  variables from the PowerShell window are separate, optional steps.
