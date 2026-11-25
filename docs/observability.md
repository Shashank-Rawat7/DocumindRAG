# Observability: the local JSONL recorder (O1)

DocuMind can append one small metadata record per `POST /api/v1/ask` call to a local file. It is
**off by default**, local only (nothing is sent anywhere), and it never stores what was asked or
answered. This page describes what the code does today, including its limits.

Code: `app/core/jsonl_recorder.py` (recorder and schema), `app/core/observability_config.py`
(configuration), `app/api/chat.py` (the one place that records).

## Turning it on and off

Recording is configured through the **process environment only**. Unlike the chat settings
(`GROQ_API_KEY`, `CHAT_DAILY_TOKEN_LIMIT`, `CHAT_MODEL`), which can come from `.env` or the process
environment, `OBSERVABILITY_JSONL_PATH` is not a defined setting. Do not put it in `.env`: the
application's settings reject unknown keys and would fail to start.

| Variable | Meaning |
|---|---|
| `OBSERVABILITY_JSONL_PATH` | Absolute path of the JSONL file. Unset or empty disables recording (the default). There is no default path. |

Rules:

- The path must be absolute, and its directory must already exist. Nothing creates directories.
- The file is created by the first recorded event, not when the application starts. The file
  mode is owner-only where the operating system supports it.
- The value is read once and cached for the life of the process. Changing the variable needs a
  restart.
- An invalid value (for example a relative path) does not break `/ask`: that call simply is not
  recorded. The error is not logged, so a mistyped path looks the same as "off". If you expect
  events and the file never appears, check the path first.
- To disable recording, unset the variable (or set it to an empty value) and restart.

## What is recorded: the `chat_ask` event

One line of compact UTF-8 JSON per event. Every field is always present; `null` means "not
applicable".

| Field | Type | Meaning |
|---|---|---|
| `schema_version` | integer | `1`, added by the recorder |
| `recorded_at` | string | UTC time, ISO-8601 with milliseconds and `Z`, added by the recorder |
| `event` | string | always `"chat_ask"` |
| `http_request_id` | string | the request's `X-Request-ID` (a UUID) |
| `chat_request_id` | integer or null | the chat request row, `null` until registration produced one |
| `owner_id` | integer | the authenticated user's id |
| `conversation_id` | integer or null | the conversation, including one created by this call |
| `outcome` | string | see below |
| `error_code` | string or null | the pipeline's stored error code, if any |
| `failure_kind` | string or null | `invalid_input` or `unexpected`, only when the pipeline reports one |
| `replayed` | boolean | true for a replay of an earlier request with the same key |
| `http_status` | integer | the status the endpoint returned |
| `duration_ms` | number | time spent inside the endpoint body, in milliseconds |

`outcome` is one of: `answered`, `replayed_success`, `replayed_failure`, `failed`,
`in_progress_elsewhere`, `stopped`, `not_found`, `inconsistent` (the chat pipeline's own outcomes),
`registration_refused` (the Idempotency-Key was already used for a different request) and
`unhandled_exception` (an exception escaped the endpoint body).

`error_code` is one of: `conversation_not_found`, `no_context`, `quota_exceeded`,
`provider_rate_limited`, `provider_timeout`, `provider_unavailable`, `provider_rejected`,
`invalid_response`, `lease_expired`, `internal_error`.

Notes on specific cases:

- "No relevant context" is a `failed` outcome with `error_code` `no_context` and HTTP 200.
- If the answer was produced but its stored messages cannot be read back, the event keeps the
  real pipeline outcome and records HTTP 404.
- An exception that is not an `HTTPException` escapes the body: the event is `unhandled_exception`
  with `http_status` 500 (the existing handler's fixed answer) and no `error_code` or
  `failure_kind`. The original exception is re-raised unchanged.
- An unexpected `HTTPException` is recorded with its own status, and its outcome depends on when
  it was raised:
  - **Before any outcome has been assigned** (that is, before a registration refusal has been
    mapped and before the pipeline has returned): the outcome is `unhandled_exception`.
  - **After an outcome has been assigned** (the pipeline has returned): that outcome is kept, and
    only the status is the exception's. An outcome that was already assigned is never overwritten.
- The known, mapped refusals (`registration_refused`, the pipeline's mapped failures and the
  404 for an unreadable answer) also raise `HTTPException`, and they keep the outcome described
  above for them.

## The recording boundary

An event is recorded for every call that **enters the body of the `/ask` function**. The attempt
is made exactly once per call.

These are rejected before the body runs, so they are **not recorded**:

- missing or invalid authentication (401);
- an invalid request body or question (422), or a missing or invalid `Idempotency-Key` (422);
- a conversation that does not exist or is not yours (404);
- chat not ready (503), including the case where LangSmith tracing is enabled;
- the rate limit (429).

So the file is not a count of every request that reached the application. It also does not cover
any other endpoint.

The boundary above is tested for authentication (401), validation (422) and the rate limit (429)
in `tests/test_chat_ask_recorder.py`, and for a tracing refusal (503) in
`tests/test_observability_guard.py`. The other listed rejections happen in dependencies that run
before the endpoint body, by the structure of the code; they have no test of their own.

One inferred behaviour, **not tested**: the event is built from what the endpoint body returned or
raised. If the framework were to reject the response after the body returned (for example because
the response did not match its declared model), the event would still say 200 while the client
received an error. This follows from reading the code and is not expected in normal operation.

## What is never recorded

Only identifiers, fixed names, flags and numbers are accepted. Prompts and questions, answers,
retrieved passages, document text, email addresses, tokens and API keys, exception messages,
stack traces, file paths and the values of any setting cannot be written: the recorder rejects
unknown fields, any string that is not a UUID or a member of a fixed set, and any other
unexpected type. The recorder's own log lines name the exception class only, never a message or
a path.

## Failure isolation

Recording is best effort. There is exactly one attempt per call, it is made once the endpoint's
result is decided, and it is not retried. The code catches every ordinary exception the
recording step can raise (not `KeyboardInterrupt` or `SystemExit`), so that a failure cannot
change the response, the pipeline result or what is stored in the database.

Two log lines belong to recording. Both are warnings, both name the exception class only (never a
message, a path, a value or an event), and each appears at most once per call:

| Line | Written when |
|---|---|
| `jsonl recorder failed: <ExceptionClass>` | the recorder itself could not store the event: an invalid event, or a file-system error such as a missing directory, a full disk or a permission problem |
| `chat ask recording failed: <ExceptionClass>` | something around the recorder failed: building the event, obtaining the recorder (other than an invalid configuration), or an unexpected exception from the recorder |

An invalid `OBSERVABILITY_JSONL_PATH` is a third case that logs nothing at all (see above).

What the tests establish: `tests/test_chat_ask_recorder.py` checks that a recorder that returns
`False`, one that raises, a `get_recorder` that raises and an invalid configuration all leave the
response and the database unchanged and cause no second attempt. `tests/test_jsonl_recorder.py`
checks the recorder's own handling of a write error and that its log line names the class only.

## Limits of the file

- Writes from the threads of **one process** are serialized. There is no protection across
  processes: several workers appending to the same file rely on the operating system and can
  interleave or split lines. Run one worker, or give each process its own file, if whole lines
  matter.
- A crash or a failed write can leave a partial last line. Any reader must skip lines that do
  not parse as JSON.
- There is no rotation, retention or size limit, and no tool in this repository reads the file.
  Manage the file yourself.

## Relation to the LangSmith tracing guard

These are two separate mechanisms.

- **The tracing guard** (`app/core/chat_readiness.py`, from the chat work) refuses live chat while
  LangSmith tracing is enabled, so that questions, passages and answers are not sent to LangSmith.
  It looks at `LANGSMITH_TRACING`, `LANGSMITH_TRACING_V2`, `LANGCHAIN_TRACING` and
  `LANGCHAIN_TRACING_V2` and at the installed library's own state, on every call. A refusal is
  the fixed 503 `Chat is currently unavailable`.
- **The recorder** writes a metadata file on local disk. It does not import or read LangSmith,
  does not read or change any tracing variable, and does not send data anywhere.

Because the guard runs before the endpoint body, a call refused for tracing produces no event
and does not create the file. Enabling the recorder does not weaken or bypass the guard. Both
statements are checked by `tests/test_observability_guard.py`, which drives the real guard through
`POST /api/v1/ask` for each of the four variables. The same file checks that recording does not
change the tracing environment, and that no tracing variable name or value and no path appears in
an event or in the recording log lines.

Scope of the guard, as the code stands: it checks once per request, before the pipeline starts.
`OTEL_ENABLED` and `LANGSMITH_RUNS_ENDPOINTS` were not added to the current guard and were not
investigated in O1.4. Nothing here says whether they matter.
