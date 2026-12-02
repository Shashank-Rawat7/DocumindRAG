# R5: query contextualization, integration status and activation backlog

Status as of 2026-11-29. R5 rewrites a follow-up question into a standalone query before
retrieval and generation. It is wired in but **off**: `CONTEXTUALIZATION_ACTIVATION_APPROVED`
is `False` in `app/core/chat_config.py`, so `CHAT_CONTEXTUALIZATION_ENABLED=true` is rejected.
Turning it on is a reviewed code change, not configuration. It has not been evaluated.

## What is wired
- `app/api/chat_deps.py`: `request_contextualizer` returns None while disabled and imports
  nothing. When enabled it builds `ContextualizationStep` on the request's own provider.
- `app/api/chat.py` passes that result to `run_chat_pipeline(contextualizer=...)`.
- `app/rag/chat_pipeline.py` accepts it through its own structural contract. With None the
  contextualization node is skipped.
- `app/rag/chat_contextualization_step.py` follows the caller contract below.
- `GroqChatProvider.rewrite` makes the call.
- The smoke CLI passes no contextualizer.

## Caller contract (`app/rag/chat_rewrite_accounting.py`)
1. `start_rewrite_attempt` before any generation attempt; call the provider only on `STARTED`.
2. `mark_llm_started`; call the provider only on `APPLIED`.
3. Call the provider once, with no retry and no open database transaction.
4. Settle with `settle_rewrite` or `settle_rewrite_raised`; use the text only if `APPLIED`.
5. Rewrite text is not stored, so a replay uses the original question.
6. A rewrite attempt left `running` blocks generation until its lease expires and is recovered.

A refusal that wrote nothing, or a settled failure, continues with the original question. When
it cannot be established that continuing is safe, the step halts. "At most one provider call per
rewrite attempt" depends on the caller following steps 1-3.

## `STOPPED` and request state (accepted behaviour)
A halt gives `PipelineOutcome.STOPPED`: a generic HTTP 500, with the request left
`in_progress`. Lost generation fences already behaved this way. On a retry with the same key:
- No rewrite attempt reserved: it runs again from recovery. A persistent error keeps
  returning 500 (intentionally fail-closed).
- Rewrite attempt `running`: HTTP 409 while the lease is live. Then recovery settles it
  (`abandoned` if never marked started, otherwise `uncertain`, charged the reservation) and
  generation uses the original question, with no second rewrite.
- No retry: the request stays `in_progress`; there is no background sweeper. A started attempt
  left `running` keeps its reservation in that UTC day's usage.

`tests/test_chat_pipeline.py` holds a database-backed test of the halt-and-retry sequence with
the real step (see "Verification").

## Verification (Windows, 2026-11-29, as reported by the project owner)
One pytest session on the disposable database `documind_r5_test` (PostgreSQL 16, Alembic
revision `d5b9e2a71c64`): **792 passed, 0 failures or errors**, 1 deprecation warning, exit
code 0, 29 min 36 s. The activation lock was left `False` in the code.

Files, in `tests/`: `test_chat_pipeline.py`, `test_chat_pipeline_recovery.py`,
`test_chat_rewrite_accounting.py`, `test_chat_api.py`, `test_chat_deps.py`,
`test_chat_security.py`, `test_chat_ask_recorder.py`, `test_chat_errors.py`,
`test_observability_guard.py`, `test_observability_isolation.py`, `test_openapi_contract.py`.

This includes
`test_a_halted_rewrite_recovers_on_the_same_key_with_the_original_question`: a halt, a retry
while the rewrite is running, recovery after lease expiry and generation from the original
question, with one rewrite call. The provider was scripted. This is not the full project suite,
and it says nothing about rewrite quality; it does not approve activation.

## Consumers of attempt rows
- Evaluation driver (`app/rag/evaluation/rag_driver.py`): handled by the R5.3.2 checkpoint;
  not re-inspected for this update.
- Smoke CLI: requires migration head `d5b9e2a71c64` and the `purpose` column, and expects
  exactly one attempt, of purpose `generation` (report schema version 2).
- Evaluation report (`app/rag/evaluation/rag_report.py`): **not rewrite-aware**.
  `AttemptRecord` has no `purpose`; attempt numbers must be exactly 1..n
  (`ATTEMPT_SEQUENCE`); final status, started count, ledger status and invocation
  reconciliation cover every given attempt. Filtering to generation rows is not enough,
  because after a rewrite they are numbered from 2.

## Deployment order
Apply migration `d5b9e2a71c64` before running this code, **even with contextualization
disabled**: the pipeline reads and writes `purpose`. The migration's downgrade refuses to run
while any rewrite attempt row exists.

## Activation backlog (none of this is done)
1. Evaluate rewrite quality against the original question.
2. Give evaluation with rewriting its own identity and report format, and decide whether a
   report records the rewrite attempt and its provider call.
3. Record a `chat_ask` event when building the contextualizer fails: that happens before the
   route body, so none is recorded now.
4. Check latency: a second provider call is added inside one request (provider read timeout
   30 s per call; the frontend gives up on an ask after 90 s).
5. Correct stale comments saying the rewrite parts are unwired or unimplemented
   (`chat_contextualize.py`, including `RewriteProvider`; `chat_history.py`; the headers or
   comments of the two contextualization test files).
6. Approve activation explicitly and change the lock in a reviewed commit.

## Limits
- `MAX_REWRITE_RESERVATION` and the per-request ceiling limit reservations, not billed tokens.
- The daily-quota headroom for generation is checked at rewrite admission but not held.
