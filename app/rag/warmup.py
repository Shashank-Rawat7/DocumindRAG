"""Optional start-up warm-up of the local embedding model.

The model is loaded lazily, so without this the first chat request after a start pays for the
imports, the tokenizer, the weights and the first forward pass. Warm-up runs one query embedding
of a fixed sentence in a background thread, through the process-wide ``get_embedder()``:

* it never blocks start-up;
* a request that arrives meanwhile waits on the embedder's own load lock, so the model is still
  loaded once;
* a failure is logged (exception class only) and nothing else happens: the embedder keeps no
  failed state, so the next request tries to load again.

Nothing here calls the chat provider or touches the database.
"""
from __future__ import annotations

import logging
import threading
from time import perf_counter

from app.rag.embedder import get_embedder

__all__ = ["start_embedding_warmup"]

WARMUP_TEXT = "DocuMind embedding warm-up."

logger = logging.getLogger("documind")


def _log_failure(started: float, exc: Exception) -> None:
    logger.warning(
        "embedding warm-up failed duration_ms=%.3f error_type=%s",
        (perf_counter() - started) * 1000,
        type(exc).__name__,
    )


def _warm_up() -> None:
    logger.info("embedding warm-up started")
    started = perf_counter()
    try:
        get_embedder().embed_query(WARMUP_TEXT)
    except Exception as exc:  # noqa: BLE001 - the first request retries the load
        _log_failure(started, exc)
        return
    logger.info("embedding warm-up ready duration_ms=%.3f", (perf_counter() - started) * 1000)


def start_embedding_warmup() -> threading.Thread | None:
    """Start the warm-up thread and return at once. Returns None if it could not be started."""
    started = perf_counter()
    try:
        # Daemon: stopping the server must not wait for a model load to finish.
        thread = threading.Thread(target=_warm_up, name="embedding-warmup", daemon=True)
        thread.start()
    except Exception as exc:  # noqa: BLE001 - start-up must not fail because of warm-up
        _log_failure(started, exc)
        return None
    return thread
