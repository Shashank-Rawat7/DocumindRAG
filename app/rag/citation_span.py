"""Integrity check for a citation's source text span (C10.2a).

A persisted citation is a snapshot: the cited document's ``source_sha256``, the half-open
span ``[start_offset, end_offset)`` of its ``extracted_text`` and ``span_sha256``. Offsets are
Python ``str`` indices (Unicode code points), never UTF-8 byte offsets, and both hashes are
SHA-256 over the UTF-8 encoding (``app.rag.chunking.sha256_text``, the function the indexer
used). The text is returned only if the whole source and the extracted span both still match.

This module is pure: no database, no logging. Its exceptions carry a fixed reason code and
never the source text, the span or a hash, so nothing sensitive can reach a log through them.
"""

import hmac
import re

from app.rag.chunking import sha256_text

_SHA256_HEX = re.compile(r"[0-9a-f]{64}")

REASON_SOURCE_CHANGED = "source_changed"
REASON_MALFORMED_SNAPSHOT = "malformed_snapshot"
REASON_OFFSETS_OUT_OF_RANGE = "offsets_out_of_range"
REASON_SPAN_HASH_MISMATCH = "span_hash_mismatch"
REASON_UNENCODABLE_TEXT = "unencodable_text"


class CitationIntegrityError(Exception):
    """Base class. ``reason`` is a fixed code; the message is that code and nothing else."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class SourceChangedError(CitationIntegrityError):
    """The document's text no longer hashes to the citation's source_sha256 (HTTP 409)."""


class SnapshotIntegrityError(CitationIntegrityError):
    """The persisted snapshot is malformed or its span does not verify (HTTP 500)."""


def _is_int(value: object) -> bool:
    return type(value) is int  # bool is rejected on purpose


def _is_sha256(value: object) -> bool:
    return type(value) is str and _SHA256_HEX.fullmatch(value) is not None


def _digest(text: str) -> str:
    try:
        return sha256_text(text)
    except UnicodeError:
        # The codec's message would quote the offending character: raise a fixed reason.
        raise SnapshotIntegrityError(REASON_UNENCODABLE_TEXT) from None


def verify_citation_span(
    text: str,
    *,
    start_offset: int,
    end_offset: int,
    span_sha256: str,
    source_sha256: str,
) -> str:
    """Return ``text[start_offset:end_offset]`` if the snapshot verifies, else raise.

    Order: snapshot shape (500), whole-source hash (409), offsets against the text (500),
    span hash (500). A source that changed is reported as such whatever its offsets are.
    """
    if (
        type(text) is not str
        or not _is_int(start_offset)
        or not _is_int(end_offset)
        or not 0 <= start_offset < end_offset
        or not _is_sha256(span_sha256)
        or not _is_sha256(source_sha256)
    ):
        raise SnapshotIntegrityError(REASON_MALFORMED_SNAPSHOT)

    if not hmac.compare_digest(_digest(text), source_sha256):
        raise SourceChangedError(REASON_SOURCE_CHANGED)

    if end_offset > len(text):
        raise SnapshotIntegrityError(REASON_OFFSETS_OUT_OF_RANGE)

    span = text[start_offset:end_offset]
    if not hmac.compare_digest(_digest(span), span_sha256):
        raise SnapshotIntegrityError(REASON_SPAN_HASH_MISMATCH)
    return span
