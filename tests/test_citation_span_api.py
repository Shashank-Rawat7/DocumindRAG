"""C10.2a tests: GET /api/v1/conversations/{c}/messages/{m}/citations/{ordinal}/span.

Documents are seeded with real extracted text and real SHA-256 values (computed here with
hashlib, independently of the code under test); citations are inserted with SQL. No LLM, no
embedder, no Groq.
"""

import hashlib
import logging
from datetime import datetime, timezone

import pytest
from sqlalchemy import event
from sqlalchemy.exc import IntegrityError

from app.core.database import engine
from app.core.rate_limit import limiter
from tests.chat_pipeline_db import execute

API = "/api/v1/conversations"
BASE = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
NOT_FOUND = {"detail": "Not found"}
GONE = {"detail": "document_unavailable"}
UNAVAILABLE = {"detail": "source_unavailable"}
CHANGED = {"detail": "source_changed"}
INTEGRITY = {"detail": "citation_integrity_error"}

TEXT = (
    "Intro line. Héllo 👩‍💻 café 日本語のテキスト 𝒳 The cited sentence is here. Outro."
)
SECRET_WORDS = ("cited sentence", "Intro line", "Outro", "日本語")
SPAN_FIELDS = {
    "document_id",
    "filename",
    "ordinal",
    "marker",
    "chunk_index",
    "start_offset",
    "end_offset",
    "page_start",
    "page_end",
    "source_version",
    "span_sha256",
    "text",
    "verified",
}


def sha(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def user_id(email):
    return execute("SELECT id FROM users WHERE email = :e", e=email).scalar_one()


def two_users(make_user):
    alice = make_user("alice@example.com")
    bob = make_user("bob@example.com")
    return alice, user_id("alice@example.com"), bob, user_id("bob@example.com")


def add_document(owner, text=TEXT, filename="notes.txt", source_sha=None):
    return execute(
        "INSERT INTO documents (filename, owner_id, extracted_text, source_sha256,"
        " processing_status) VALUES (:f, :o, :t, :s, 'completed') RETURNING id",
        f=filename,
        o=owner,
        t=text,
        s=sha(text) if text is not None and source_sha is None else source_sha,
    ).scalar_one()


def span_of(needle="The cited sentence is here.", text=TEXT):
    start = text.index(needle)
    return start, start + len(needle)


def seed(
    owner,
    document_owner=None,
    text=TEXT,
    needle="The cited sentence is here.",
    **citation,
):
    """A conversation + user/assistant messages + one citation (ordinal 1) of a real document.

    ``citation`` overrides stored snapshot columns. Returns the ids.
    """
    document = add_document(document_owner or owner, text)
    start, end = span_of(needle, text)
    conversation = execute(
        "INSERT INTO conversations (owner_id, title, created_at, updated_at)"
        " VALUES (:o, 'c', :d, :d) RETURNING id",
        o=owner,
        d=BASE,
    ).scalar_one()
    execute(
        "INSERT INTO messages (conversation_id, seq, role, content) VALUES (:c, 1, 'user', 'q?')",
        c=conversation,
    )
    message = execute(
        "INSERT INTO messages (conversation_id, seq, role, content)"
        " VALUES (:c, 2, 'assistant', 'a [1]') RETURNING id",
        c=conversation,
    ).scalar_one()
    values = {
        "message_id": message,
        "ordinal": 1,
        "marker": 1,
        "chunk_id": None,
        "document_id": document,
        "chunk_index": 3,
        "start_offset": start,
        "end_offset": end,
        "page_start": None,
        "page_end": None,
        "span_sha256": sha(text[start:end]),
        "source_version": 1,
        "source_sha256": sha(text),
    } | citation
    columns = ", ".join(values)
    placeholders = ", ".join(f":{name}" for name in values)
    execute(
        f"INSERT INTO message_citations ({columns}) VALUES ({placeholders})", **values
    )
    return {"conversation": conversation, "message": message, "document": document}


def url(ids, ordinal=1, conversation=None, message=None):
    c = ids["conversation"] if conversation is None else conversation
    m = ids["message"] if message is None else message
    return f"{API}/{c}/messages/{m}/citations/{ordinal}/span"


def assert_no_source_text(response):
    body = response.text
    for word in SECRET_WORDS:
        assert word not in body
    assert sha(TEXT) not in body


# ---------- valid span ----------


def test_a_valid_span_returns_the_verified_text_and_the_snapshot(client, auth_headers):
    owner = user_id("alice@example.com")
    ids = seed(owner, page_start=2, page_end=3, marker=1, source_version=1)
    start, end = span_of()

    response = client.get(url(ids), headers=auth_headers)

    assert response.status_code == 200
    body = response.json()
    assert set(body) == SPAN_FIELDS
    assert body == {
        "document_id": ids["document"],
        "filename": "notes.txt",
        "ordinal": 1,
        "marker": 1,
        "chunk_index": 3,
        "start_offset": start,
        "end_offset": end,
        "page_start": 2,
        "page_end": 3,
        "source_version": 1,
        "span_sha256": sha(TEXT[start:end]),
        "text": "The cited sentence is here.",
        "verified": True,
    }


def test_pages_may_be_null_and_the_source_hash_is_not_exposed(client, auth_headers):
    ids = seed(user_id("alice@example.com"))
    body = client.get(url(ids), headers=auth_headers).json()
    assert body["page_start"] is None and body["page_end"] is None
    assert "source_sha256" not in body and sha(TEXT) not in str(body)


@pytest.mark.parametrize(
    "needle", ["👩‍💻", "café", "日本語のテキスト", "𝒳", "Héllo", "Intro line. Héllo"]
)
def test_unicode_spans_use_code_point_offsets(client, auth_headers, needle):
    ids = seed(user_id("alice@example.com"), needle=needle)
    response = client.get(url(ids), headers=auth_headers)
    assert response.status_code == 200 and response.json()["text"] == needle


def test_byte_offsets_stored_in_the_snapshot_do_not_verify(client, auth_headers):
    # what a byte-offset implementation would store for the Japanese words
    needle = "日本語のテキスト"
    start, end = span_of(needle)
    byte_start = len(TEXT[:start].encode("utf-8"))
    byte_end = len(TEXT[:end].encode("utf-8"))
    assert (byte_start, byte_end) != (start, end)
    ids = seed(
        user_id("alice@example.com"),
        needle=needle,
        start_offset=byte_start,
        end_offset=byte_end,
    )

    response = client.get(url(ids), headers=auth_headers)

    assert response.status_code == 500 and response.json() == INTEGRITY


def test_the_citation_is_addressed_by_ordinal_not_marker(client, auth_headers):
    ids = seed(user_id("alice@example.com"), marker=7)
    ok = client.get(url(ids, ordinal=1), headers=auth_headers)
    assert ok.status_code == 200 and ok.json()["marker"] == 7
    assert client.get(url(ids, ordinal=7), headers=auth_headers).status_code == 404


def test_a_citation_without_a_chunk_is_still_addressable(client, auth_headers):
    owner = user_id("alice@example.com")
    ids = seed(owner)
    start, end = span_of()
    # a real chunk that the citation points at, then deleted (ON DELETE SET NULL)
    chunk = execute(
        "INSERT INTO document_chunks (document_id, chunk_index, start_offset, end_offset,"
        " text, span_sha256, embedding) VALUES (:d, 3, :s, :e, :t, :h,"
        " array_fill(0::real, ARRAY[384])::vector(384)) RETURNING id",
        d=ids["document"],
        s=start,
        e=end,
        t=TEXT[start:end],
        h=sha(TEXT[start:end]),
    ).scalar_one()
    execute(
        "UPDATE message_citations SET chunk_id = :c WHERE message_id = :m",
        c=chunk,
        m=ids["message"],
    )
    assert client.get(url(ids), headers=auth_headers).status_code == 200

    execute("DELETE FROM document_chunks WHERE id = :c", c=chunk)

    assert execute("SELECT chunk_id FROM message_citations").scalar_one() is None
    response = client.get(url(ids), headers=auth_headers)
    assert response.status_code == 200
    assert response.json()["text"] == "The cited sentence is here."


# ---------- authentication and 404s ----------


def test_the_route_requires_authentication(client):
    assert client.get(f"{API}/1/messages/1/citations/1/span").status_code == 401


def test_an_invalid_token_is_rejected(client):
    response = client.get(
        f"{API}/1/messages/1/citations/1/span", headers={"Authorization": "Bearer nope"}
    )
    assert response.status_code == 401


def test_a_foreign_conversation_message_or_citation_is_the_same_404(client, make_user):
    alice, _, bob, bob_id = two_users(make_user)
    theirs = seed(bob_id)

    foreign = client.get(url(theirs), headers=alice)
    missing = client.get(url(theirs, conversation=999_999), headers=alice)
    owner_sees = client.get(url(theirs), headers=bob)

    assert foreign.status_code == missing.status_code == 404
    assert foreign.json() == missing.json() == NOT_FOUND
    assert foreign.headers["content-type"] == missing.headers["content-type"]
    assert owner_sees.status_code == 200
    assert_no_source_text(foreign)


def test_a_message_of_another_conversation_of_the_same_user_is_404(
    client, auth_headers
):
    owner = user_id("alice@example.com")
    first = seed(owner)
    second = seed(owner)

    wrong = client.get(url(first, message=second["message"]), headers=auth_headers)
    right = client.get(url(second), headers=auth_headers)

    assert wrong.status_code == 404 and wrong.json() == NOT_FOUND
    assert right.status_code == 200


def test_another_users_message_id_under_my_conversation_is_404(client, make_user):
    alice, alice_id, _, bob_id = two_users(make_user)
    mine = seed(alice_id)
    theirs = seed(bob_id)

    response = client.get(url(mine, message=theirs["message"]), headers=alice)

    assert response.status_code == 404 and response.json() == NOT_FOUND
    assert_no_source_text(response)


def test_a_user_message_without_citations_and_a_missing_ordinal_are_404(
    client, auth_headers
):
    ids = seed(user_id("alice@example.com"))
    user_message = execute(
        "SELECT id FROM messages WHERE conversation_id = :c AND seq = 1",
        c=ids["conversation"],
    ).scalar_one()
    for response in (
        client.get(url(ids, message=user_message), headers=auth_headers),
        client.get(url(ids, ordinal=2), headers=auth_headers),
    ):
        assert response.status_code == 404 and response.json() == NOT_FOUND


@pytest.mark.parametrize("bad", [0, -1, 2_147_483_648, 10**30])
@pytest.mark.parametrize("position", ["conversation", "message", "ordinal"])
def test_ids_that_cannot_exist_are_the_same_404(client, auth_headers, position, bad):
    ids = seed(user_id("alice@example.com"))
    args = {
        "conversation": ids["conversation"],
        "message": ids["message"],
        "ordinal": 1,
    }
    args[position] = bad
    response = client.get(
        url(
            ids,
            ordinal=args["ordinal"],
            conversation=args["conversation"],
            message=args["message"],
        ),
        headers=auth_headers,
    )
    assert response.status_code == 404 and response.json() == NOT_FOUND


def test_non_integer_ids_are_validation_errors(client, auth_headers):
    assert (
        client.get(
            f"{API}/x/messages/1/citations/1/span", headers=auth_headers
        ).status_code
        == 422
    )


def test_the_previous_conversation_404_body_is_unchanged(client, auth_headers):
    response = client.get(f"{API}/999999", headers=auth_headers)
    assert response.status_code == 404
    assert response.json() == {"detail": "Conversation not found"}


# ---------- the document ----------


def test_a_deleted_document_is_410_and_leaks_nothing(client, auth_headers):
    ids = seed(user_id("alice@example.com"))
    execute("DELETE FROM documents WHERE id = :d", d=ids["document"])

    response = client.get(url(ids), headers=auth_headers)

    assert response.status_code == 410 and response.json() == GONE
    assert_no_source_text(response)
    # the citation itself is untouched (no foreign key) and the conversation still reads
    assert (
        client.get(
            f"{API}/{ids['conversation']}/messages", headers=auth_headers
        ).status_code
        == 200
    )


def test_a_document_of_another_user_is_the_same_410_as_a_missing_one(client, make_user):
    alice, alice_id, _, bob_id = two_users(make_user)
    # alice's citation points at bob's document (cannot happen through publish: corrupt data)
    ids = seed(alice_id, document_owner=bob_id)
    foreign = client.get(url(ids), headers=alice)

    execute("DELETE FROM documents WHERE id = :d", d=ids["document"])
    missing = client.get(url(ids), headers=alice)

    assert foreign.status_code == missing.status_code == 410
    assert foreign.json() == missing.json() == GONE
    assert_no_source_text(foreign)


def test_a_document_without_extracted_text_is_409_source_unavailable(
    client, auth_headers
):
    ids = seed(user_id("alice@example.com"))
    execute(
        "UPDATE documents SET extracted_text = NULL WHERE id = :d", d=ids["document"]
    )

    response = client.get(url(ids), headers=auth_headers)

    assert response.status_code == 409 and response.json() == UNAVAILABLE


# ---------- integrity ----------


def test_a_changed_source_is_409_and_returns_no_text(client, auth_headers):
    ids = seed(user_id("alice@example.com"))
    execute(
        "UPDATE documents SET extracted_text = extracted_text || ' tampered' WHERE id = :d",
        d=ids["document"],
    )

    response = client.get(url(ids), headers=auth_headers)

    assert response.status_code == 409 and response.json() == CHANGED
    assert_no_source_text(response)


def test_the_source_version_is_provenance_only_and_never_compared(client, auth_headers):
    ids = seed(user_id("alice@example.com"), source_version=5)
    execute("UPDATE documents SET source_version = 9 WHERE id = :d", d=ids["document"])

    response = client.get(url(ids), headers=auth_headers)

    assert response.status_code == 200 and response.json()["source_version"] == 5


def test_a_null_document_source_hash_does_not_matter(client, auth_headers):
    # the citation's own snapshot is the contract, not documents.source_sha256
    ids = seed(user_id("alice@example.com"))
    execute(
        "UPDATE documents SET source_sha256 = NULL WHERE id = :d", d=ids["document"]
    )
    assert client.get(url(ids), headers=auth_headers).status_code == 200


def test_a_span_hash_mismatch_is_a_fixed_500(client, auth_headers):
    ids = seed(user_id("alice@example.com"), span_sha256=sha("another span"))

    response = client.get(url(ids), headers=auth_headers)

    assert response.status_code == 500 and response.json() == INTEGRITY
    assert_no_source_text(response)
    assert sha("another span") not in response.text


def test_offsets_beyond_the_text_are_a_fixed_500(client, auth_headers):
    start, _ = span_of()
    ids = seed(user_id("alice@example.com"), end_offset=len(TEXT) + 50)

    response = client.get(url(ids), headers=auth_headers)

    assert start < len(TEXT)
    assert response.status_code == 500 and response.json() == INTEGRITY
    assert_no_source_text(response)


def test_database_checks_stop_negative_reversed_and_empty_offsets_from_being_stored():
    # the endpoint never has to serve them: the snapshot CHECK rejects them on insert
    owner = execute(
        "INSERT INTO users (email, hashed_password) VALUES ('x@example.com', 'h') RETURNING id"
    ).scalar_one()
    for start, end in ((-1, 5), (5, 5), (6, 5)):
        with pytest.raises(IntegrityError, match="offsets_valid"):
            seed(owner, start_offset=start, end_offset=end)


# ---------- logging and leakage ----------


@pytest.mark.parametrize(
    "tamper",
    [
        pytest.param({"span_sha256": "f" * 64}, id="span"),
        pytest.param({"end_offset": len(TEXT) + 9}, id="offsets"),
    ],
)
def test_a_500_logs_only_ids_and_a_reason_and_never_text_or_hashes(
    client, auth_headers, caplog, tamper
):
    ids = seed(user_id("alice@example.com"), **tamper)

    with caplog.at_level(logging.DEBUG):
        response = client.get(url(ids), headers=auth_headers)

    assert response.status_code == 500
    rejected = [r for r in caplog.records if "citation span rejected" in r.getMessage()]
    assert len(rejected) == 1
    line = rejected[0]
    assert line.exc_info is None
    assert f"conversation_id={ids['conversation']}" in line.getMessage()
    assert "reason=" in line.getMessage()
    everything = caplog.text + "".join(r.getMessage() for r in caplog.records)
    for word in SECRET_WORDS:
        assert word not in everything
    for secret in (sha(TEXT), "f" * 64, sha("The cited sentence is here.")):
        assert secret not in everything
    assert not [r for r in caplog.records if r.exc_info]  # no traceback anywhere


def test_a_409_logs_no_text_or_hashes(client, auth_headers, caplog):
    ids = seed(user_id("alice@example.com"))
    execute(
        "UPDATE documents SET extracted_text = extracted_text || 'x' WHERE id = :d",
        d=ids["document"],
    )

    with caplog.at_level(logging.DEBUG):
        response = client.get(url(ids), headers=auth_headers)

    assert response.status_code == 409
    for word in SECRET_WORDS:
        assert word not in caplog.text
    assert sha(TEXT) not in caplog.text


# ---------- queries and loading ----------


def test_only_one_statement_reads_document_text_and_nothing_unrelated_is_loaded(
    client, auth_headers
):
    ids = seed(user_id("alice@example.com"))
    statements = []

    def record(conn, cursor, statement, parameters, context, executemany):
        statements.append(statement)

    event.listen(engine, "before_cursor_execute", record)
    try:
        response = client.get(url(ids), headers=auth_headers)
    finally:
        event.remove(engine, "before_cursor_execute", record)

    assert response.status_code == 200
    text_reads = [s for s in statements if "extracted_text" in s]
    assert len(text_reads) == 1
    document_reads = [s for s in statements if "FROM documents" in s]
    assert document_reads == text_reads
    for unrelated in (
        "description",
        "stored_name",
        "processing_error",
        "indexed_signature",
    ):
        assert unrelated not in text_reads[0]
    assert not [s for s in statements if "document_chunks" in s]
    # user lookup, citation chain, document: three statements, no per-field queries
    selects = [s for s in statements if s.lstrip().upper().startswith("SELECT")]
    assert len(selects) == 3


def test_the_citation_query_reads_no_document_text(client, auth_headers):
    ids = seed(user_id("alice@example.com"))
    statements = []

    def record(conn, cursor, statement, parameters, context, executemany):
        statements.append(statement)

    event.listen(engine, "before_cursor_execute", record)
    try:
        client.get(url(ids, ordinal=2), headers=auth_headers)  # no such citation: 404
    finally:
        event.remove(engine, "before_cursor_execute", record)

    assert not [s for s in statements if "extracted_text" in s or "FROM documents" in s]


# ---------- rate limit ----------


def test_the_span_route_is_limited_to_30_requests_a_minute(client, auth_headers):
    # fixtures (user registration, login) have already run with the limiter off
    previous = limiter.enabled
    limiter.reset()
    limiter.enabled = True
    try:
        statuses = [
            client.get(
                f"{API}/1/messages/1/citations/1/span", headers=auth_headers
            ).status_code
            for _ in range(31)
        ]
    finally:
        limiter.reset()
        limiter.enabled = previous

    assert statuses[:30] == [404] * 30
    assert statuses[30] == 429
    assert limiter.enabled is previous
    # and the limit is gone again once the state is restored
    assert (
        client.get(
            f"{API}/1/messages/1/citations/1/span", headers=auth_headers
        ).status_code
        == 404
    )


# ---------- no other endpoint ----------


@pytest.mark.parametrize("method", ["POST", "PUT", "PATCH", "DELETE"])
def test_the_span_route_is_read_only(client, auth_headers, method):
    ids = seed(user_id("alice@example.com"))
    response = client.request(method, url(ids), headers=auth_headers, json={"x": 1})
    assert response.status_code == 405


def test_client_supplied_offsets_and_document_ids_are_ignored(client, auth_headers):
    ids = seed(user_id("alice@example.com"))
    other_document = add_document(
        user_id("alice@example.com"), "completely different text"
    )

    response = client.get(
        url(ids)
        + f"?start_offset=0&end_offset=5&document_id={other_document}&length=3",
        headers=auth_headers,
    )

    assert response.status_code == 200
    assert response.json()["text"] == "The cited sentence is here."
    assert response.json()["document_id"] == ids["document"]
