"""R6 tests: the ``searchable`` flag on every document response.

Runs against documind_test. States are written straight to the database, honoring the table's
check constraints. No test needs the embedding model: the current embedding id is read from the
same function the endpoints use, and constructing an Embedder does not load it.
"""
import hashlib
from datetime import datetime, timezone

import pytest
from sqlalchemy import event, text, update

from app.api import documents as documents_api
from app.core.database import SessionLocal, engine
from app.crud import document as crud
from app.models.chunk import EMBEDDING_DIM, DocumentChunk
from app.models.document import Document
from app.models.user import User
from tests.document_factory import insert_document

DOCUMENTS = "/api/v1/documents"
CURRENT_ID = documents_api._current_embedding_id()
OTHER_ID = "intfloat/multilingual-e5-small@" + "0" * 40
PUBLISHED_AT = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)

PUBLICATION = dict(
    indexing_status="indexed",
    indexed_source_version=1,
    source_sha256=hashlib.sha256(b"source text").hexdigest(),
    indexed_signature="test-signature",
    indexed_embedding_id=CURRENT_ID,
    indexed_at=PUBLISHED_AT,
)


# ---------- helpers ----------

def create_doc(client, headers, filename="notes.txt"):
    # Inserted directly; the one test that checks the create response itself still uses the API.
    return insert_document(headers, filename)


def set_state(document_id, **values):
    with engine.begin() as connection:
        result = connection.execute(
            update(Document).where(Document.id == document_id).values(**values)
        )
    assert result.rowcount == 1


def add_chunk(document_id, content="FastAPI dependency injection"):
    embedding = [0.0] * EMBEDDING_DIM
    embedding[0] = 1.0
    with SessionLocal() as session:
        session.add(
            DocumentChunk(
                document_id=document_id,
                chunk_index=0,
                start_offset=0,
                end_offset=len(content),
                text=content,
                span_sha256=hashlib.sha256(content.encode("utf-8")).hexdigest(),
                embedding=embedding,
            )
        )
        session.commit()


def make_indexed(client, headers, filename="indexed.txt"):
    """A completed, indexed, current document with a chunk: the one searchable state."""
    document_id = create_doc(client, headers, filename)
    set_state(document_id, processing_status="completed", **PUBLICATION)
    add_chunk(document_id)
    return document_id


def get_one(client, headers, document_id):
    response = client.get(f"{DOCUMENTS}/{document_id}", headers=headers)
    assert response.status_code == 200, response.text
    return response.json()


def get_list(client, headers):
    response = client.get(f"{DOCUMENTS}?limit=100", headers=headers)
    assert response.status_code == 200, response.text
    return {item["id"]: item for item in response.json()}


def user_id(email):
    with SessionLocal() as session:
        return session.query(User).filter(User.email == email).one().id


# ---------- every state, through the single-document and the list response ----------

# name -> (columns written after creation, add a chunk, expected searchable)
CASES = {
    "pending extraction": (dict(processing_status="pending"), False, False),
    "extraction in progress": (dict(processing_status="processing"), False, False),
    "extraction failed": (
        dict(processing_status="failed", processing_error="Processing failed"),
        False,
        False,
    ),
    "completed, never indexed": (dict(processing_status="completed"), False, False),
    "indexed": (dict(processing_status="completed", **PUBLICATION), True, True),
    "indexing pending over a valid publication": (
        dict(processing_status="completed", **{**PUBLICATION, "indexing_status": "pending"}),
        True,
        False,
    ),
    "indexing failed": (
        dict(
            processing_status="completed",
            **{**PUBLICATION, "indexing_status": "failed"},
            indexing_error="Indexing failed",
        ),
        True,
        False,
    ),
    "indexed under another embedding model": (
        dict(
            processing_status="completed",
            **{**PUBLICATION, "indexed_embedding_id": OTHER_ID},
        ),
        True,
        False,
    ),
    "indexed for an older source version": (
        dict(processing_status="completed", source_version=2, **PUBLICATION),
        True,
        False,
    ),
    "marked indexed but no chunks": (
        dict(processing_status="completed", **PUBLICATION),
        False,
        False,
    ),
    "marked indexed with a recorded error": (
        dict(processing_status="completed", **PUBLICATION, indexing_error="Indexing failed"),
        True,
        False,
    ),
}


@pytest.mark.parametrize("name", list(CASES))
def test_single_document_flag_for_each_state(client, auth_headers, name):
    columns, with_chunk, expected = CASES[name]
    document_id = create_doc(client, auth_headers)
    set_state(document_id, **columns)
    if with_chunk:
        add_chunk(document_id)

    body = get_one(client, auth_headers, document_id)

    assert body["searchable"] is expected


def test_in_progress_indexing_is_not_searchable(client, auth_headers):
    document_id = create_doc(client, auth_headers)
    set_state(document_id, processing_status="completed", **PUBLICATION)
    add_chunk(document_id)
    with engine.begin() as connection:
        connection.execute(
            text(
                "UPDATE documents SET indexing_status = 'indexing', indexing_attempt = 1, "
                "indexing_lease_expires_at = clock_timestamp() + interval '1 hour' "
                "WHERE id = :id"
            ),
            {"id": document_id},
        )

    assert get_one(client, auth_headers, document_id)["searchable"] is False


def test_list_agrees_with_single_document_for_every_state(client, auth_headers):
    ids = {}
    for name, (columns, with_chunk, _expected) in CASES.items():
        document_id = create_doc(client, auth_headers, f"{len(ids)}.txt")
        set_state(document_id, **columns)
        if with_chunk:
            add_chunk(document_id)
        ids[name] = document_id

    listed = get_list(client, auth_headers)

    assert set(listed) == set(ids.values())
    for name, document_id in ids.items():
        expected = CASES[name][2]
        assert listed[document_id]["searchable"] is expected, name
        assert get_one(client, auth_headers, document_id)["searchable"] is expected, name


def test_every_response_carries_a_real_boolean(client, auth_headers):
    bare = insert_document(auth_headers, "a.txt")
    assert get_one(client, auth_headers, bare)["searchable"] is False

    document_id = make_indexed(client, auth_headers)
    patched = client.patch(
        f"{DOCUMENTS}/{document_id}", json={"description": "renamed"}, headers=auth_headers
    )
    assert patched.status_code == 200
    assert patched.json()["searchable"] is True
    assert get_one(client, auth_headers, document_id)["searchable"] is True


def test_upload_response_is_not_searchable(client, auth_headers):
    response = client.post(
        f"{DOCUMENTS}/upload",
        files={"file": ("notes.txt", b"hello world", "text/plain")},
        headers=auth_headers,
    )

    assert response.status_code == 201, response.text
    assert response.json()["searchable"] is False


# ---------- ownership ----------

def test_one_users_index_never_marks_another_users_documents(client, make_user):
    alice = make_user("alice@example.com")
    bob = make_user("bob@example.com")
    alice_doc = make_indexed(client, alice)
    bob_doc = create_doc(client, bob, "bobs.txt")

    assert get_one(client, alice, alice_doc)["searchable"] is True
    assert get_one(client, bob, bob_doc)["searchable"] is False
    assert set(get_list(client, bob)) == {bob_doc}
    assert get_list(client, alice)[alice_doc]["searchable"] is True
    assert client.get(f"{DOCUMENTS}/{alice_doc}", headers=bob).status_code == 404


def test_the_flag_query_ignores_documents_of_other_owners(client, make_user, db):
    alice = make_user("alice@example.com")
    make_user("bob@example.com")
    alice_doc = make_indexed(client, alice)

    own = crud.get_searchable_flags(db, user_id("alice@example.com"), [alice_doc], CURRENT_ID)
    foreign = crud.get_searchable_flags(db, user_id("bob@example.com"), [alice_doc], CURRENT_ID)

    assert own == {alice_doc: True}
    assert foreign == {}
    assert crud.get_searchable_flags(db, user_id("alice@example.com"), [], CURRENT_ID) == {}


# ---------- no per-document queries ----------

def count_document_statements(client, headers):
    statements = []

    def record(conn, cursor, statement, parameters, context, executemany):
        statements.append(statement)

    event.listen(engine, "before_cursor_execute", record)
    try:
        response = client.get(f"{DOCUMENTS}?limit=100", headers=headers)
    finally:
        event.remove(engine, "before_cursor_execute", record)
    assert response.status_code == 200
    return len([s for s in statements if "FROM documents" in s]), len(response.json())


def test_the_list_costs_the_same_number_of_queries_for_one_or_many_documents(
    client, auth_headers
):
    make_indexed(client, auth_headers, "first.txt")
    one_query_count, one_size = count_document_statements(client, auth_headers)

    for index in range(5):
        make_indexed(client, auth_headers, f"more-{index}.txt")
    many_query_count, many_size = count_document_statements(client, auth_headers)

    assert (one_size, many_size) == (1, 6)
    assert many_query_count == one_query_count
