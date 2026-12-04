"""C10.1 tests: the read side of the conversations API.

GET /api/v1/conversations, GET /api/v1/conversations/{id}, GET /api/v1/conversations/{id}/messages
and DELETE /api/v1/conversations/{id}. Runs against documind_test; rows are seeded with SQL that
satisfies every CHECK (the chat tables have no other writer yet). No LLM, no embedder, no Groq.
"""

from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import event

from app.core.database import engine
from tests.chat_pipeline_db import add_attempt, execute, make_request, rows

API = "/api/v1/conversations"
UTC = timezone.utc
NOT_FOUND = {"detail": "Conversation not found"}
BASE = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
SHA_A = "a" * 64
SHA_B = "b" * 64

CONVERSATION_FIELDS = {"id", "title", "created_at", "updated_at"}
MESSAGE_FIELDS = {
    "id",
    "seq",
    "role",
    "content",
    "created_at",
    "citations",
    "attribution",
}
CITATION_FIELDS = {
    "ordinal",
    "marker",
    "document_id",
    "chunk_index",
    "start_offset",
    "end_offset",
    "page_start",
    "page_end",
    "span_sha256",
    "source_version",
    "source_sha256",
}
FORBIDDEN_WORDS = (
    "owner",
    "request",
    "attempt",
    "idempotency",
    "provider",
    "token",
    "extracted_text",
    "chunk_id",
)


# ---------- helpers ----------


def user_id(email):
    return execute("SELECT id FROM users WHERE email = :e", e=email).scalar_one()


def two_users(make_user):
    alice = make_user("alice@example.com")
    bob = make_user("bob@example.com")
    return alice, user_id("alice@example.com"), bob, user_id("bob@example.com")


def add_conversation(owner, title=None, updated_at=BASE):
    return execute(
        "INSERT INTO conversations (owner_id, title, created_at, updated_at)"
        " VALUES (:o, :t, :u, :u) RETURNING id",
        o=owner,
        t=title,
        u=updated_at,
    ).scalar_one()


def add_message(conversation_id, seq, role="user", content=None, created=BASE):
    return execute(
        "INSERT INTO messages (conversation_id, seq, role, content, created_at)"
        " VALUES (:c, :s, :r, :t, :d) RETURNING id",
        c=conversation_id,
        s=seq,
        r=role,
        t=content or f"{role} message {seq}",
        d=created + timedelta(seconds=seq),
    ).scalar_one()


def add_citation(message_id, ordinal, marker=None, **overrides):
    values = {
        "message_id": message_id,
        "ordinal": ordinal,
        "marker": marker or ordinal,
        "chunk_id": None,
        "document_id": 900 + ordinal,
        "chunk_index": ordinal - 1,
        "start_offset": 10 * ordinal,
        "end_offset": 10 * ordinal + 7,
        "page_start": None,
        "page_end": None,
        "span_sha256": SHA_A,
        "source_version": 1,
        "source_sha256": SHA_B,
    } | overrides
    columns = ", ".join(values)
    placeholders = ", ".join(f":{name}" for name in values)
    return execute(
        f"INSERT INTO message_citations ({columns}) VALUES ({placeholders}) RETURNING id",
        **values,
    ).scalar_one()


def seed_chat(owner, title="Chat"):
    """A conversation with a user message, an assistant message and two citations."""
    conversation = add_conversation(owner, title)
    question = add_message(conversation, 1, "user", "What is X?")
    answer = add_message(conversation, 2, "assistant", "X is Y [1] and Z [2].")
    add_citation(answer, 1, 1)
    add_citation(answer, 2, 2, page_start=3, page_end=4)
    return conversation, question, answer


def collect_statements():
    statements = []

    def record(conn, cursor, statement, parameters, context, executemany):
        statements.append(statement)

    event.listen(engine, "before_cursor_execute", record)
    return statements, lambda: event.remove(engine, "before_cursor_execute", record)


# ---------- authentication ----------

ROUTES = [
    ("GET", API),
    ("GET", f"{API}/1"),
    ("GET", f"{API}/1/messages"),
    ("DELETE", f"{API}/1"),
]


@pytest.mark.parametrize(("method", "path"), ROUTES)
def test_every_route_requires_authentication(client, method, path):
    assert client.request(method, path).status_code == 401


@pytest.mark.parametrize(("method", "path"), ROUTES)
def test_an_invalid_token_is_rejected_like_the_other_routes(client, method, path):
    response = client.request(
        method, path, headers={"Authorization": "Bearer not-a-token"}
    )
    assert response.status_code == 401
    assert response.json() == {"detail": "Invalid or expired token"}


@pytest.mark.parametrize(("method", "path"), ROUTES)
def test_a_token_of_a_deleted_user_is_rejected(client, make_user, method, path):
    headers = make_user("gone@example.com")
    assert client.delete("/api/v1/auth/me", headers=headers).status_code == 204
    assert client.request(method, path, headers=headers).status_code == 401


# ---------- list ----------


def test_the_list_is_empty_for_a_user_without_conversations(client, auth_headers):
    response = client.get(API, headers=auth_headers)
    assert response.status_code == 200 and response.json() == []


def test_the_list_shows_only_the_callers_conversations(client, make_user):
    alice, alice_id, bob, bob_id = two_users(make_user)
    mine = add_conversation(alice_id, "mine")
    theirs = add_conversation(bob_id, "theirs")

    ids_alice = [c["id"] for c in client.get(API, headers=alice).json()]
    ids_bob = [c["id"] for c in client.get(API, headers=bob).json()]

    assert ids_alice == [mine] and ids_bob == [theirs]


def test_a_list_item_has_exactly_the_approved_fields_and_a_nullable_title(
    client, auth_headers
):
    owner = user_id("alice@example.com")
    titled = add_conversation(owner, "Has a title", BASE + timedelta(minutes=1))
    untitled = add_conversation(owner, None, BASE)

    items = {c["id"]: c for c in client.get(API, headers=auth_headers).json()}

    assert set(items[titled]) == CONVERSATION_FIELDS
    assert items[titled]["title"] == "Has a title"
    assert items[untitled]["title"] is None
    assert items[titled]["created_at"] and items[titled]["updated_at"]


def test_the_list_is_ordered_by_updated_at_then_id_descending(client, auth_headers):
    owner = user_id("alice@example.com")
    oldest = add_conversation(owner, "oldest", BASE)
    tie_low = add_conversation(owner, "tie low", BASE + timedelta(hours=1))
    tie_high = add_conversation(owner, "tie high", BASE + timedelta(hours=1))
    newest = add_conversation(owner, "newest", BASE + timedelta(hours=2))

    ids = [c["id"] for c in client.get(API, headers=auth_headers).json()]

    assert ids == [newest, tie_high, tie_low, oldest]


def test_the_list_does_not_include_messages(client, auth_headers):
    seed_chat(user_id("alice@example.com"))
    item = client.get(API, headers=auth_headers).json()[0]
    assert "messages" not in item and "citations" not in item


def test_list_pagination_pages_cover_everything_once(client, auth_headers):
    owner = user_id("alice@example.com")
    created = [
        add_conversation(owner, f"c{i}", BASE + timedelta(minutes=i)) for i in range(5)
    ]
    expected = list(reversed(created))

    pages = [
        [
            c["id"]
            for c in client.get(f"{API}?skip={s}&limit=2", headers=auth_headers).json()
        ]
        for s in (0, 2, 4, 6)
    ]

    assert pages == [expected[0:2], expected[2:4], expected[4:5], []]


def test_the_default_list_limit_is_20_and_100_is_the_maximum(client, auth_headers):
    owner = user_id("alice@example.com")
    for i in range(25):
        add_conversation(owner, f"c{i}", BASE + timedelta(minutes=i))

    assert len(client.get(API, headers=auth_headers).json()) == 20
    assert len(client.get(f"{API}?limit=100", headers=auth_headers).json()) == 25


@pytest.mark.parametrize(
    "query", ["skip=-1", "limit=0", "limit=101", "limit=-5", "skip=x", "limit=x"]
)
@pytest.mark.parametrize("suffix", ["", "/1/messages"])
def test_invalid_pagination_parameters_are_422(client, auth_headers, query, suffix):
    assert client.get(f"{API}{suffix}?{query}", headers=auth_headers).status_code == 422


# ---------- one conversation ----------


def test_a_conversation_is_returned_with_the_approved_fields(client, auth_headers):
    conversation = add_conversation(user_id("alice@example.com"), "Title")

    response = client.get(f"{API}/{conversation}", headers=auth_headers)

    assert response.status_code == 200
    body = response.json()
    assert set(body) == CONVERSATION_FIELDS
    assert (body["id"], body["title"]) == (conversation, "Title")


def test_a_foreign_and_a_missing_conversation_are_indistinguishable(client, make_user):
    alice, _, bob, bob_id = two_users(make_user)
    theirs = add_conversation(bob_id, "secret title")

    for path in ("", "/messages"):
        foreign = client.get(f"{API}/{theirs}{path}", headers=alice)
        missing = client.get(f"{API}/999999{path}", headers=alice)
        assert foreign.status_code == missing.status_code == 404
        assert foreign.json() == missing.json() == NOT_FOUND
        assert foreign.headers["content-type"] == missing.headers["content-type"]
    # the owner still sees it
    assert client.get(f"{API}/{theirs}", headers=bob).status_code == 200


@pytest.mark.parametrize("bad_id", [0, -1, 2_147_483_648, 10**30])
def test_ids_that_cannot_exist_are_the_same_404(client, auth_headers, bad_id):
    for method, suffix in (("GET", ""), ("GET", "/messages"), ("DELETE", "")):
        response = client.request(
            method, f"{API}/{bad_id}{suffix}", headers=auth_headers
        )
        assert response.status_code == 404 and response.json() == NOT_FOUND


def test_a_non_integer_id_is_a_validation_error(client, auth_headers):
    assert client.get(f"{API}/abc", headers=auth_headers).status_code == 422


# ---------- messages and citations ----------


def test_messages_come_back_in_seq_order_with_their_citations(client, auth_headers):
    owner = user_id("alice@example.com")
    conversation, question, answer = seed_chat(owner)

    response = client.get(f"{API}/{conversation}/messages", headers=auth_headers)

    assert response.status_code == 200
    messages = response.json()
    assert [(m["id"], m["seq"], m["role"]) for m in messages] == [
        (question, 1, "user"),
        (answer, 2, "assistant"),
    ]
    assert all(set(m) == MESSAGE_FIELDS for m in messages)
    assert [m["attribution"] for m in messages] == [None, None]  # nothing stored
    assert messages[0]["content"] == "What is X?" and messages[0]["citations"] == []
    assert messages[1]["content"] == "X is Y [1] and Z [2]."
    citations = messages[1]["citations"]
    assert all(set(c) == CITATION_FIELDS for c in citations)
    assert citations[0] == {
        "ordinal": 1,
        "marker": 1,
        "document_id": 901,
        "chunk_index": 0,
        "start_offset": 10,
        "end_offset": 17,
        "page_start": None,
        "page_end": None,
        "span_sha256": SHA_A,
        "source_version": 1,
        "source_sha256": SHA_B,
    }
    assert (citations[1]["page_start"], citations[1]["page_end"]) == (3, 4)


def test_the_history_returns_the_stored_attribution_and_infers_none(
    client, auth_headers
):
    conversation = add_conversation(user_id("alice@example.com"))
    stored = [
        ("documents", None),
        ("general", None),  # valid in the database, so served as stored
        ("unknown", None),
        ("unlabelled", "no_citation"),
        (None, None),
    ]
    for seq, (source, issue) in enumerate(stored, start=1):
        # tag-like text: the response must come from the columns, not from this
        content = "<<<ANSWER documents>>> text [1]"
        message = add_message(conversation, seq, "assistant", content)
        if source is not None:
            execute(
                "UPDATE messages SET answer_source = :s, answer_format = 'tags-v1',"
                " attribution_issue = :i WHERE id = :m",
                s=source,
                i=issue,
                m=message,
            )

    response = client.get(f"{API}/{conversation}/messages", headers=auth_headers)

    assert response.status_code == 200, response.text
    assert [m["attribution"] for m in response.json()] == [
        None if source is None else {"source": source, "issue": issue}
        for source, issue in stored
    ]


def test_messages_are_ordered_by_seq_not_by_insertion_or_time(client, auth_headers):
    conversation = add_conversation(user_id("alice@example.com"))
    # inserted out of order, with created_at running the opposite way
    late = add_message(conversation, 3, "user", created=BASE - timedelta(days=1))
    first = add_message(conversation, 1, "user", created=BASE + timedelta(days=1))
    middle = add_message(conversation, 2, "assistant", created=BASE)

    ids = [
        m["id"]
        for m in client.get(
            f"{API}/{conversation}/messages", headers=auth_headers
        ).json()
    ]

    assert ids == [first, middle, late]


def test_citations_are_ordered_by_ordinal_whatever_the_insertion_order(
    client, auth_headers
):
    conversation = add_conversation(user_id("alice@example.com"))
    add_message(conversation, 1, "user")
    answer = add_message(conversation, 2, "assistant")
    add_citation(answer, 3, 3)
    add_citation(answer, 1, 7)  # the marker need not equal the ordinal
    add_citation(answer, 2, 2)

    citations = client.get(
        f"{API}/{conversation}/messages", headers=auth_headers
    ).json()[1]["citations"]

    assert [(c["ordinal"], c["marker"]) for c in citations] == [(1, 7), (2, 2), (3, 3)]


def test_each_message_gets_only_its_own_citations(client, auth_headers):
    conversation = add_conversation(user_id("alice@example.com"))
    add_message(conversation, 1, "user")
    first = add_message(conversation, 2, "assistant")
    add_message(conversation, 3, "user")
    second = add_message(conversation, 4, "assistant")
    add_citation(first, 1, document_id=11)
    add_citation(second, 1, document_id=22)
    add_citation(second, 2, document_id=23)

    messages = client.get(f"{API}/{conversation}/messages", headers=auth_headers).json()

    assert [[c["document_id"] for c in m["citations"]] for m in messages] == [
        [],
        [11],
        [],
        [22, 23],
    ]


def test_message_pagination_pages_cover_everything_in_seq_order(client, auth_headers):
    conversation = add_conversation(user_id("alice@example.com"))
    ids = [
        add_message(conversation, seq, "user" if seq % 2 else "assistant")
        for seq in range(1, 6)
    ]

    def page(skip, limit):
        response = client.get(
            f"{API}/{conversation}/messages?skip={skip}&limit={limit}",
            headers=auth_headers,
        )
        return [m["id"] for m in response.json()]

    assert [page(0, 2), page(2, 2), page(4, 2), page(6, 2)] == [
        ids[0:2],
        ids[2:4],
        ids[4:5],
        [],
    ]


def test_citations_follow_their_messages_across_pages(client, auth_headers):
    conversation = add_conversation(user_id("alice@example.com"))
    add_message(conversation, 1, "user")
    answer = add_message(conversation, 2, "assistant")
    add_citation(answer, 1)

    first_page = client.get(
        f"{API}/{conversation}/messages?limit=1", headers=auth_headers
    ).json()
    second_page = client.get(
        f"{API}/{conversation}/messages?skip=1&limit=1", headers=auth_headers
    ).json()

    assert first_page[0]["citations"] == []
    assert [c["ordinal"] for c in second_page[0]["citations"]] == [1]


def test_pagination_never_leaks_messages_of_another_conversation(client, make_user):
    alice, alice_id, _, bob_id = two_users(make_user)
    mine = add_conversation(alice_id, "mine")
    theirs = add_conversation(bob_id, "theirs")
    my_ids = {add_message(mine, seq) for seq in (1, 2)}
    their_ids = {add_message(theirs, seq, content=f"SECRET {seq}") for seq in (1, 2, 3)}

    seen = []
    for skip in range(6):
        page = client.get(
            f"{API}/{mine}/messages?skip={skip}&limit=1", headers=alice
        ).json()
        seen += [m["id"] for m in page]

    assert set(seen) == my_ids and not (set(seen) & their_ids)
    assert (
        "SECRET"
        not in client.get(f"{API}/{mine}/messages?limit=100", headers=alice).text
    )


def test_an_owned_conversation_without_messages_returns_an_empty_list(
    client, auth_headers
):
    conversation = add_conversation(user_id("alice@example.com"))
    response = client.get(f"{API}/{conversation}/messages", headers=auth_headers)
    assert response.status_code == 200 and response.json() == []


def test_citations_are_the_stored_snapshot_even_when_the_document_is_gone(
    client, auth_headers
):
    # document_id has no foreign key and chunk_id may be NULL: nothing is looked up
    conversation = add_conversation(user_id("alice@example.com"))
    add_message(conversation, 1, "user")
    answer = add_message(conversation, 2, "assistant")
    add_citation(answer, 1, document_id=424242, source_version=7, chunk_id=None)

    citation = client.get(
        f"{API}/{conversation}/messages", headers=auth_headers
    ).json()[1]["citations"][0]

    assert (citation["document_id"], citation["source_version"]) == (424242, 7)


def test_responses_expose_no_internal_chat_request_or_provider_data(
    client, auth_headers
):
    owner = user_id("alice@example.com")
    conversation, question, answer = seed_chat(owner)
    request = make_request(owner, status="succeeded")
    add_attempt(request, "succeeded", charged=50, usage=(30, 20))
    execute(
        "UPDATE chat_requests SET conversation_id = :c, user_message_id = :u,"
        " assistant_message_id = :a WHERE id = :r",
        c=conversation,
        u=question,
        a=answer,
        r=request,
    )

    bodies = [
        client.get(API, headers=auth_headers).text,
        client.get(f"{API}/{conversation}", headers=auth_headers).text,
        client.get(f"{API}/{conversation}/messages", headers=auth_headers).text,
    ]

    for body in bodies:
        for word in FORBIDDEN_WORDS:
            assert word not in body, word


def test_reading_messages_loads_no_document_text_and_does_not_query_per_message(
    client, auth_headers
):
    owner = user_id("alice@example.com")
    small = add_conversation(owner)
    for seq in (1, 2):
        add_citation(add_message(small, seq, "assistant"), 1)
    large = add_conversation(owner)
    for seq in range(1, 9):
        add_citation(add_message(large, seq, "assistant"), 1)

    statements, stop = collect_statements()
    try:
        client.get(f"{API}/{small}/messages", headers=auth_headers)
        few = len(statements)
        statements.clear()
        client.get(f"{API}/{large}/messages", headers=auth_headers)
        many = len(statements)
        text_seen = [s for s in statements if "extracted_text" in s or "documents" in s]
    finally:
        stop()

    assert few == many, "the number of queries grows with the number of messages"
    assert text_seen == []


# ---------- delete ----------


def count(table):
    return execute(f"SELECT count(*) FROM {table}").scalar_one()


def test_deleting_an_owned_conversation_returns_204_with_an_empty_body(
    client, auth_headers
):
    conversation, _, _ = seed_chat(user_id("alice@example.com"))

    response = client.delete(f"{API}/{conversation}", headers=auth_headers)

    assert response.status_code == 204 and response.content == b""
    assert client.get(f"{API}/{conversation}", headers=auth_headers).status_code == 404
    assert client.get(API, headers=auth_headers).json() == []


def test_deleting_cascades_to_messages_and_citations_only_for_that_conversation(
    client, auth_headers
):
    owner = user_id("alice@example.com")
    doomed, _, _ = seed_chat(owner, "doomed")
    kept, kept_question, kept_answer = seed_chat(owner, "kept")
    assert (count("messages"), count("message_citations")) == (4, 4)

    assert client.delete(f"{API}/{doomed}", headers=auth_headers).status_code == 204

    assert (count("messages"), count("message_citations")) == (2, 2)
    remaining = client.get(f"{API}/{kept}/messages", headers=auth_headers).json()
    assert [m["id"] for m in remaining] == [kept_question, kept_answer]
    assert len(remaining[1]["citations"]) == 2


def test_deleting_keeps_chat_requests_and_attempts_with_pointers_set_to_null(
    client, auth_headers
):
    owner = user_id("alice@example.com")
    conversation, question, answer = seed_chat(owner)
    request = make_request(owner, status="succeeded")
    add_attempt(request, "succeeded", charged=80, usage=(50, 30))
    execute(
        "UPDATE chat_requests SET conversation_id = :c, user_message_id = :u,"
        " assistant_message_id = :a WHERE id = :r",
        c=conversation,
        u=question,
        a=answer,
        r=request,
    )

    assert (
        client.delete(f"{API}/{conversation}", headers=auth_headers).status_code == 204
    )

    row = rows(
        "SELECT conversation_id, user_message_id, assistant_message_id, status"
        " FROM chat_requests WHERE id = :r",
        r=request,
    )[0]
    assert tuple(row) == (None, None, None, "succeeded")
    attempt = rows(
        "SELECT status, charged_tokens FROM chat_request_attempts WHERE request_id = :r",
        r=request,
    )
    assert [tuple(a) for a in attempt] == [("succeeded", 80)]


def test_a_user_cannot_delete_another_users_conversation(client, make_user):
    alice, _, bob, bob_id = two_users(make_user)
    theirs, _, _ = seed_chat(bob_id)

    foreign = client.delete(f"{API}/{theirs}", headers=alice)
    missing = client.delete(f"{API}/999999", headers=alice)

    assert foreign.status_code == missing.status_code == 404
    assert foreign.json() == missing.json() == NOT_FOUND
    assert (count("conversations"), count("messages"), count("message_citations")) == (
        1,
        2,
        2,
    )
    assert client.get(f"{API}/{theirs}", headers=bob).status_code == 200


def test_deleting_twice_gives_204_then_404(client, auth_headers):
    conversation = add_conversation(user_id("alice@example.com"))
    assert (
        client.delete(f"{API}/{conversation}", headers=auth_headers).status_code == 204
    )
    second = client.delete(f"{API}/{conversation}", headers=auth_headers)
    assert second.status_code == 404 and second.json() == NOT_FOUND


# ---------- no other endpoint ----------


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("POST", API),
        ("PUT", f"{API}/1"),
        ("PATCH", f"{API}/1"),
        ("POST", f"{API}/1/messages"),
        ("POST", f"{API}/1/ask"),
        ("GET", f"{API}/1/messages/1"),
    ],
)
def test_there_is_no_write_or_chat_endpoint(client, auth_headers, method, path):
    response = client.request(
        method, path, headers=auth_headers, json={"question": "hi"}
    )
    assert response.status_code in (404, 405)


def test_the_user_id_is_never_taken_from_the_request(client, make_user):
    alice, alice_id, _, bob_id = two_users(make_user)
    add_conversation(bob_id, "theirs")
    mine = add_conversation(alice_id, "mine")

    response = client.get(
        f"{API}?owner_id={bob_id}&user_id={bob_id}",
        headers={**alice, "X-User-Id": str(bob_id)},
    )

    assert [c["id"] for c in response.json()] == [mine]
