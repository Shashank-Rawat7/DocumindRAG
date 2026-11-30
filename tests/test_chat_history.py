"""R4 tests: the bounded, owner-scoped conversation history read.

The bounding tests are pure, but conftest's autouse fixtures still need a test database.
"""

from contextlib import contextmanager
from dataclasses import replace

import pytest
from sqlalchemy import event, text
from sqlalchemy.orm import Session

from app.core.database import engine
from app.models.conversation import Conversation
from app.models.message import Message
from app.models.user import User
from app.rag.chat_history import (
    HISTORY_MAX_TURNS,
    HISTORY_TOKEN_BUDGET,
    HistoryArgumentError,
    HistoryError,
    HistoryIntegrityError,
    HistoryTurn,
    bound_history,
    estimate_turn_tokens,
    load_recent_turns,
)
from app.rag.chat_prompt import estimate_tokens

INT32_MAX = 2_147_483_647
SECRET = "SENTINEL-private-message-text"


class IntSubclass(int):
    pass


class StrSubclass(str):
    pass


# ---------- helpers ----------


def make_user(db, email):
    user = User(email=email, hashed_password="not-a-real-hash")
    db.add(user)
    db.flush()
    user_id = user.id
    db.commit()
    return user_id


def make_conversation(db, owner_id):
    conversation = Conversation(owner_id=owner_id)
    db.add(conversation)
    db.flush()
    conversation_id = conversation.id
    db.commit()
    return conversation_id


def add_rows(db, conversation_id, rows, *, content="message"):
    """Insert ``(seq, role)`` rows as given, well-formed or not. Returns {seq: id}."""
    messages = [
        Message(
            conversation_id=conversation_id,
            seq=seq,
            role=role,
            content=f"{content} {conversation_id}/{seq}",
        )
        for seq, role in rows
    ]
    db.add_all(messages)
    db.flush()
    ids = {message.seq: message.id for message in messages}
    db.commit()
    return ids


def add_turns(db, conversation_id, count):
    rows = [
        (seq, "user" if seq % 2 else "assistant") for seq in range(1, 2 * count + 1)
    ]
    return add_rows(db, conversation_id, rows)


def turn(user_seq, user_content="question", assistant_content="answer"):
    return HistoryTurn(
        user_message_id=user_seq,
        assistant_message_id=user_seq + 1,
        user_seq=user_seq,
        user_content=user_content,
        assistant_content=assistant_content,
    )


@contextmanager
def recorded_sql():
    """Every statement, commit and rollback the application engine sees."""
    log = []

    def on_execute(conn, cursor, statement, parameters, context, executemany):
        log.append(statement)

    def on_commit(conn):
        log.append("COMMIT")

    def on_rollback(conn):
        log.append("ROLLBACK")

    listeners = (
        ("before_cursor_execute", on_execute),
        ("commit", on_commit),
        ("rollback", on_rollback),
    )
    for name, listener in listeners:
        event.listen(engine, name, listener)
    try:
        yield log
    finally:
        for name, listener in listeners:
            event.remove(engine, name, listener)


@pytest.fixture
def owner_id(db):
    return make_user(db, "owner@example.com")


@pytest.fixture
def other_id(db):
    return make_user(db, "other@example.com")


@pytest.fixture
def conversation_id(db, owner_id):
    return make_conversation(db, owner_id)


def load(db, owner_id, conversation_id, **kwargs):
    return load_recent_turns(
        db, owner_id=owner_id, conversation_id=conversation_id, **kwargs
    )


# ---------- constants ----------


def test_the_approved_limits():
    assert HISTORY_MAX_TURNS == 3
    assert HISTORY_TOKEN_BUDGET == 600


# ---------- ownership ----------


def test_a_foreign_conversation_and_a_missing_one_both_give_none(
    db, owner_id, other_id, conversation_id
):
    add_turns(db, conversation_id, 2)

    assert load(db, other_id, conversation_id) is None
    assert load(db, owner_id, conversation_id + 1000) is None


def test_a_foreign_empty_conversation_gives_none_not_empty(
    db, other_id, conversation_id
):
    assert load(db, other_id, conversation_id) is None


def test_an_owned_conversation_without_messages_gives_an_empty_tuple(
    db, owner_id, conversation_id
):
    assert load(db, owner_id, conversation_id) == ()


def test_a_foreign_malformed_conversation_gives_none_without_an_integrity_error(
    db, other_id, conversation_id
):
    add_rows(db, conversation_id, [(1, "assistant")])

    assert load(db, other_id, conversation_id) is None


# ---------- selection ----------


def test_a_turn_carries_both_messages(db, owner_id, conversation_id):
    ids = add_turns(db, conversation_id, 1)

    assert load(db, owner_id, conversation_id) == (
        HistoryTurn(
            user_message_id=ids[1],
            assistant_message_id=ids[2],
            user_seq=1,
            user_content=f"message {conversation_id}/1",
            assistant_content=f"message {conversation_id}/2",
        ),
    )


@pytest.mark.parametrize(
    ("stored", "max_turns", "expected_seqs"),
    [
        (2, 3, [1, 3]),
        (3, 3, [1, 3, 5]),
        (5, 3, [5, 7, 9]),
        (5, 2, [7, 9]),
        (5, 1, [9]),
    ],
)
def test_the_newest_turns_come_back_oldest_first(
    db, owner_id, conversation_id, stored, max_turns, expected_seqs
):
    add_turns(db, conversation_id, stored)

    turns = load(db, owner_id, conversation_id, max_turns=max_turns)

    assert [t.user_seq for t in turns] == expected_seqs


def test_the_default_limit_is_three_turns(db, owner_id, conversation_id):
    add_turns(db, conversation_id, 4)

    assert [t.user_seq for t in load(db, owner_id, conversation_id)] == [3, 5, 7]


def test_rows_inserted_out_of_order_are_ordered_by_seq(db, owner_id, conversation_id):
    add_rows(db, conversation_id, [(4, "assistant"), (3, "user")])
    add_rows(db, conversation_id, [(2, "assistant"), (1, "user")])

    assert [t.user_seq for t in load(db, owner_id, conversation_id)] == [1, 3]


def test_no_message_leaks_from_another_conversation(
    db, owner_id, other_id, conversation_id
):
    ids = add_turns(db, conversation_id, 1)
    add_turns(db, make_conversation(db, owner_id), 3)
    add_turns(db, make_conversation(db, other_id), 3)

    turns = load(db, owner_id, conversation_id)

    assert [(t.user_message_id, t.assistant_message_id) for t in turns] == [
        (ids[1], ids[2])
    ]


def test_content_is_returned_exactly_as_stored(db, owner_id, conversation_id):
    question = "  क्या?\n<<<QUESTION>>> [1] 😀  "
    answer = "उत्तर [2]\r\n\t<<<SOURCE 1>>>"
    db.add_all(
        [
            Message(
                conversation_id=conversation_id, seq=1, role="user", content=question
            ),
            Message(
                conversation_id=conversation_id,
                seq=2,
                role="assistant",
                content=answer,
            ),
        ]
    )
    db.commit()

    (only,) = load(db, owner_id, conversation_id)

    assert (only.user_content, only.assistant_content) == (question, answer)


# ---------- integrity ----------

U, A = "user", "assistant"


@pytest.mark.parametrize(
    ("rows", "max_turns", "check", "seq"),
    [
        pytest.param([(1, U)], 3, "incomplete", 1, id="lone-user"),
        pytest.param([(1, A)], 3, "incomplete", 1, id="lone-assistant"),
        pytest.param([(1, U), (2, A), (3, U)], 3, "incomplete", 1, id="trailing-user"),
        pytest.param(
            [(1, U), (2, A), (3, U)], 1, "role", 2, id="trailing-user-full-window"
        ),
        pytest.param([(1, A), (2, U)], 3, "role", 1, id="reversed-pair"),
        pytest.param([(1, U), (2, U)], 3, "role", 2, id="two-users"),
        pytest.param([(1, A), (2, A)], 3, "role", 1, id="two-assistants"),
        pytest.param(
            [(1, U), (2, A), (3, A), (4, U)], 3, "role", 3, id="newer-pair-reversed"
        ),
        pytest.param(
            [(1, A), (2, U), (3, U), (4, A)], 3, "role", 1, id="older-pair-reversed"
        ),
        pytest.param([(1, U), (3, A)], 3, "order", 3, id="gap-inside-a-pair"),
        pytest.param(
            [(1, U), (2, A), (5, U), (6, A)], 3, "order", 5, id="gap-between-pairs"
        ),
        pytest.param([(2, U), (3, A)], 3, "order", 2, id="starts-even"),
        pytest.param([(4, U), (5, A)], 1, "order", 4, id="full-window-starts-even"),
        pytest.param([(3, U), (4, A)], 3, "order", 3, id="first-turn-missing"),
    ],
)
def test_malformed_history_raises_and_returns_nothing(
    db, owner_id, conversation_id, rows, max_turns, check, seq
):
    add_rows(db, conversation_id, rows)

    with pytest.raises(HistoryIntegrityError) as excinfo:
        load(db, owner_id, conversation_id, max_turns=max_turns)

    error = excinfo.value
    assert (error.conversation_id, error.check, error.seq) == (
        conversation_id,
        check,
        seq,
    )


def test_damage_older_than_the_fetched_window_is_not_detected(
    db, owner_id, conversation_id
):
    add_rows(db, conversation_id, [(1, A), (2, A), (3, U), (4, A)])

    turns = load(db, owner_id, conversation_id, max_turns=1)

    assert [t.user_seq for t in turns] == [3]


@pytest.mark.parametrize(
    "rows",
    [
        pytest.param([(1, U), (2, A), (3, U)], id="incomplete"),
        pytest.param([(1, A), (2, U)], id="role"),
        pytest.param([(1, U), (3, A)], id="order"),
    ],
)
def test_an_integrity_error_never_carries_message_text(
    db, owner_id, conversation_id, rows
):
    add_rows(db, conversation_id, rows, content=SECRET)

    with pytest.raises(HistoryError) as excinfo:
        load(db, owner_id, conversation_id)

    error = excinfo.value
    rendered = " ".join([str(error), repr(error), repr(error.args), repr(vars(error))])
    assert SECRET not in rendered
    assert error.__cause__ is None
    assert error.__context__ is None


def test_a_turn_repr_never_shows_message_text():
    shown = repr(turn(1, SECRET + "-q", SECRET + "-a"))

    assert SECRET not in shown
    assert "user_seq=1" in shown


# ---------- loader arguments ----------

NOT_PLAIN_INTS = [True, False, 1.0, "1", None, IntSubclass(1)]


@pytest.mark.parametrize("name", ["owner_id", "conversation_id", "max_turns"])
@pytest.mark.parametrize("bad", NOT_PLAIN_INTS, ids=repr)
def test_the_loader_rejects_anything_but_a_plain_int_without_a_query(db, name, bad):
    arguments = {"owner_id": 1, "conversation_id": 1, "max_turns": 1, name: bad}

    with recorded_sql() as log, pytest.raises(HistoryArgumentError, match=name):
        load_recent_turns(db, **arguments)

    assert log == []


@pytest.mark.parametrize("bad", [0, -1, HISTORY_MAX_TURNS + 1, 2**70])
def test_max_turns_outside_its_range_is_rejected_without_a_query(db, bad):
    with recorded_sql() as log, pytest.raises(HistoryArgumentError, match="max_turns"):
        load(db, 1, 1, max_turns=bad)

    assert log == []


def test_an_argument_error_never_echoes_the_value(db):
    with pytest.raises(HistoryArgumentError) as excinfo:
        load(db, 1, SECRET)

    assert SECRET not in str(excinfo.value)


@pytest.mark.parametrize("name", ["owner_id", "conversation_id"])
@pytest.mark.parametrize("impossible", [0, -1, INT32_MAX + 1, 2**70])
def test_an_impossible_id_gives_none_without_a_query(db, name, impossible):
    arguments = {"owner_id": 1, "conversation_id": 1, name: impossible}

    with recorded_sql() as log:
        assert load_recent_turns(db, **arguments) is None

    assert log == []


def test_the_largest_representable_ids_are_queried(db):
    with recorded_sql() as log:
        assert load(db, INT32_MAX, INT32_MAX) is None

    assert len(log) == 1


# ---------- one read-only statement ----------


@pytest.mark.parametrize("case", ["turns", "empty", "foreign", "missing", "malformed"])
def test_the_read_is_exactly_one_owner_scoped_select(
    db, owner_id, other_id, conversation_id, case
):
    if case in ("turns", "foreign"):
        add_turns(db, conversation_id, 4)
    if case == "malformed":
        add_rows(db, conversation_id, [(1, U)])
    reader = other_id if case == "foreign" else owner_id
    target = conversation_id + 1000 if case == "missing" else conversation_id

    with db.begin():
        db.connection()  # connect first, so only the read itself is recorded
        with recorded_sql() as log:
            if case == "malformed":
                with pytest.raises(HistoryIntegrityError):
                    load(db, reader, target)
            else:
                load(db, reader, target)
        recorded = list(log)

    assert len(recorded) == 1
    sql = " ".join(recorded[0].upper().split())
    assert sql.startswith("SELECT ")
    assert "LEFT OUTER JOIN MESSAGES" in sql
    where = sql.split(" WHERE ", 1)[1]
    assert "CONVERSATIONS.OWNER_ID =" in where
    assert "CONVERSATIONS.ID =" in where
    assert " FOR UPDATE" not in sql
    assert " FOR SHARE" not in sql


def test_the_callers_transaction_is_left_open_and_untouched(
    db, owner_id, conversation_id
):
    add_turns(db, conversation_id, 1)

    with db.begin() as transaction:
        db.connection()
        with recorded_sql() as log:
            load(db, owner_id, conversation_id)
        assert db.get_transaction() is transaction
        assert transaction.is_active
        assert "COMMIT" not in log
        assert "ROLLBACK" not in log


def test_without_a_transaction_the_session_autobegins_and_nothing_is_committed(
    db, owner_id, conversation_id
):
    assert not db.in_transaction()

    with recorded_sql() as log:
        load(db, owner_id, conversation_id)
        assert db.in_transaction()

    assert "COMMIT" not in log
    assert "ROLLBACK" not in log


def test_pending_changes_are_not_flushed_even_on_an_autoflushing_session(
    db, owner_id, conversation_id
):
    add_turns(db, conversation_id, 1)

    with Session(bind=engine, autoflush=True) as session:
        pending = Message(
            conversation_id=conversation_id, seq=3, role="user", content="pending"
        )
        session.add(pending)
        with recorded_sql() as log:
            turns = load(session, owner_id, conversation_id)

        assert pending in session.new
        assert [t.user_seq for t in turns] == [1]
        assert [s for s in log if s.lstrip().upper().startswith("INSERT")] == []
        session.rollback()


def test_the_read_takes_no_row_lock(db, owner_id, conversation_id):
    add_turns(db, conversation_id, 1)

    with db.begin():
        load(db, owner_id, conversation_id)
        # While the reader's transaction is open, another one can lock every row at once.
        with engine.connect() as other, other.begin():
            for statement in (
                "SELECT id FROM conversations WHERE id = :c FOR UPDATE NOWAIT",
                "SELECT id FROM messages WHERE conversation_id = :c FOR UPDATE NOWAIT",
            ):
                assert other.execute(text(statement), {"c": conversation_id}).all()


# ---------- token accounting ----------


def test_a_turn_costs_both_messages_estimated_separately():
    one = turn(1, "a", "a")

    assert estimate_turn_tokens(one) == 2 * estimate_tokens("a") == 2
    assert estimate_tokens("aa") == 1  # joining the texts would count less


# One Devanagari character weighs 1 token and the estimator adds 10% and rounds up, per
# message: 272 characters cost 300 and 273 cost 301.
AT_BUDGET = turn(1, "क" * 272, "क" * 272)
ONE_OVER = turn(1, "क" * 272, "क" * 273)
ONE_OVER_AT_THREE = turn(3, "क" * 272, "क" * 273)


def test_the_default_budget_is_inclusive_at_600():
    assert estimate_turn_tokens(AT_BUDGET) == 600
    assert bound_history((AT_BUDGET,)) == (AT_BUDGET,)


def test_one_estimated_token_over_the_default_budget_is_excluded():
    assert estimate_turn_tokens(ONE_OVER) == 601
    assert bound_history((ONE_OVER,)) == ()


# ---------- bounding ----------


def test_the_budget_applies_to_the_total_of_the_kept_turns():
    turns = (turn(1), turn(3), turn(5))
    cost = estimate_turn_tokens(turns[0])

    assert bound_history(turns, token_budget=3 * cost) == turns
    assert bound_history(turns, token_budget=3 * cost - 1) == turns[1:]
    assert bound_history(turns, token_budget=cost) == turns[2:]
    assert bound_history(turns, token_budget=cost - 1) == ()


def test_the_first_turn_that_does_not_fit_ends_the_selection():
    small_old = turn(1, "a", "a")
    large = turn(3, "a" * 600, "a" * 600)
    small_new = turn(5, "a", "a")

    assert bound_history((small_old, large, small_new), token_budget=100) == (
        small_new,
    )


def test_an_oversized_newest_turn_gives_nothing_even_if_older_turns_fit():
    assert bound_history((turn(1, "a", "a"), ONE_OVER_AT_THREE)) == ()


def test_no_turns_give_an_empty_tuple():
    assert bound_history(()) == ()
    assert bound_history([]) == ()


def test_a_list_is_accepted_left_unchanged_and_returned_as_a_tuple():
    turns = [turn(1), turn(3)]
    before = list(turns)

    kept = bound_history(turns)

    assert type(kept) is tuple
    assert turns == before
    assert all(a is b for a, b in zip(kept, before, strict=True))


# ---------- bounding arguments ----------


@pytest.mark.parametrize(
    "bad",
    [*NOT_PLAIN_INTS, 0, -1, HISTORY_TOKEN_BUDGET + 1, 600.0],
    ids=repr,
)
def test_an_invalid_token_budget_is_rejected(bad):
    with pytest.raises(HistoryArgumentError, match="token_budget"):
        bound_history((), token_budget=bad)


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param(None, id="none"),
        pytest.param("turns", id="str"),
        pytest.param({turn(1)}, id="set"),
        pytest.param(iter(()), id="iterator"),
        pytest.param([object()], id="not-a-turn"),
        pytest.param([turn(1), None], id="none-item"),
        pytest.param([HistoryTurn(1, 2, True, "q", "a")], id="bool-seq"),
        pytest.param([turn(3), turn(1)], id="newest-first"),
        pytest.param([turn(1), turn(1)], id="repeated-seq"),
    ],
)
def test_invalid_turns_are_rejected(bad):
    with pytest.raises(HistoryArgumentError, match="turns"):
        bound_history(bad)


def test_every_item_is_checked_even_past_the_point_where_the_budget_stops():
    with pytest.raises(HistoryArgumentError, match="turns"):
        bound_history([object(), ONE_OVER_AT_THREE])


# ---------- turn content ----------

CONTENT_FIELDS = ["user_content", "assistant_content"]
NOT_PLAIN_STRS = [
    pytest.param(None, id="none"),
    pytest.param(1, id="int"),
    pytest.param(SECRET.encode(), id="bytes"),
    pytest.param([SECRET], id="list"),
    pytest.param(StrSubclass(SECRET), id="str-subclass"),
]


def assert_content_rejected(call, message):
    with pytest.raises(HistoryArgumentError) as excinfo:
        call()

    assert str(excinfo.value) == message
    assert excinfo.value.__cause__ is None
    assert excinfo.value.__context__ is None


@pytest.mark.parametrize("attribute", CONTENT_FIELDS)
@pytest.mark.parametrize("bad", NOT_PLAIN_STRS)
def test_estimating_a_turn_with_invalid_content_is_an_argument_error(attribute, bad):
    broken = replace(turn(1), **{attribute: bad})

    assert_content_rejected(
        lambda: estimate_turn_tokens(broken), f"turn.{attribute} must be a str"
    )


@pytest.mark.parametrize("attribute", CONTENT_FIELDS)
@pytest.mark.parametrize("bad", NOT_PLAIN_STRS)
def test_bounding_a_turn_with_invalid_content_is_an_argument_error(attribute, bad):
    broken = replace(turn(1), **{attribute: bad})

    assert_content_rejected(
        lambda: bound_history((broken,)), f"turns item.{attribute} must be a str"
    )


@pytest.mark.parametrize("attribute", CONTENT_FIELDS)
def test_invalid_content_is_rejected_even_past_the_budget_stop(attribute):
    broken = replace(turn(1), **{attribute: None})

    assert_content_rejected(
        lambda: bound_history((broken, ONE_OVER_AT_THREE)),
        f"turns item.{attribute} must be a str",
    )


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param(None, id="none"),
        pytest.param(SECRET, id="str"),
        pytest.param(object(), id="object"),
    ],
)
def test_estimating_something_that_is_not_a_turn_is_an_argument_error(bad):
    assert_content_rejected(
        lambda: estimate_turn_tokens(bad), "turn must be a HistoryTurn"
    )
