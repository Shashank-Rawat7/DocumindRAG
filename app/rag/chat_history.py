"""Bounded, owner-scoped read of a conversation's recent history (R4).

Only the contextualization step (``chat_contextualization_step``) reads it. It is not used by the
chat pipeline or the answer prompt.

``load_recent_turns`` reads the newest complete user/assistant turns of one conversation with a
single SELECT, filtered on the conversation's owner. ``bound_history`` then trims those turns to
an estimated token budget. The two are separate so that every fetched turn is validated before
any of them can be dropped for size.

Transactions
------------
The read never begins, commits, rolls back, flushes or locks. SQLAlchemy still autobegins a
transaction when a session has none, so a caller should wrap the call in ``with db.begin():``
and leave that block before any slow work such as a provider call.

Token accounting
----------------
A turn costs ``estimate_tokens(user_content) + estimate_tokens(assistant_content)``. Only the
message text is counted: no separators, role labels or per-message overhead, so a consumer must
budget its own formatting. ``estimate_tokens`` is a heuristic, not a tokenizer, so the budget is
a limit in estimator units and not a provider token limit.

Integrity
---------
Messages are written as pairs: a user message at an odd ``seq`` followed by the assistant
message at the next one, with no gaps. The fetched window must have exactly that shape,
otherwise ``HistoryIntegrityError`` is raised and no turn is returned. Messages older than the
window are not read and therefore not checked.

Content is returned exactly as stored. It is untrusted text: whoever places it in a prompt must
neutralize it there.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.conversation import Conversation
from app.models.message import Message
from app.rag.chat_prompt import estimate_tokens

HISTORY_MAX_TURNS = 3
HISTORY_TOKEN_BUDGET = 600  # provisional, in estimator units; not a measured optimum

_INT32_MAX = 2_147_483_647  # the integer columns' range; a larger id cannot exist
_ROLES = ("user", "assistant")


@dataclass(frozen=True, slots=True)
class HistoryTurn:
    """One answered question. Message text is left out of ``repr`` so it is not logged."""

    user_message_id: int
    assistant_message_id: int
    user_seq: int
    user_content: str = field(repr=False)
    assistant_content: str = field(repr=False)


class HistoryError(Exception):
    """Base class for history failures. Messages never contain message text."""


class HistoryArgumentError(HistoryError):
    """The caller's arguments are invalid. The message names the argument only."""


class HistoryIntegrityError(HistoryError):
    """The stored messages are not well-formed turns.

    ``check`` is ``incomplete`` (odd number of messages), ``role`` (not user then assistant)
    or ``order`` (``seq`` not as written). ``seq`` is the first offending message's, or for
    ``incomplete`` the oldest fetched one.
    """

    def __init__(self, conversation_id: int, check: str, seq: int) -> None:
        self.conversation_id = conversation_id
        self.check = check
        self.seq = seq
        super().__init__(
            f"malformed history: conversation_id={conversation_id} "
            f"check={check} seq={seq}"
        )


def _require_int(value: object, name: str) -> None:
    # type() rather than isinstance(): bool is a subclass of int.
    if type(value) is not int:
        raise HistoryArgumentError(f"{name} must be an int")


def _require_limit(value: object, name: str, maximum: int) -> None:
    _require_int(value, name)
    if not 1 <= value <= maximum:
        raise HistoryArgumentError(f"{name} must be between 1 and {maximum}")


def _require_turn_content(turn: object, name: str) -> None:
    """``turn`` must be a HistoryTurn whose two texts are what the estimator accepts."""
    if type(turn) is not HistoryTurn:
        raise HistoryArgumentError(f"{name} must be a HistoryTurn")
    for attribute in ("user_content", "assistant_content"):
        if type(getattr(turn, attribute)) is not str:
            raise HistoryArgumentError(f"{name}.{attribute} must be a str")


def load_recent_turns(
    db: Session,
    *,
    owner_id: int,
    conversation_id: int,
    max_turns: int = HISTORY_MAX_TURNS,
) -> tuple[HistoryTurn, ...] | None:
    """The conversation's newest ``max_turns`` turns, oldest first.

    None means the conversation does not exist or is not the owner's; the two are not
    distinguished. An owned conversation without messages gives ``()``. An id that the integer
    columns cannot hold gives None without a query.
    """
    _require_int(owner_id, "owner_id")
    _require_int(conversation_id, "conversation_id")
    _require_limit(max_turns, "max_turns", HISTORY_MAX_TURNS)
    if not (1 <= owner_id <= _INT32_MAX and 1 <= conversation_id <= _INT32_MAX):
        return None

    window = 2 * max_turns
    # The outer join keeps one row (with NULL message columns) for an owned, empty
    # conversation, so one statement separates "empty" from "not yours".
    statement = (
        select(Message.id, Message.seq, Message.role, Message.content)
        .select_from(Conversation)
        .outerjoin(Message, Message.conversation_id == Conversation.id)
        .where(Conversation.id == conversation_id, Conversation.owner_id == owner_id)
        .order_by(Message.seq.desc())
        .limit(window)
    )
    with db.no_autoflush:
        rows = db.execute(statement).all()

    if not rows:
        return None
    if rows[0].id is None:
        return ()
    return _to_turns(conversation_id, rows[::-1], window)


def _to_turns(
    conversation_id: int, rows: Sequence, window: int
) -> tuple[HistoryTurn, ...]:
    """Validate the whole window (``rows`` oldest first), then pair it up."""
    first_seq = rows[0].seq
    if len(rows) % 2:
        raise HistoryIntegrityError(conversation_id, "incomplete", first_seq)
    for index, row in enumerate(rows):
        if row.role != _ROLES[index % 2]:
            raise HistoryIntegrityError(conversation_id, "role", row.seq)
    # A turn starts on an odd seq, and a window that is not full holds the whole
    # conversation, so it must start at 1.
    if first_seq % 2 == 0 or (len(rows) < window and first_seq != 1):
        raise HistoryIntegrityError(conversation_id, "order", first_seq)
    for index, row in enumerate(rows):
        if row.seq != first_seq + index:
            raise HistoryIntegrityError(conversation_id, "order", row.seq)
    return tuple(
        HistoryTurn(
            user_message_id=user.id,
            assistant_message_id=assistant.id,
            user_seq=user.seq,
            user_content=user.content,
            assistant_content=assistant.content,
        )
        for user, assistant in zip(rows[::2], rows[1::2], strict=True)
    )


def estimate_turn_tokens(turn: HistoryTurn) -> int:
    """Estimated tokens of both messages' text, each rounded up separately."""
    _require_turn_content(turn, "turn")
    return estimate_tokens(turn.user_content) + estimate_tokens(turn.assistant_content)


def bound_history(
    turns: tuple[HistoryTurn, ...] | list[HistoryTurn],
    *,
    token_budget: int = HISTORY_TOKEN_BUDGET,
) -> tuple[HistoryTurn, ...]:
    """The longest run of newest turns whose estimated total is within ``token_budget``.

    ``turns`` must be oldest first, and so is the result. Turns are kept whole. The first one
    that does not fit ends the selection, so no older turn is taken past a gap; if the newest
    turn alone is too large the result is ``()``.
    """
    _require_limit(token_budget, "token_budget", HISTORY_TOKEN_BUDGET)
    if type(turns) not in (tuple, list):
        raise HistoryArgumentError("turns must be a tuple or a list")
    previous_seq = None
    for turn in turns:
        _require_turn_content(turn, "turns item")
        if type(turn.user_seq) is not int:
            raise HistoryArgumentError("turns item.user_seq must be an int")
        if previous_seq is not None and turn.user_seq <= previous_seq:
            raise HistoryArgumentError("turns must have strictly increasing user_seq")
        previous_seq = turn.user_seq

    used = 0
    start = len(turns)
    while start > 0:
        used += estimate_turn_tokens(turns[start - 1])
        if used > token_budget:
            break
        start -= 1
    return tuple(turns[start:])
