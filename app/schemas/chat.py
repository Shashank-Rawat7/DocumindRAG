"""Response bodies of POST /api/v1/ask (C10.4).

Two successes share HTTP 200 and are told apart by ``status``:

* ``answered``: the user question and the assistant answer, exactly as persisted, each as the
  existing ``MessageResponse`` (so the citations are the C10.1 representation and every
  ``ordinal`` can be sent to the C10.2a span endpoint with the ids given here).
* ``no_answer``: the request finished but nothing relevant was found, so no message exists.
  ``conversation_id`` is the caller's existing conversation, or None for a new one (a
  conversation is created only together with a published answer). ``detail`` is the fixed
  public text of the C10.3 mapping.

``replayed`` is True when the response comes from a request that had already finished under
the same Idempotency-Key, and False when this call produced the result.

Errors are not modelled here: they are ``HTTPException`` bodies, ``{"detail": "<fixed text>"}``.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, Field

from app.schemas.conversation import MessageResponse


class AskAnsweredResponse(BaseModel):
    status: Literal["answered"]
    replayed: bool
    conversation_id: int
    user_message: MessageResponse
    assistant_message: MessageResponse


class AskNoAnswerResponse(BaseModel):
    status: Literal["no_answer"]
    replayed: bool
    conversation_id: int | None
    detail: str


AskResponse = Annotated[
    AskAnsweredResponse | AskNoAnswerResponse, Field(discriminator="status")
]
