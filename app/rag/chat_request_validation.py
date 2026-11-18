"""Pre-registration validation of a chat question (C9.6).

Pure and framework-free: no database, no settings, no HTTP, no provider, no tokenizer. The
future route (C10) calls ``validate_question`` BEFORE ``register_request`` so that a question
that can never be answered does not create a request row.

What is checked, in this order (the first failure wins):

    NOT_A_STRING   not an exact ``str`` (a subclass or any other type is refused)
    TOO_LONG       more than ``MAX_QUESTION_CHARS`` Unicode code points (``len(question)``)
    BLANK          empty, or only whitespace (``str.strip() == ""``, any Unicode whitespace)
    CONTAINS_NUL   contains U+0000, which PostgreSQL text cannot store
    NOT_ENCODABLE  cannot be encoded as UTF-8 (a lone surrogate)

The content rules (BLANK, CONTAINS_NUL, NOT_ENCODABLE and the type) are exactly the rules of the
pipeline's ``_is_storable``: whatever this function accepts is never refused on content grounds
later (tests/test_chat_request_validation.py pins the parity). Nothing is trimmed or changed: the
question is returned exactly as supplied, because the request hash covers it exactly as supplied.

``MAX_QUESTION_CHARS`` is a size limit applied before registration. It is NOT a guarantee that
the embedding model accepts the question: that limit is 512 model tokens (prefix and special
tokens included), depends on the script and the tokenizer, and stays enforced by the pipeline
(``EmbeddingInputTooLongError``), which remains the backstop.

Errors never contain the question.
"""

from __future__ import annotations

from enum import Enum

__all__ = [
    "MAX_QUESTION_CHARS",
    "QuestionProblem",
    "QuestionValidationError",
    "validate_question",
]

# Approved C9.6 decision: 2,000 Unicode code points, counted with len().
MAX_QUESTION_CHARS = 2000


class QuestionProblem(str, Enum):
    NOT_A_STRING = "not_a_string"
    TOO_LONG = "too_long"
    BLANK = "blank"
    CONTAINS_NUL = "contains_nul"
    NOT_ENCODABLE = "not_encodable"


_MESSAGES = {
    QuestionProblem.NOT_A_STRING: "question must be a string",
    QuestionProblem.TOO_LONG: f"question must be at most {MAX_QUESTION_CHARS} characters",
    QuestionProblem.BLANK: "question must not be empty or only whitespace",
    QuestionProblem.CONTAINS_NUL: "question must not contain a NUL character",
    QuestionProblem.NOT_ENCODABLE: "question must be valid Unicode text (encodable as UTF-8)",
}


class QuestionValidationError(ValueError):
    """The question cannot be answered. ``problem`` says why; the text is never included."""

    def __init__(self, problem: QuestionProblem) -> None:
        super().__init__(_MESSAGES[problem])
        self.problem = problem


def validate_question(question: object) -> str:
    """Return ``question`` unchanged if it may be registered, else raise QuestionValidationError."""
    if type(question) is not str:
        raise QuestionValidationError(QuestionProblem.NOT_A_STRING)
    if len(question) > MAX_QUESTION_CHARS:
        raise QuestionValidationError(QuestionProblem.TOO_LONG)
    if question.strip() == "":
        raise QuestionValidationError(QuestionProblem.BLANK)
    if "\x00" in question:
        raise QuestionValidationError(QuestionProblem.CONTAINS_NUL)
    try:
        question.encode("utf-8")
    except UnicodeEncodeError:
        raise QuestionValidationError(QuestionProblem.NOT_ENCODABLE) from None
    return question
