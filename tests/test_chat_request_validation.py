"""C9.6: pre-registration question validation (pure; no database)."""

import pytest

from app.rag.chat_pipeline import _is_storable
from app.rag.chat_request_validation import (
    MAX_QUESTION_CHARS,
    QuestionProblem,
    QuestionValidationError,
    validate_question,
)


def problem(value):
    with pytest.raises(QuestionValidationError) as excinfo:
        validate_question(value)
    return excinfo.value.problem


class Text(str):
    pass


def test_the_limit_is_the_approved_2000_code_points():
    assert MAX_QUESTION_CHARS == 2000


@pytest.mark.parametrize(
    "question",
    [
        "What is a primary key?",
        "  padded question  ",  # returned exactly as supplied, never trimmed
        "a",
        "क्या यह काम करता है?",
        "a" * MAX_QUESTION_CHARS,
        "é" * MAX_QUESTION_CHARS,
        "😀" * MAX_QUESTION_CHARS,  # 2,000 code points, however many bytes or tokens
        "line one\nline two",
        "tab\tseparated",
    ],
)
def test_a_valid_question_is_returned_unchanged(question):
    result = validate_question(question)
    assert result is question


@pytest.mark.parametrize(
    "value", [None, 1, 1.5, b"bytes", ["a"], ("a",), {"a": 1}, Text("ok")]
)
def test_anything_but_an_exact_str_is_refused(value):
    assert problem(value) is QuestionProblem.NOT_A_STRING


@pytest.mark.parametrize("extra", [1, 2, 500])
def test_one_code_point_over_the_limit_is_refused(extra):
    assert problem("a" * (MAX_QUESTION_CHARS + extra)) is QuestionProblem.TOO_LONG


def test_the_limit_counts_code_points_not_bytes_or_graphemes():
    assert validate_question("😀" * MAX_QUESTION_CHARS)  # 8,000 UTF-8 bytes
    assert problem("😀" * (MAX_QUESTION_CHARS + 1)) is QuestionProblem.TOO_LONG
    # A combining sequence is several code points: 'e' + U+0301 counts as two.
    assert problem("é" * (MAX_QUESTION_CHARS // 2 + 1)) is QuestionProblem.TOO_LONG


@pytest.mark.parametrize(
    "question",
    ["", " ", "   ", "\t", "\n", "\r\n", " \t\n ", " ", " ", "　", " \n"],
)
def test_empty_and_whitespace_only_questions_are_refused(question):
    assert problem(question) is QuestionProblem.BLANK


@pytest.mark.parametrize("question", ["\x00", "a\x00b", "text\x00", "\x00 text"])
def test_a_nul_character_is_refused(question):
    assert problem(question) is QuestionProblem.CONTAINS_NUL


@pytest.mark.parametrize("question", ["\ud800", "a\udfffb", "text \udc80"])
def test_text_that_cannot_be_encoded_as_utf8_is_refused(question):
    assert problem(question) is QuestionProblem.NOT_ENCODABLE


def test_the_first_failing_rule_wins():
    assert problem("\x00" * (MAX_QUESTION_CHARS + 1)) is QuestionProblem.TOO_LONG
    assert problem(" " * (MAX_QUESTION_CHARS + 1)) is QuestionProblem.TOO_LONG
    assert problem("\x00") is QuestionProblem.CONTAINS_NUL
    assert problem(None) is QuestionProblem.NOT_A_STRING


@pytest.mark.parametrize(
    "value",
    [
        "secret-question-text\ud800",
        "\x00secret-question-text",
        "secret-question-text" * 200,
    ],
)
def test_the_error_never_contains_the_question(value):
    with pytest.raises(QuestionValidationError) as excinfo:
        validate_question(value)
    assert "secret" not in str(excinfo.value)
    assert "secret" not in repr(excinfo.value)


def test_every_problem_has_a_distinct_message():
    messages = {str(QuestionValidationError(p)) for p in QuestionProblem}
    assert len(messages) == len(QuestionProblem)


PARITY_CASES = [
    None,
    0,
    b"x",
    Text("x"),
    "",
    " ",
    "\t\n",
    " ",
    " ",
    "　",
    "\x00",
    "a\x00",
    "\ud800",
    "ok \udc80",
    "x",
    " x ",
    "क्या",
    "😀",
    "a\nb",
    "\u200b",  # zero-width space: str.strip() does not treat it as whitespace
    "\u200bx",
    "\x1f",
    "\x85",
    "﻿",
    "a" * 2000,
    "a" * 2001,
    "\x00" * 2001,
    " " * 2001,
]


@pytest.mark.parametrize(
    "value", PARITY_CASES, ids=[repr(v)[:24] for v in PARITY_CASES]
)
def test_content_rules_match_the_pipeline_exactly(value):
    """Accepted here  <=>  storable by the pipeline AND within the size limit.

    The size limit is the only extra rule; nothing accepted here can be refused on content
    grounds by the pipeline afterwards.
    """
    try:
        validate_question(value)
        accepted = True
    except QuestionValidationError:
        accepted = False
    within_limit = type(value) is str and len(value) <= MAX_QUESTION_CHARS
    assert accepted == (_is_storable(value) and within_limit)


def test_every_accepted_question_is_storable():
    for value in PARITY_CASES:
        try:
            validate_question(value)
        except QuestionValidationError:
            continue
        assert _is_storable(value)


def test_the_module_is_pure_and_imports_nothing_from_the_application():
    import ast
    import pathlib

    import app.rag.chat_request_validation as module

    tree = ast.parse(pathlib.Path(module.__file__).read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add((node.module or "").split(".")[0])
    assert imported <= {"__future__", "enum"}, imported
