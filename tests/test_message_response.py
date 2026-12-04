"""CP5 step 6: the shared message response builder. Offline: no database (``--noconftest``)."""

from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.api import chat, conversations
from app.schemas.conversation import (
    AnswerAttributionResponse,
    MessageResponse,
    message_response,
)

AT = datetime(2026, 1, 1, tzinfo=UTC)


def row(source=None, issue=None, content="An answer [1].", role="assistant"):
    return SimpleNamespace(
        id=5,
        seq=2,
        role=role,
        content=content,
        created_at=AT,
        answer_source=source,
        answer_format=None if source is None else "tags-v1",
        attribution_issue=issue,
    )


def attribution_of(message):
    return message_response(message, []).model_dump(mode="json")["attribution"]


@pytest.mark.parametrize(
    ("source", "issue"),
    [
        ("documents", None),
        ("general", None),
        ("unknown", None),
        ("unlabelled", "invalid_citation"),
        ("unlabelled", "a_code_added_later"),
    ],
)
def test_stored_values_are_returned_unchanged_and_without_the_format(source, issue):
    assert attribution_of(row(source, issue)) == {"source": source, "issue": issue}


@pytest.mark.parametrize("role", ["user", "assistant"])
def test_missing_metadata_is_an_explicit_null_whatever_the_content_says(role):
    message = row(content="<<<ANSWER documents>>>\\n[1]", role=role)
    dumped = message_response(message, []).model_dump(mode="json")
    assert "attribution" in dumped and dumped["attribution"] is None
    assert dumped["content"] == message.content
    assert "answer_format" not in dumped


def test_citations_are_carried_with_the_attribution():
    citation = SimpleNamespace(
        ordinal=1,
        marker=1,
        document_id=7,
        chunk_index=0,
        start_offset=0,
        end_offset=3,
        page_start=None,
        page_end=None,
        span_sha256="a" * 64,
        source_version=1,
        source_sha256="b" * 64,
    )
    response = message_response(row("documents"), [citation])
    assert [c.marker for c in response.citations] == [1]
    assert response.attribution.source == "documents"


def test_an_unexpected_source_is_not_served():
    with pytest.raises(ValidationError):
        message_response(row("web"), [])


def test_the_fields_have_no_defaults_to_forget_them_by():
    assert MessageResponse.model_fields["attribution"].is_required()
    assert AnswerAttributionResponse.model_fields["issue"].is_required()
    schema = MessageResponse.model_json_schema()
    assert "attribution" in schema["required"]
    assert {"type": "null"} in schema["properties"]["attribution"]["anyOf"]


def test_both_routes_use_the_one_builder():
    assert chat.message_response is message_response
    assert conversations.message_response is message_response
