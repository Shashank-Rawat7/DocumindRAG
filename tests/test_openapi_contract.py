"""The published OpenAPI schema (M1.3) and the runtime it describes.

Two kinds of test:

* schema tests pin what ``/openapi.json`` says: the required ``Idempotency-Key`` and its bounds,
  the question limit, the "list or string" 422, the documented error statuses of every route,
  the SlowAPI 429 body, the download media types and the security declarations;
* runtime tests show the documentation changed nothing: the missing-key and question errors are
  still the same 422 string bodies, 401/404/429 bodies are unchanged, and the statuses the
  routes really return are among the documented ones.
"""

import re

import pytest

from app.core.rate_limit import limiter
from app.main import app
from app.rag.chat_idempotency import IdempotencyKeyError, validate_idempotency_key
from app.rag.chat_request_validation import MAX_QUESTION_CHARS
from tests.document_factory import insert_document

P = "/api/v1"
ASK = f"{P}/ask"
SPAN = f"{P}/conversations/{{conversation_id}}/messages/{{message_id}}/citations/{{ordinal}}/span"
DOWNLOAD = f"{P}/documents/{{document_id}}/download"
INDEXING = f"{P}/documents/{{document_id}}/indexing"

# (method, path) -> the exact set of documented status codes.
DOCUMENTED = {
    ("GET", f"{P}/health"): {"200"},
    ("POST", f"{P}/auth/register"): {"201", "400", "422", "429"},
    ("POST", f"{P}/auth/login"): {"200", "401", "422", "429"},
    ("DELETE", f"{P}/auth/me"): {"204", "401"},
    ("GET", f"{P}/documents"): {"200", "401", "422"},
    ("POST", f"{P}/documents/upload"): {
        "201",
        "401",
        "413",
        "415",
        "422",
        "429",
        "500",
    },
    ("GET", DOWNLOAD): {"200", "401", "404", "422"},
    ("GET", f"{P}/documents/{{document_id}}"): {"200", "401", "404", "422"},
    ("PATCH", f"{P}/documents/{{document_id}}"): {"200", "401", "404", "422"},
    ("DELETE", f"{P}/documents/{{document_id}}"): {"204", "401", "404", "422"},
    ("GET", INDEXING): {"200", "401", "404", "422"},
    ("POST", INDEXING): {"200", "202", "401", "404", "409", "422", "429", "500"},
    ("GET", f"{P}/conversations"): {"200", "401", "422"},
    ("GET", f"{P}/conversations/{{conversation_id}}"): {"200", "401", "404", "422"},
    ("DELETE", f"{P}/conversations/{{conversation_id}}"): {"204", "401", "404", "422"},
    ("GET", f"{P}/conversations/{{conversation_id}}/messages"): {
        "200",
        "401",
        "404",
        "422",
    },
    ("GET", SPAN): {"200", "401", "404", "409", "410", "422", "429", "500"},
    ("POST", "/api/v1/ask"): {
        "200",
        "401",
        "404",
        "409",
        "422",
        "429",
        "500",
        "502",
        "503",
        "504",
    },
}
UNPROTECTED = {
    ("GET", f"{P}/health"),
    ("POST", f"{P}/auth/register"),
    ("POST", f"{P}/auth/login"),
}
RATE_LIMITED = {
    ("POST", f"{P}/auth/register"),
    ("POST", f"{P}/auth/login"),
    ("POST", f"{P}/documents/upload"),
    ("POST", INDEXING),
    ("GET", SPAN),
    ("POST", ASK),
}
ROUTES = sorted(DOCUMENTED)


@pytest.fixture(scope="module")
def schema():
    return app.openapi()


def operation(schema, method, path):
    return schema["paths"][path][method.lower()]


def ref_name(response):
    content = response["content"]["application/json"]["schema"]
    return content["$ref"].rsplit("/", 1)[-1]


# ---------------------------------------------------------------- generation


def test_openapi_json_is_the_one_cached_corrected_schema(client, schema):
    assert app.openapi() is schema
    assert client.get("/openapi.json").json() == schema


def test_every_registered_api_route_is_covered_by_this_file(schema):
    published = {
        (method.upper(), path)
        for path, ops in schema["paths"].items()
        for method in ops
    }
    assert published == set(DOCUMENTED)


# ---------------------------------------------------------------- Idempotency-Key and question


def test_the_idempotency_key_is_a_required_bounded_header(schema):
    parameters = operation(schema, "POST", ASK)["parameters"]
    assert [(p["name"], p["in"]) for p in parameters] == [("Idempotency-Key", "header")]
    key = parameters[0]
    assert key["required"] is True
    assert key["schema"]["type"] == "string"
    assert key["schema"]["minLength"] == 1
    assert key["schema"]["maxLength"] == 128
    assert key["schema"]["pattern"] == "^[A-Za-z0-9._:-]+$"
    assert "anyOf" not in key["schema"]  # no longer nullable


@pytest.mark.parametrize(
    "key",
    [
        "a",
        "k-1",
        "A.b_c:d-e",
        "x" * 128,
        "",
        "x" * 129,
        " a",
        "a\n",
        "a b",
        "é",
        "a/b",
        "a,b",
    ],
)
def test_the_published_key_bounds_agree_with_the_runtime_validator(schema, key):
    published = operation(schema, "POST", ASK)["parameters"][0]["schema"]
    pattern = published["pattern"]
    assert pattern.startswith("^") and pattern.endswith("$")
    by_schema = (
        published["minLength"] <= len(key) <= published["maxLength"]
        and re.fullmatch(pattern[1:-1], key) is not None
    )
    try:
        validate_idempotency_key(key)
        by_runtime = True
    except IdempotencyKeyError:
        by_runtime = False
    assert by_schema is by_runtime


def test_the_question_is_published_with_the_runtime_length_limit(schema):
    request = schema["components"]["schemas"]["AskRequest"]
    assert request["properties"]["question"]["type"] == "string"
    assert request["properties"]["question"]["maxLength"] == MAX_QUESTION_CHARS == 2000
    # nothing else about the body changed
    assert request["required"] == ["question"]
    assert request["additionalProperties"] is False
    assert set(request["properties"]) == {"question", "conversation_id"}


# ---------------------------------------------------------------- 422


def test_422_is_a_list_of_validation_errors_or_a_string(schema):
    detail = schema["components"]["schemas"]["HTTPValidationError"]["properties"][
        "detail"
    ]
    assert detail["anyOf"] == [
        {"type": "array", "items": {"$ref": "#/components/schemas/ValidationError"}},
        {"type": "string"},
    ]
    assert "ValidationError" in schema["components"]["schemas"]


def test_every_422_points_at_that_schema(schema):
    for (method, path), statuses in DOCUMENTED.items():
        if "422" in statuses:
            response = operation(schema, method, path)["responses"]["422"]
            assert ref_name(response) == "HTTPValidationError", (method, path)


# ---------------------------------------------------------------- statuses per route


@pytest.mark.parametrize(("method", "path"), ROUTES)
def test_each_route_documents_exactly_its_statuses(schema, method, path):
    assert (
        set(operation(schema, method, path)["responses"]) == DOCUMENTED[(method, path)]
    )


@pytest.mark.parametrize(("method", "path"), ROUTES)
def test_error_bodies_use_the_declared_models(schema, method, path):
    for status, response in operation(schema, method, path)["responses"].items():
        if status in {
            "401",
            "404",
            "409",
            "410",
            "413",
            "415",
            "400",
            "500",
            "502",
            "503",
            "504",
        }:
            assert ref_name(response) == "ErrorDetail", (method, path, status)
        if status == "429":
            expected = "AskRateLimitedResponse" if path == ASK else "RateLimitError"
            assert ref_name(response) == expected, (method, path)


def test_document_response_publishes_a_required_boolean_searchable_flag(schema):
    model = schema["components"]["schemas"]["DocumentResponse"]

    assert model["properties"]["searchable"]["type"] == "boolean"
    assert "searchable" in model["required"]
    description = " ".join(model["properties"]["searchable"]["description"].split())
    assert "readiness signal, not a guarantee of retrieval availability" in description
    assert (
        "false while re-indexing is queued, running, or failed" in description
    )
    assert "previously published chunks may still be searchable" in description
    assert "Chunking-version compatibility is not checked" in description
    # additive change: every earlier field is still there and keeps its requiredness
    assert {
        "id",
        "filename",
        "description",
        "content_type",
        "size_bytes",
        "processing_status",
        "processing_error",
        "created_at",
    } <= set(model["properties"])
    assert "searchable" not in schema["components"]["schemas"]["DocumentUpdate"][
        "properties"
    ]


def test_success_responses_still_point_at_their_models(schema):
    expected = {
        ("POST", f"{P}/documents/upload", "201"): "DocumentResponse",
        ("GET", f"{P}/documents/{{document_id}}", "200"): "DocumentResponse",
        ("PATCH", f"{P}/documents/{{document_id}}", "200"): "DocumentResponse",
        ("GET", INDEXING, "200"): "IndexingStatusResponse",
        ("POST", INDEXING, "202"): "IndexingRequestResponse",
        ("POST", INDEXING, "200"): "IndexingRequestResponse",
        ("POST", f"{P}/auth/login", "200"): "Token",
        ("POST", f"{P}/auth/register", "201"): "UserResponse",
        (
            "GET",
            f"{P}/conversations/{{conversation_id}}",
            "200",
        ): "ConversationResponse",
        ("GET", SPAN, "200"): "CitationSpanResponse",
    }
    for (method, path, status), name in expected.items():
        assert ref_name(operation(schema, method, path)["responses"][status]) == name
    ok = operation(schema, "POST", ASK)["responses"]["200"]["content"][
        "application/json"
    ]["schema"]
    assert {r["$ref"].rsplit("/", 1)[-1] for r in ok["oneOf"]} == {
        "AskAnsweredResponse",
        "AskNoAnswerResponse",
    }
    assert ok["discriminator"]["propertyName"] == "status"
    for status in ("204",):
        assert (
            "content"
            not in operation(schema, "DELETE", f"{P}/auth/me")["responses"][status]
        )


def test_the_citation_span_documents_its_source_states(schema):
    responses = operation(schema, "GET", SPAN)["responses"]
    assert {"404", "409", "410", "500"} <= set(responses)
    assert "source_unavailable" in responses["409"]["description"]
    assert "source_changed" in responses["409"]["description"]
    assert "document_unavailable" in responses["410"]["description"]
    assert "citation_integrity_error" in responses["500"]["description"]


def test_the_upload_documents_its_limits(schema):
    responses = operation(schema, "POST", f"{P}/documents/upload")["responses"]
    assert {"413", "415", "429", "500"} <= set(responses)
    assert "File too large" in responses["413"]["description"]
    assert "Unsupported file type" in responses["415"]["description"]


def test_the_manual_indexing_request_documents_200_and_202(schema):
    responses = operation(schema, "POST", INDEXING)["responses"]
    assert (
        ref_name(responses["200"])
        == ref_name(responses["202"])
        == "IndexingRequestResponse"
    )
    assert "already_indexed" in responses["200"]["description"]
    assert "queued" in responses["202"]["description"]


def test_the_ask_conflicts_and_failures_are_described_by_their_texts(schema):
    responses = operation(schema, "POST", ASK)["responses"]
    assert "different request" in responses["409"]["description"]
    assert "still in progress" in responses["409"]["description"]
    assert "Chat is currently unavailable" in responses["503"]["description"]
    assert "busy" in responses["503"]["description"]
    assert "timed out" in responses["504"]["description"]
    assert "could not provide an answer" in responses["502"]["description"]


# ---------------------------------------------------------------- 429


def test_the_slowapi_429_is_an_error_string(schema):
    model = schema["components"]["schemas"]["RateLimitError"]
    assert model["required"] == ["error"]
    assert model["properties"]["error"]["type"] == "string"
    assert set(model["properties"]) == {"error"}


def test_the_ask_429_is_either_the_quota_detail_or_the_rate_limit_error(schema):
    union = schema["components"]["schemas"]["AskRateLimitedResponse"]
    assert {r["$ref"].rsplit("/", 1)[-1] for r in union["anyOf"]} == {
        "ErrorDetail",
        "RateLimitError",
    }
    assert schema["components"]["schemas"]["ErrorDetail"]["required"] == ["detail"]


def test_only_the_rate_limited_routes_document_a_429(schema):
    documented = {
        key
        for key in DOCUMENTED
        if "429" in operation(schema, key[0], key[1])["responses"]
    }
    assert documented == RATE_LIMITED


# ---------------------------------------------------------------- download


def test_the_download_publishes_a_binary_wildcard_and_no_json(schema):
    ok = operation(schema, "GET", DOWNLOAD)["responses"]["200"]
    assert ok["content"] == {"*/*": {"schema": {"type": "string", "format": "binary"}}}
    assert "inferred from the extension" in ok["description"]
    assert "current filename" in ok["description"]
    assert "vary" in ok["description"]
    assert (
        ref_name(operation(schema, "GET", DOWNLOAD)["responses"]["404"])
        == "ErrorDetail"
    )


# ---------------------------------------------------------------- D3, D9, D13 documentation


def test_the_idempotency_key_description_separates_reuse_from_replay(schema):
    text = operation(schema, "POST", ASK)["parameters"][0]["description"]
    lowered = text.lower()
    assert "same key means the same request" in lowered
    # reuse the same key: transport failures, in-progress conflict, ambiguous 500
    assert "transport failure" in lowered
    assert "still in progress" in lowered
    assert "ambiguous 500" in lowered
    # a stored terminal result is replayed, not executed again
    assert "replays that stored result" in lowered
    assert "instead of executing the request again" in lowered
    assert "does not start a fresh execution" in lowered
    # no automatic new key; a new key is a deliberate user decision
    assert "never generate a new key automatically" in lowered
    assert "user deliberately starts a new request" in lowered
    assert "409" in text


def test_the_idempotency_key_description_makes_no_retry_limit_or_fresh_run_claim(
    schema,
):
    lowered = operation(schema, "POST", ASK)["parameters"][0]["description"].lower()
    for forbidden in (
        "retry once",
        "one retry",
        "only once",
        "exactly once",
        "guarantee",
    ):
        assert forbidden not in lowered
    assert "reuse it to retry the same question" not in lowered  # the earlier wording


def test_the_token_documents_configured_expiry_without_an_expiry_field(client, schema):
    token = schema["components"]["schemas"]["Token"]
    text = token["description"]
    assert "server configuration" in text
    assert "configured default is 60 minutes" in text
    assert "deployed value may differ" in text
    assert "no refresh-token mechanism" in text
    assert "401" in text and "log in again" in text
    # documentation only: the structure is the two strings it always was
    assert set(token["properties"]) == {"access_token", "token_type"}
    assert token["required"] == ["access_token", "token_type"]
    assert "expires_in" not in str(schema)
    assert token["properties"]["access_token"]["type"] == "string"
    assert token["properties"]["token_type"]["type"] == "string"
    # and the runtime really returns no expiry field
    email = {"email": "t@example.com", "password": "password123"}
    assert client.post(f"{P}/auth/register", json=email).status_code == 201
    login = client.post(f"{P}/auth/login", json=email)
    assert login.status_code == 200
    assert set(login.json()) == {"access_token", "token_type"}
    assert login.json()["token_type"] == "bearer"


def test_the_shared_401_description_requires_authenticating_again(schema):
    protected = [r for r in ROUTES if r not in UNPROTECTED]
    assert protected
    for method, path in protected:
        response = operation(schema, method, path)["responses"]["401"]
        text = response["description"]
        assert "no refresh mechanism" in text, (method, path)
        assert "authenticate again" in text, (method, path)
        assert "log in to obtain a new access token" in text, (method, path)
        # the earlier statement of the possible `detail` values is preserved
        for detail in ("Not authenticated", "Invalid or expired token"):
            assert detail in text, (method, path)
        assert "User not found" in text, (method, path)
        # documentation only: the body model is still ErrorDetail, no headers added
        assert set(response) == {"description", "content"}, (method, path)
        assert ref_name(response) == "ErrorDetail", (method, path)


def test_the_patch_schema_documents_null_and_empty_string_per_field(schema):
    update = schema["components"]["schemas"]["DocumentUpdate"]
    filename = update["properties"]["filename"]["description"]
    description = update["properties"]["description"]["description"]
    # filename: null leaves it unchanged, empty is rejected, never cleared
    assert "`null` leaves the current name unchanged" in filename
    assert "rejected with a 422" in filename
    assert "clear" not in filename
    # description: null leaves it unchanged, empty string clears it, null cannot clear it
    assert "`null` leaves the current description unchanged" in description
    assert "an empty string" in description and "clears it" in description
    assert "`null` cannot be used to clear it" in description
    # the component says which field supports clearing
    assert "Only `description` can be cleared" in update["description"]
    assert "`filename` cannot be emptied" in update["description"]


def test_the_patch_documentation_changed_no_type_default_or_constraint(schema):
    update = schema["components"]["schemas"]["DocumentUpdate"]
    assert "required" not in update  # both fields stay optional
    assert update["type"] == "object"
    assert update["properties"]["filename"]["anyOf"] == [
        {"type": "string", "maxLength": 255, "minLength": 1},
        {"type": "null"},
    ]
    assert update["properties"]["description"]["anyOf"] == [
        {"type": "string", "maxLength": 1000},
        {"type": "null"},
    ]
    assert "default" not in update["properties"]["filename"]
    assert "default" not in update["properties"]["description"]


def test_the_patch_runtime_matches_the_documented_semantics(client, auth_headers):
    document_id = insert_document(auth_headers, "notes.txt", "keep me")
    url = f"{P}/documents/{document_id}"

    def patch(body):
        return client.patch(url, json=body, headers=auth_headers)

    # null (and omission) leave a field unchanged
    unchanged = patch({"filename": None, "description": None})
    assert unchanged.status_code == 200
    assert (unchanged.json()["filename"], unchanged.json()["description"]) == (
        "notes.txt",
        "keep me",
    )
    # an empty filename is rejected and nothing changes
    for empty in ("", "   "):
        assert patch({"filename": empty}).status_code == 422
    assert client.get(url, headers=auth_headers).json()["filename"] == "notes.txt"
    # an empty (or whitespace-only) description clears it to an empty string
    assert patch({"description": "   "}).json()["description"] == ""
    assert patch({"description": "again"}).json()["description"] == "again"
    cleared = patch({"description": ""})
    assert cleared.status_code == 200
    assert cleared.json()["description"] == ""
    # null cannot bring the cleared (or any) description back to null
    assert patch({"description": None}).json()["description"] == ""


# ---------------------------------------------------------------- security


def test_the_bearer_scheme_is_declared(schema):
    assert schema["components"]["securitySchemes"] == {
        "HTTPBearer": {"type": "http", "scheme": "bearer"}
    }


@pytest.mark.parametrize(("method", "path"), ROUTES)
def test_security_is_declared_exactly_on_the_protected_routes(schema, method, path):
    op = operation(schema, method, path)
    if (method, path) in UNPROTECTED:
        assert "security" not in op
    else:
        assert op["security"] == [{"HTTPBearer": []}]
        assert "401" in op["responses"]


def test_the_message_role_stays_a_plain_string(schema):
    role = schema["components"]["schemas"]["MessageResponse"]["properties"]["role"]
    assert role["type"] == "string"
    assert "enum" not in role


def test_the_message_attribution_is_required_and_nullable(schema):
    models = schema["components"]["schemas"]
    message = models["MessageResponse"]
    assert "attribution" in message["required"]
    assert message["properties"]["attribution"]["anyOf"] == [
        {"$ref": "#/components/schemas/AnswerAttributionResponse"},
        {"type": "null"},
    ]
    attribution = models["AnswerAttributionResponse"]
    assert set(attribution["properties"]) == set(attribution["required"])
    assert set(attribution["required"]) == {"source", "issue"}
    assert attribution["properties"]["source"]["enum"] == [
        "documents",
        "general",
        "unknown",
        "unlabelled",
    ]


# ---------------------------------------------------------------- runtime preservation


def documented(schema, method, path):
    return set(operation(schema, method, path)["responses"])


def test_a_missing_idempotency_key_is_still_the_existing_string_422(
    client, auth_headers
):
    response = client.post(ASK, json={"question": "hi"}, headers=auth_headers)
    assert response.status_code == 422
    assert response.json() == {"detail": "the Idempotency-Key header is required"}


@pytest.mark.parametrize("key", ["", "has space", "x" * 129])
def test_a_malformed_idempotency_key_is_still_the_existing_string_422(
    client, auth_headers, key
):
    with pytest.raises(IdempotencyKeyError) as expected:
        validate_idempotency_key(key)
    response = client.post(
        ASK, json={"question": "hi"}, headers={**auth_headers, "Idempotency-Key": key}
    )
    assert response.status_code == 422
    assert response.json() == {"detail": str(expected.value)}


@pytest.mark.parametrize(
    ("question", "detail"),
    [
        ("   ", "question must not be empty or only whitespace"),
        ("x" * (MAX_QUESTION_CHARS + 1), "question must be at most 2000 characters"),
        ("a\x00b", "question must not contain a NUL character"),
    ],
)
def test_question_validation_is_still_a_string_422(
    client, auth_headers, question, detail
):
    response = client.post(
        ASK,
        json={"question": question},
        headers={**auth_headers, "Idempotency-Key": "k"},
    )
    assert response.status_code == 422
    assert response.json() == {"detail": detail}


def test_a_question_of_exactly_the_published_limit_passes_the_length_check(
    client, auth_headers
):
    # No key: the next check (the key) answers, so the question itself was accepted.
    response = client.post(
        ASK, json={"question": "x" * MAX_QUESTION_CHARS}, headers=auth_headers
    )
    assert response.json() == {"detail": "the Idempotency-Key header is required"}


def test_a_schema_error_is_still_a_list_422(client, auth_headers):
    response = client.post(
        ASK, json={"question": 5}, headers={**auth_headers, "Idempotency-Key": "k"}
    )
    assert response.status_code == 422
    assert isinstance(response.json()["detail"], list)


def test_authentication_errors_keep_their_bodies(client, schema):
    missing = client.post(
        ASK, json={"question": "hi"}, headers={"Idempotency-Key": "k"}
    )
    bad = client.post(
        ASK,
        json={"question": "hi"},
        headers={"Authorization": "Bearer nope", "Idempotency-Key": "k"},
    )
    assert (missing.status_code, missing.json()) == (
        401,
        {"detail": "Not authenticated"},
    )
    assert (bad.status_code, bad.json()) == (
        401,
        {"detail": "Invalid or expired token"},
    )
    assert "401" in documented(schema, "POST", ASK)


def test_a_missing_conversation_is_still_the_neutral_404(client, auth_headers, schema):
    response = client.post(
        ASK,
        json={"question": "hi", "conversation_id": 999999},
        headers={**auth_headers, "Idempotency-Key": "k"},
    )
    assert (response.status_code, response.json()) == (404, {"detail": "Not found"})
    assert str(response.status_code) in documented(schema, "POST", ASK)


def test_the_slowapi_429_body_matches_its_published_schema(client, schema):
    client.post(
        "/api/v1/auth/register",
        json={"email": "u@example.com", "password": "password123"},
    )
    limiter.reset()
    limiter.enabled = (
        True  # the conftest fixture switches it off and restores it afterwards
    )
    login = {"email": "u@example.com", "password": "wrong-password"}
    codes = [client.post(f"{P}/auth/login", json=login).status_code for _ in range(6)]
    blocked = client.post(f"{P}/auth/login", json=login)
    assert codes == [401] * 5 + [429]
    assert blocked.status_code == 429
    assert set(blocked.json()) == set(
        schema["components"]["schemas"]["RateLimitError"]["properties"]
    )
    assert blocked.json()["error"] == "Rate limit exceeded: 5 per 1 minute"
    assert "retry-after" not in blocked.headers  # none is documented, none is sent
    assert "429" in documented(schema, "POST", f"{P}/auth/login")


def test_document_routes_return_documented_statuses(client, auth_headers, schema):
    foreign = client.get(f"{P}/documents/999999", headers=auth_headers)
    assert (foreign.status_code, foreign.json()) == (
        404,
        {"detail": "Document not found"},
    )
    assert "404" in documented(schema, "GET", f"{P}/documents/{{document_id}}")

    bad_type = client.post(
        f"{P}/documents/upload",
        files={"file": ("virus.exe", b"x", "application/octet-stream")},
        headers=auth_headers,
    )
    assert (bad_type.status_code, bad_type.json()) == (
        415,
        {"detail": "Unsupported file type"},
    )
    assert "415" in documented(schema, "POST", f"{P}/documents/upload")

    document_id = insert_document(auth_headers, "m")
    not_ready = client.post(
        f"{P}/documents/{document_id}/indexing", headers=auth_headers
    )
    assert (not_ready.status_code, not_ready.json()) == (
        409,
        {"detail": "This document has no extracted text"},
    )
    assert "409" in documented(schema, "POST", INDEXING)
    no_file = client.get(f"{P}/documents/{document_id}/download", headers=auth_headers)
    assert (no_file.status_code, no_file.json()) == (404, {"detail": "File not found"})


def test_the_upload_size_limit_is_still_a_413(
    client, auth_headers, monkeypatch, schema
):
    from app.core.config import settings

    monkeypatch.setattr(settings, "max_upload_mb", 1)
    response = client.post(
        f"{P}/documents/upload",
        files={"file": ("big.txt", b"x" * (1024 * 1024 + 1), "text/plain")},
        headers=auth_headers,
    )
    assert (response.status_code, response.json()) == (
        413,
        {"detail": "File too large"},
    )
    assert "413" in documented(schema, "POST", f"{P}/documents/upload")


def covered_by(media_range, content_type):
    """Whether the response ``Content-Type`` falls under the published OpenAPI media range."""
    media_type = content_type.split(";")[0].strip()
    if not re.fullmatch(r"[\w.+-]+/[\w.+-]+", media_type):
        return False
    wanted, offered = media_range.split("/"), media_type.split("/")
    return all(w in ("*", o) for w, o in zip(wanted, offered, strict=True))


def test_renamed_json_and_zip_documents_download_under_the_published_wildcard(
    client, auth_headers, schema
):
    published = list(operation(schema, "GET", DOWNLOAD)["responses"]["200"]["content"])
    assert published == ["*/*"]
    uploaded = client.post(
        f"{P}/documents/upload",
        files={"file": ("notes.txt", b"payload", "text/plain")},
        headers=auth_headers,
    )
    assert uploaded.status_code == 201
    url = f"{P}/documents/{uploaded.json()['id']}"
    seen = {}
    for name in ("notes.txt", "data.json", "bundle.zip", "unknown.xyz"):
        renamed = client.patch(url, json={"filename": name}, headers=auth_headers)
        assert renamed.status_code == 200
        response = client.get(f"{url}/download", headers=auth_headers)
        assert response.status_code == 200
        assert response.content == b"payload"
        assert response.headers["content-disposition"].startswith("attachment")
        assert covered_by(published[0], response.headers["content-type"])
        seen[name] = response.headers["content-type"].split(";")[0]
    # the type follows the current filename, so it differs between renames
    assert len(set(seen.values())) > 1
    assert seen["data.json"] != seen["notes.txt"]
    assert seen["bundle.zip"] != seen["notes.txt"]


def test_the_wildcard_helper_accepts_media_types_and_rejects_junk():
    assert covered_by("*/*", "application/zip")
    assert covered_by("*/*", "text/plain; charset=utf-8")
    assert not covered_by("*/*", "")
    assert not covered_by("*/*", "nonsense")
    assert not covered_by("text/*", "application/zip")


def test_conversation_and_span_404s_keep_their_bodies(client, auth_headers, schema):
    conversation = client.get(f"{P}/conversations/999999", headers=auth_headers)
    assert (conversation.status_code, conversation.json()) == (
        404,
        {"detail": "Conversation not found"},
    )
    span = client.get(
        f"{P}/conversations/1/messages/1/citations/1/span", headers=auth_headers
    )
    assert (span.status_code, span.json()) == (404, {"detail": "Not found"})
    assert "404" in documented(schema, "GET", SPAN)
