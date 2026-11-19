"""OpenAPI corrections that route ``responses=`` cannot express (M1.3).

Documentation only. The runtime validates ``Idempotency-Key`` and the question length in code
and answers with fixed ``detail`` strings; declaring them with FastAPI/Pydantic constraints
would change those responses, so the published schema is corrected after generation instead.

What is corrected, each after FastAPI has built the schema:

* ``POST /ask`` ``Idempotency-Key``: required, 1-128 characters, ``[A-Za-z0-9._:-]``.
* ``AskRequest.question``: ``maxLength`` 2000 (the code's limit; blank and NUL are also
  rejected by the runtime, which a length cannot express).
* ``HTTPValidationError.detail``: a list of validation errors (schema errors) *or* a string
  (application checks such as the question and key rules).
* ``GET /documents/{id}/download`` 200: the binary file as ``*/*``, not JSON.
* ``Token`` and ``DocumentUpdate``: descriptions only (token lifetime and no refresh; the
  ``null`` / empty-string semantics of PATCH). No type, default or constraint is touched.

Every correction is skipped when the part it patches is absent, and
``tests/test_openapi_contract.py`` pins the result.
"""

from typing import Any

from fastapi import FastAPI

from app.rag.chat_request_validation import MAX_QUESTION_CHARS

ASK_PATH = "/api/v1/ask"
DOWNLOAD_PATH = "/api/v1/documents/{document_id}/download"

IDEMPOTENCY_KEY_MAX_LENGTH = 128
IDEMPOTENCY_KEY_PATTERN = "^[A-Za-z0-9._:-]+$"

# The media type is guessed from the extension of the document's *current* filename (a rename
# changes it), so the set of possible types is open: the response is published as the range.
DOWNLOAD_MEDIA_RANGE = "*/*"


def _patch_idempotency_key(schema: dict[str, Any]) -> None:
    operation = schema.get("paths", {}).get(ASK_PATH, {}).get("post")
    if operation is None:
        return
    for parameter in operation.get("parameters", []):
        if (
            parameter.get("in") == "header"
            and parameter.get("name") == "Idempotency-Key"
        ):
            parameter["required"] = True
            parameter["description"] = (
                "Identifies one user intent: the same key means the same request. Required: "
                "a missing or malformed key is a 422 with a string `detail`. Reuse the same "
                "key when retrying the same question and conversation, including after a "
                "transport failure (timeout, connection reset), after a 409 `still in "
                "progress`, and after an ambiguous 500, because the server may already have "
                "finished the request. When a terminal result has been stored (an answer, a "
                "no-answer or a failure), the server replays that stored result for the same "
                "key instead of executing the request again, so reusing a key does not start "
                "a fresh execution. Never generate a new key automatically after an "
                "ambiguous failure; use a new key only when the user deliberately starts a "
                "new request. The same key with a different question or conversation is a "
                "409."
            )
            parameter["schema"] = {
                "type": "string",
                "minLength": 1,
                "maxLength": IDEMPOTENCY_KEY_MAX_LENGTH,
                "pattern": IDEMPOTENCY_KEY_PATTERN,
                "title": "Idempotency-Key",
            }


def _patch_question_length(schema: dict[str, Any]) -> None:
    ask_request = schema.get("components", {}).get("schemas", {}).get("AskRequest")
    if ask_request is None or "question" not in ask_request.get("properties", {}):
        return
    question = ask_request["properties"]["question"]
    question["maxLength"] = MAX_QUESTION_CHARS
    question["description"] = (
        f"At most {MAX_QUESTION_CHARS} characters. It must not be empty or only whitespace "
        "and must not contain a NUL character. Violations are a 422 with a string `detail`."
    )


def _patch_validation_error(schema: dict[str, Any]) -> None:
    error = schema.get("components", {}).get("schemas", {}).get("HTTPValidationError")
    if error is None or "detail" not in error.get("properties", {}):
        return
    error["properties"]["detail"] = {
        "title": "Detail",
        "description": (
            "A list of validation errors for schema failures, or a single fixed text for "
            "application-level checks (the question and Idempotency-Key rules of POST /ask)."
        ),
        "anyOf": [
            {
                "type": "array",
                "items": {"$ref": "#/components/schemas/ValidationError"},
            },
            {"type": "string"},
        ],
    }


def _patch_download(schema: dict[str, Any]) -> None:
    operation = schema.get("paths", {}).get(DOWNLOAD_PATH, {}).get("get")
    if operation is None or "200" not in operation.get("responses", {}):
        return
    ok = operation["responses"]["200"]
    ok["description"] = (
        "The stored file as an attachment (`Content-Disposition: attachment`). The media "
        "type is inferred from the extension of the document's current filename, not from the "
        "uploaded content type, so it can vary (for example `text/plain`, `application/pdf` "
        "or `application/zip`, and `application/octet-stream` for an unknown extension) and "
        "changes when the document is renamed. `text/*` types carry `; charset=utf-8`."
    )
    ok["content"] = {
        DOWNLOAD_MEDIA_RANGE: {"schema": {"type": "string", "format": "binary"}}
    }


def _patch_token(schema: dict[str, Any]) -> None:
    token = schema.get("components", {}).get("schemas", {}).get("Token")
    if token is None:
        return
    token["description"] = (
        "The login result. The access token's lifetime is set by the server configuration "
        "(the `access_token_expire_minutes` setting, read from the environment); its "
        "configured default is 60 minutes and the deployed value may differ. The response "
        "has no expiry field and there is no refresh-token mechanism: after the token "
        "expires, protected routes answer 401 `Invalid or expired token` and the client "
        "must log in again."
    )
    properties = token.get("properties", {})
    if "access_token" in properties:
        properties["access_token"]["description"] = (
            "Send as `Authorization: Bearer <access_token>`. It expires as described above."
        )
    if "token_type" in properties:
        properties["token_type"]["description"] = "Always `bearer`."


def _patch_document_update(schema: dict[str, Any]) -> None:
    update = schema.get("components", {}).get("schemas", {}).get("DocumentUpdate")
    if update is None:
        return
    update["description"] = (
        "A partial update. An omitted field and a `null` field are both left unchanged. "
        "Only `description` can be cleared, by sending an empty string; `filename` cannot "
        "be emptied. Text is trimmed before it is checked or stored."
    )
    properties = update.get("properties", {})
    if "filename" in properties:
        properties["filename"]["description"] = (
            "The new display name, 1-255 characters after trimming. Omitted or `null` leaves "
            "the current name unchanged; an empty or whitespace-only string is rejected with "
            "a 422."
        )
    if "description" in properties:
        properties["description"]["description"] = (
            "The new description, at most 1000 characters after trimming. Omitted or `null` "
            "leaves the current description unchanged; an empty string (or whitespace only) "
            "clears it to an empty string. `null` cannot be used to clear it."
        )


def apply_openapi_contract(schema: dict[str, Any]) -> dict[str, Any]:
    """Correct ``schema`` in place and return it."""
    _patch_idempotency_key(schema)
    _patch_question_length(schema)
    _patch_validation_error(schema)
    _patch_download(schema)
    _patch_token(schema)
    _patch_document_update(schema)
    return schema


def install_openapi_contract(app: FastAPI) -> None:
    """Make ``app.openapi()`` (and /openapi.json) return the corrected, cached schema."""
    generate = app.openapi

    def openapi() -> dict[str, Any]:
        if app.openapi_schema is None:
            apply_openapi_contract(generate())
        return app.openapi_schema  # type: ignore[return-value]

    app.openapi = openapi  # type: ignore[method-assign]
