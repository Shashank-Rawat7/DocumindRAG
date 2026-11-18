"""Route-table regression: the four original routers plus the C10.1 read-side conversations router
(no chat POST route yet)."""

from app.main import app

EXPECTED = {
    ("POST", "/api/v1/auth/login", "auth"),
    ("DELETE", "/api/v1/auth/me", "auth"),
    ("POST", "/api/v1/auth/register", "auth"),
    ("GET", "/api/v1/documents", "documents"),
    ("POST", "/api/v1/documents", "documents"),
    ("POST", "/api/v1/documents/upload", "documents"),
    ("DELETE", "/api/v1/documents/{document_id}", "documents"),
    ("GET", "/api/v1/documents/{document_id}", "documents"),
    ("PATCH", "/api/v1/documents/{document_id}", "documents"),
    ("GET", "/api/v1/documents/{document_id}/download", "documents"),
    ("GET", "/api/v1/documents/{document_id}/indexing", "indexing"),
    ("POST", "/api/v1/documents/{document_id}/indexing", "indexing"),
    ("GET", "/api/v1/health", "health"),
    # C10.1: the read side of the conversations API (the chat POST is C10.4)
    ("GET", "/api/v1/conversations", "conversations"),
    ("GET", "/api/v1/conversations/{conversation_id}", "conversations"),
    ("GET", "/api/v1/conversations/{conversation_id}/messages", "conversations"),
    ("DELETE", "/api/v1/conversations/{conversation_id}", "conversations"),
    # C10.2a: the verified source text of one persisted citation (read only)
    (
        "GET",
        "/api/v1/conversations/{conversation_id}/messages/{message_id}"
        "/citations/{ordinal}/span",
        "conversations",
    ),
}


def actual():
    found = set()
    for path, operations in app.openapi()["paths"].items():
        for method, operation in operations.items():
            assert len(operation["tags"]) == 1, (method, path)
            found.add((method.upper(), path, operation["tags"][0]))
    return found


def test_the_registered_routes_are_exactly_the_four_routers_and_the_conversations_router():
    assert actual() == EXPECTED


def test_every_route_is_under_the_api_v1_prefix():
    assert all(path.startswith("/api/v1/") for _, path, _ in actual())


def test_the_routers_keep_their_tags_and_prefixes():
    by_tag = {}
    for _, path, tag in actual():
        by_tag.setdefault(tag, set()).add(path.split("/")[3])
    assert by_tag == {
        "health": {"health"},
        "auth": {"auth"},
        "documents": {"documents"},
        "indexing": {"documents"},
        "conversations": {"conversations"},
    }


def test_there_is_no_chat_route_yet():
    """C10.1 adds only read and delete routes for conversations: the chat POST is C10.4."""
    for method, path, tag in actual():
        assert "chat" not in path and tag != "chat", path
        if "conversation" in path:
            assert tag == "conversations", path
            assert method in {"GET", "DELETE"}, (method, path)
            assert "ask" not in path, path


def test_the_health_endpoint_is_unchanged(client):
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
