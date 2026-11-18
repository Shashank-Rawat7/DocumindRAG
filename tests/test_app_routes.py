"""C9.6: route-table regression for the existing four routers (no chat router yet)."""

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
}


def actual():
    found = set()
    for path, operations in app.openapi()["paths"].items():
        for method, operation in operations.items():
            assert len(operation["tags"]) == 1, (method, path)
            found.add((method.upper(), path, operation["tags"][0]))
    return found


def test_the_registered_routes_are_exactly_the_four_existing_routers():
    assert actual() == EXPECTED


def test_every_route_is_under_the_api_v1_prefix():
    assert all(path.startswith("/api/v1/") for _, path, _ in actual())


def test_the_four_routers_keep_their_tags_and_prefixes():
    by_tag = {}
    for _, path, tag in actual():
        by_tag.setdefault(tag, set()).add(path.split("/")[3])
    assert by_tag == {
        "health": {"health"},
        "auth": {"auth"},
        "documents": {"documents"},
        "indexing": {"documents"},
    }


def test_there_is_no_chat_route_yet():
    """C9.6 adds no router: the chat HTTP API is C10."""
    for _, path, tag in actual():
        assert "chat" not in path and "conversation" not in path and tag != "chat", path


def test_the_health_endpoint_is_unchanged(client):
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
