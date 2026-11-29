"""Direct-database document fixtures for tests (R7 Step A).

Tests that only need a document to exist, in a given owner's name and with no file and no
extraction or indexing state, insert the row here. (The metadata-only ``POST /documents``
endpoint that used to create such rows was removed in R7 Step B; such rows can still exist
as legacy data.) The row holds filename, description and owner, with every other column left
at its database default (extraction status NULL, never queued for indexing, source version 1).

The owner is taken from the bearer token the test already holds (its ``sub`` is the user's
email), so a test names its owner the same way it did when it went through the API.
"""
from app.core.database import SessionLocal
from app.core.security import decode_access_token
from app.models.document import Document
from app.models.user import User


def owner_id_of(headers: dict) -> int:
    scheme, _, token = headers["Authorization"].partition(" ")
    assert scheme == "Bearer" and token, "expected a Bearer authorization header"
    claims = decode_access_token(token)
    assert claims is not None and claims.get("sub"), "the token must be valid and carry a sub"
    with SessionLocal() as session:
        return session.query(User).filter(User.email == claims["sub"]).one().id


def insert_document(headers: dict, filename: str = "notes.txt", description=None) -> int:
    """Insert a metadata-only document owned by the token's user; return its id."""
    owner_id = owner_id_of(headers)
    with SessionLocal() as session:
        document = Document(filename=filename, description=description, owner_id=owner_id)
        session.add(document)
        session.commit()
        return document.id


def fetch_document(client, headers: dict, document_id: int) -> dict:
    """The document exactly as the API returns it (the shape the create response had)."""
    response = client.get(f"/api/v1/documents/{document_id}", headers=headers)
    assert response.status_code == 200, response.text
    return response.json()
