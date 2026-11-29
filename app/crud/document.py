from sqlalchemy import and_, exists, select
from sqlalchemy.orm import Session
from app.models.chunk import DocumentChunk
from app.models.document import Document
from app.rag.indexing_service import retrievable_filter
from app.schemas.document import DocumentUpdate
from app.core import storage


def create_uploaded_document(
    db: Session,
    *,
    filename: str,
    description: str | None,
    stored_name: str,
    content_type: str | None,
    size_bytes: int,
    owner_id: int,
) -> Document:
    new_doc = Document(
        filename=filename,
        description=description,
        stored_name=stored_name,
        content_type=content_type,
        size_bytes=size_bytes,
        processing_status="pending",
        owner_id=owner_id,
    )

    db.add(new_doc)
    db.commit()
    db.refresh(new_doc)

    return new_doc

def get_document(
    db: Session,
    document_id: int,
    owner_id: int
) -> Document | None:
    return db.query(Document).filter(
        Document.id == document_id,
        Document.owner_id == owner_id
    ).first()

def get_document_by_id(
    db: Session,
    document_id: int,
) -> Document | None:
    return db.query(Document).filter(
        Document.id == document_id
    ).first()


def get_documents(
    db: Session,
    owner_id: int,
    skip: int = 0,
    limit: int = 10
) -> list[Document]:
    return (
    db.query(Document)
    .filter(Document.owner_id == owner_id)
    .order_by(Document.id)
    .offset(skip)
    .limit(limit)
    .all()
)


def get_searchable_flags(
    db: Session,
    owner_id: int,
    document_ids: list[int],
    embedding_id: str,
) -> dict[int, bool]:
    """Which of the owner's documents are searchable, in one SELECT for all of them.

    Searchable means: extraction completed, indexing finished ('indexed') with no
    recorded error, the published index belongs to the current text and was built
    by ``embedding_id``, and chunk rows exist. The version and embedding conditions
    are ``retrievable_filter`` itself, so this can never accept a document that
    retrieval would not search. It is stricter on purpose: retrieval still searches
    published chunks while a re-index is pending, running or failed, but this flag
    is False in those states. A foreign or missing id is simply absent from the
    result. Every value is a real bool (NULL columns give False, never None).
    """
    ids = list(dict.fromkeys(document_ids))
    if not ids:
        return {}
    statement = select(
        Document.id,
        and_(
            Document.processing_status == "completed",
            Document.indexing_status == "indexed",
            Document.indexing_error.is_(None),
            retrievable_filter(embedding_id),
            exists()
            .where(DocumentChunk.document_id == Document.id)
            .correlate(Document),
        ).label("searchable"),
    ).where(Document.owner_id == owner_id, Document.id.in_(ids))
    return {row.id: row.searchable is True for row in db.execute(statement)}


def update_document(
    db: Session,
    document_id: int,
    data: DocumentUpdate,
    owner_id: int
) -> Document | None:

    doc = get_document(
        db,
        document_id,
        owner_id
    )

    if not doc:
        return None

    if data.filename is not None:
        doc.filename = data.filename

    if data.description is not None:
        doc.description = data.description

    db.commit()
    db.refresh(doc)

    return doc


def delete_document(
    db: Session,
    document_id: int,
    owner_id: int
) -> bool:

    doc = get_document(
        db,
        document_id,
        owner_id
    )

    if not doc:
        return False

    stored_name = doc.stored_name

    db.delete(doc)
    db.commit()

    storage.delete_file(stored_name)

    return True