from pathlib import Path

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.api.openapi_responses import (
    DOCUMENT_COLLECTION,
    DOCUMENT_DOWNLOAD,
    DOCUMENT_ITEM,
    DOCUMENT_UPLOAD,
)
from app.core import storage
from app.core.database import get_db
from app.core.deps import get_current_user
from app.core.processing import process_document
from app.core.rate_limit import limiter
from app.crud import document as crud
from app.models.user import User
from app.rag.embedder import get_embedder
from app.rag.indexing_hook import index_after_extraction
from app.schemas.document import DocumentResponse, DocumentUpdate

router = APIRouter()

_RESPONSE_FIELDS = tuple(
    name for name in DocumentResponse.model_fields if name != "searchable"
)


def _current_embedding_id() -> str:
    """The id of the embedder retrieval uses. Constructing it does not load the model."""
    return get_embedder().embedding_id


def _responses(db: Session, owner_id: int, docs: list) -> list[DocumentResponse]:
    """DocumentResponse for each document, with ``searchable`` from ONE extra query.

    The same code serves every endpoint that returns a document, so a document's
    flag cannot differ between the list and the single-document responses.
    """
    flags = crud.get_searchable_flags(
        db, owner_id, [doc.id for doc in docs], _current_embedding_id()
    )
    return [
        DocumentResponse.model_validate(
            {
                **{name: getattr(doc, name) for name in _RESPONSE_FIELDS},
                "searchable": flags.get(doc.id, False),
            }
        )
        for doc in docs
    ]

@router.post(
    "/documents/upload",
    response_model=DocumentResponse,
    status_code=201,
    responses=DOCUMENT_UPLOAD,
)
@limiter.limit("5/minute")
def upload_document(
    request: Request,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    description: str | None = Form(None, max_length=1000),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    try:
        stored_name, size = storage.save_upload(file)
    except storage.UnsupportedFileTypeError:
        raise HTTPException(status_code=415, detail="Unsupported file type")
    except storage.FileTooLargeError:
        raise HTTPException(status_code=413, detail="File too large")

    display_name = Path((file.filename or "").replace("\\", "/")).name.strip()[:255]
    clean_description = description.strip() if description else None

    try:
        doc = crud.create_uploaded_document(
            db,
            filename=display_name,
            description=clean_description or None,
            stored_name=stored_name,
            content_type=file.content_type,
            size_bytes=size,
            owner_id=current_user.id,
        )
    except Exception:
        db.rollback()
        storage.delete_file(stored_name)
        raise

    background_tasks.add_task(process_document, doc.id)

    # Runs after extraction; the hook handles extraction-status gating.
    background_tasks.add_task(index_after_extraction, doc.id)

    return _responses(db, current_user.id, [doc])[0]


@router.get("/documents/{document_id}/download", responses=DOCUMENT_DOWNLOAD)
def download_document(
    document_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    doc = crud.get_document(db, document_id, owner_id=current_user.id)
    if not doc or not doc.stored_name:
        raise HTTPException(status_code=404, detail="File not found")

    path = storage.get_file_path(doc.stored_name)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="File not found")

    return FileResponse(path, filename=doc.filename)

@router.get(
    "/documents",
    response_model=list[DocumentResponse],
    responses=DOCUMENT_COLLECTION,
)
def list_documents(
    skip: int = Query(0, ge=0),
    limit: int = Query(10, ge=1, le=100),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    docs = crud.get_documents(db, owner_id=current_user.id, skip=skip, limit=limit)
    return _responses(db, current_user.id, docs)


@router.get(
    "/documents/{document_id}",
    response_model=DocumentResponse,
    responses=DOCUMENT_ITEM,
)
def get_document(
    document_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    doc = crud.get_document(
        db,
        document_id,
        owner_id=current_user.id
    )
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    return _responses(db, current_user.id, [doc])[0]


@router.patch(
    "/documents/{document_id}",
    response_model=DocumentResponse,
    responses=DOCUMENT_ITEM,
)
def update_document(
    document_id: int,
    data: DocumentUpdate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    doc = crud.update_document(
        db,
        document_id,
        data,
        owner_id=current_user.id
    )
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    return _responses(db, current_user.id, [doc])[0]


@router.delete("/documents/{document_id}", status_code=204, responses=DOCUMENT_ITEM)
def delete_document(
    document_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    success = crud.delete_document(
        db,
        document_id,
        owner_id=current_user.id
    )
    if not success:
        raise HTTPException(status_code=404, detail="Document not found")