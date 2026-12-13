
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.db.models import KnowledgeDocument
from app.db.session import engine
from app.services.knowledge_search import search_knowledge
from app.services.passage_indexer import index_knowledge_document
from app.services.passage_search import search_passages

router = APIRouter(
    prefix="/knowledge-documents",
    tags=["Knowledge Base"],
)


def get_db():
    with Session(engine) as db:
        yield db


# Request schema for creating a knowledge document
class KnowledgeDocumentCreate(BaseModel):
    title: str = Field(min_length=3, max_length=255)
    content: str = Field(min_length=10)
    source_type: str = "guide"
    tier: str = "T2"
    status: str = "active"


# Response schema for document creation and listing
class KnowledgeDocumentResponse(BaseModel):
    id: int
    title: str
    content: str
    source_type: str
    tier: str
    status: str

    model_config = {"from_attributes": True}


# Response schema for search results with explicit source ID
class KnowledgeSearchResult(BaseModel):
    document_id: int
    title: str
    content: str
    source_type: str
    tier: str
    status: str


# Create a knowledge document
@router.post(
    "/",
    response_model=KnowledgeDocumentResponse,
    status_code=201,
)
def create_knowledge_document(
    document_data: KnowledgeDocumentCreate,
    db: Session = Depends(get_db),
):
    document = KnowledgeDocument(
        title=document_data.title,
        content=document_data.content,
        source_type=document_data.source_type,
        tier=document_data.tier,
        status=document_data.status,
    )

    try:
        db.add(document)
        db.commit()
        db.refresh(document)
        return document
    except Exception as exc:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail="Could not create knowledge document",
        ) from exc


# List all knowledge documents
@router.get(
    "/",
    response_model=list[KnowledgeDocumentResponse],
)
def list_knowledge_documents(
    db: Session = Depends(get_db),
):
    return (
        db.query(KnowledgeDocument)
        .order_by(KnowledgeDocument.id)
        .all()
    )


# Search active knowledge documents
@router.get(
    "/search",
    response_model=list[KnowledgeSearchResult],
)
def search_knowledge_documents(
    q: str,
    limit: int = 5,
    db: Session = Depends(get_db),
):
    documents = search_knowledge(db, q, limit)

    return [
        {
            "document_id": document.id,
            "title": document.title,
            "content": document.content,
            "source_type": document.source_type,
            "tier": document.tier,
            "status": document.status,
        }
        for document in documents
    ]

@router.post("/{document_id}/index")
def index_document_endpoint(
    document_id: int,
    db: Session = Depends(get_db),
):
    try:
        count = index_knowledge_document(db, document_id)
        return {
            "document_id": document_id,
            "passages_created": count,
            "status": "indexed",
        }
    except ValueError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc

@router.get("/search-passages")
def search_knowledge_passages(
    q: str,
    limit: int = 5,
    db: Session = Depends(get_db),
):
    results = search_passages(db, q, limit)

    return [
        {
            "passage_id": passage.id,
            "document_id": document.id,
            "title": document.title,
            "passage_index": passage.passage_index,
            "content": passage.content,
            "source_type": document.source_type,
            "tier": document.tier,
            "status": document.status,
        }
        for passage, document in results
    ]
