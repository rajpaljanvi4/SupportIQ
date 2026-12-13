
from sqlalchemy import delete
from sqlalchemy.orm import Session

from app.db.models import KnowledgeDocument, KnowledgePassage
from app.services.passage_splitter import split_into_passages


def index_knowledge_document(
    db: Session,
    document_id: int,
) -> int:
    document = db.get(KnowledgeDocument, document_id)

    if document is None:
        raise ValueError(f"Knowledge document {document_id} not found")

    passages = split_into_passages(document.content)

    try:
        # Replace previously indexed passages for this document.
        db.execute(
            delete(KnowledgePassage).where(
                KnowledgePassage.document_id == document_id
            )
        )

        for index, content in enumerate(passages):
            passage = KnowledgePassage(
                document_id=document_id,
                passage_index=index,
                content=content,
            )
            db.add(passage)

        db.commit()
        return len(passages)

    except Exception:
        db.rollback()
        raise
