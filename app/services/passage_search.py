
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import KnowledgeDocument, KnowledgePassage


def search_passages(
    db: Session,
    query: str,
    limit: int = 5,
) -> list[tuple[KnowledgePassage, KnowledgeDocument]]:
    if not query.strip():
        return []

    search_vector = func.to_tsvector(
        "english",
        KnowledgePassage.content,
    )
    search_query = func.websearch_to_tsquery("english", query)
    rank = func.ts_rank_cd(search_vector, search_query)

    statement = (
        select(KnowledgePassage, KnowledgeDocument)
        .join(
            KnowledgeDocument,
            KnowledgePassage.document_id == KnowledgeDocument.id,
        )
        .where(
            KnowledgeDocument.status == "active",
            search_vector.op("@@")(search_query),
        )
        .order_by(rank.desc(), KnowledgePassage.id.asc())
        .limit(max(1, min(limit, 20)))
    )

    return list(db.execute(statement).all())
