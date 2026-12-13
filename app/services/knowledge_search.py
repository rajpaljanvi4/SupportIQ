
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import KnowledgeDocument


def search_knowledge(
    db: Session,
    query: str,
    limit: int = 5,
) -> list[KnowledgeDocument]:
    if not query.strip():
        return []

    search_vector = func.to_tsvector(
        "english",
        KnowledgeDocument.title + " " + KnowledgeDocument.content,
    )

    search_query = func.websearch_to_tsquery("english", query)

    rank = func.ts_rank_cd(search_vector, search_query)

    statement = (
        select(KnowledgeDocument)
        .where(
            KnowledgeDocument.status == "active",
            search_vector.op("@@")(search_query),
        )
        .order_by(rank.desc(), KnowledgeDocument.id.asc())
        .limit(max(1, min(limit, 20)))
    )

    return list(db.scalars(statement).all())
