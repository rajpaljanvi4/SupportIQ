
from app.db.models import KnowledgeDocument, KnowledgePassage
from app.services.passage_search import search_passages


def test_search_passages_returns_matching_active_document(db_session):
    document = KnowledgeDocument(
        title="Account Access Guide",
        content="Customers can reset account passwords using the recovery page.",
        source_type="guide",
        tier="T2",
        status="active",
    )
    db_session.add(document)
    db_session.flush()

    passage = KnowledgePassage(
        document_id=document.id,
        passage_index=0,
        content="Customers can reset account passwords using the recovery page.",
    )
    db_session.add(passage)
    db_session.commit()

    results = search_passages(db_session, "reset account passwords")

    assert len(results) == 1
    found_passage, found_document = results[0]
    assert found_passage.id == passage.id
    assert found_document.title == "Account Access Guide"


def test_search_passages_excludes_inactive_documents(db_session):
    document = KnowledgeDocument(
        title="Old Account Guide",
        content="Customers can reset account passwords using the recovery page.",
        source_type="guide",
        tier="T2",
        status="inactive",
    )
    db_session.add(document)
    db_session.flush()

    passage = KnowledgePassage(
        document_id=document.id,
        passage_index=0,
        content="Customers can reset account passwords using the recovery page.",
    )
    db_session.add(passage)
    db_session.commit()

    results = search_passages(db_session, "reset account passwords")

    assert all(found_document.status == "active" for _, found_document in results)


def test_search_passages_returns_empty_for_blank_query(db_session):
    assert search_passages(db_session, "   ") == []
