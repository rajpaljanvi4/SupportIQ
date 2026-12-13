from fastapi.testclient import TestClient

from app.api.knowledge import get_db
from app.db.models import KnowledgeDocument
from app.services.passage_indexer import index_knowledge_document
from app.services.passage_search import search_passages
from app.main import app


def test_created_document_can_be_indexed_and_found_by_passage_search(db_session):
    document = KnowledgeDocument(
        title="Account Recovery Guide",
        content="Customers can restore access through the secure recovery portal.",
    )
    db_session.add(document)
    db_session.commit()
    db_session.refresh(document)

    assert index_knowledge_document(db_session, document.id) == 1

    results = search_passages(db_session, "secure recovery portal")

    assert any(
        passage.content == document.content and found_document.id == document.id
        for passage, found_document in results
    )


def test_knowledge_document_can_be_indexed_and_searched_over_api(db_session):
    def override_get_db():
        yield db_session

    app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(app) as client:
            response = client.post(
                "/knowledge-documents/",
                json={
                    "title": "Account Recovery Guide",
                    "content": (
                        "Customers can restore access through the secure "
                        "recovery portal."
                    ),
                },
            )

            assert response.status_code == 201
            document = response.json()

            response = client.post(
                f"/knowledge-documents/{document['id']}/index"
            )
            assert response.status_code == 200
            assert response.json()["passages_created"] == 1

            response = client.get(
                "/knowledge-documents/search-passages",
                params={"q": "secure recovery portal"},
            )

            assert response.status_code == 200
            assert any(
                result["document_id"] == document["id"]
                and result["content"] == document["content"]
                for result in response.json()
            )
    finally:
        app.dependency_overrides.pop(get_db, None)
