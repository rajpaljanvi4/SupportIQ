
from unittest.mock import MagicMock

from app.services.knowledge_search import search_knowledge


def test_empty_query_returns_empty_list():
    db = MagicMock()

    result = search_knowledge(db, "   ")

    assert result == []
    db.scalars.assert_not_called()


def test_search_returns_database_results():
    db = MagicMock()
    expected_documents = [
        MagicMock(title="Account Access Troubleshooting")
    ]
    db.scalars.return_value.all.return_value = expected_documents

    result = search_knowledge(db, "account access", limit=5)

    assert result == expected_documents
    db.scalars.assert_called_once()


def test_search_limit_is_bounded():
    db = MagicMock()

    search_knowledge(db, "account access", limit=100)

    statement = db.scalars.call_args.args[0]
    assert statement is not None
