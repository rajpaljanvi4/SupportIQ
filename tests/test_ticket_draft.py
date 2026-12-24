import json

import pytest
from sqlalchemy.orm import Session
from fastapi.testclient import TestClient

from app.api.tickets import get_db, get_draft_provider
from app.db.models import KnowledgeDocument, KnowledgePassage, Ticket
from app.main import app
from tests.conftest import db_session


@pytest.fixture
def client(db_session):
    def override_get_db():
        yield db_session

    original_overrides = app.dependency_overrides.copy()
    app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(original_overrides)


def add_ticket(db_session, customer_message):
    ticket = Ticket(subject="Refund status", customer_message=customer_message)
    db_session.add(ticket)
    db_session.flush()
    return ticket


def add_refund_passage(db_session):
    document = KnowledgeDocument(
        title="Refund policy",
        content="Refund processing time is five business days.",
    )
    db_session.add(document)
    db_session.flush()

    passage = KnowledgePassage(
        document_id=document.id,
        passage_index=0,
        content=document.content,
    )
    db_session.add(passage)
    db_session.flush()
    return passage


def test_ticket_draft_uses_relevant_evidence_and_returns_source_references(
    client,
    db_session,
):
    ticket = add_ticket(db_session, "What is the refund processing time?")
    passage = add_refund_passage(db_session)

    db_session.commit()

    def override_get_db():
        with Session(bind=db_session.get_bind()) as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db

    def provider(prompt):
        if prompt.startswith("Verify the factual claims"):
            return json.dumps(
                {
                    "claims": [
                        {
                            "claim": "Refund processing takes five business days.",
                            "verdict": "Supported",
                            "rationale": "The passage states this processing time.",
                            "references": [passage.id],
                        }
                    ]
                }
            )
        assert ticket.customer_message in prompt
        assert f"[{passage.id}]" in prompt
        assert passage.content in prompt
        return f"Refund processing takes five business days. [{passage.id}]"

    def override_get_draft_provider():
        return provider

    app.dependency_overrides[get_draft_provider] = (
        override_get_draft_provider
    )
    response = client.post(f"/tickets/{ticket.id}/draft")

    assert response.status_code == 200
    result = response.json()
    assert result["status"] == "draft_ready"
    assert result["draft"].endswith(f"[{passage.id}]")
    assert result["sources"][0]["passage_id"] == passage.id
    assert result["verification"]["claims"][0]["verdict"] == "Supported"


def test_ticket_draft_returns_insufficient_evidence_without_calling_provider(
    client,
    db_session,
):
    ticket = add_ticket(db_session, "Where are my headphones?")

    def unexpected_provider(_prompt):
        pytest.fail("Provider should not run without retrieved evidence")

    app.dependency_overrides[get_draft_provider] = lambda: unexpected_provider
    response = client.post(f"/tickets/{ticket.id}/draft")

    assert response.status_code == 200
    assert response.json() == {
        "status": "insufficient_evidence",
        "draft": None,
        "sources": [],
    }


def test_ticket_draft_reports_provider_unavailable_without_a_fake_draft(
    client,
    db_session,
    monkeypatch,
):
    ticket = add_ticket(db_session, "What is the refund processing time?")
    passage = add_refund_passage(db_session)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    response = client.post(f"/tickets/{ticket.id}/draft")

    assert response.status_code == 503
    result = response.json()
    assert result["status"] == "provider_unavailable"
    assert result["draft"] is None
    assert result["sources"][0]["passage_id"] == passage.id


def test_ticket_draft_reports_provider_failure(client, db_session):
    ticket = add_ticket(db_session, "What is the refund processing time?")
    add_refund_passage(db_session)

    def failing_provider(_prompt):
        raise RuntimeError("provider unavailable")

    app.dependency_overrides[get_draft_provider] = lambda: failing_provider
    response = client.post(f"/tickets/{ticket.id}/draft")

    assert response.status_code == 502
    assert response.json()["detail"] == "Draft provider failed"


def test_ticket_draft_reports_claim_verification_provider_failure(
    client,
    db_session,
):
    ticket = add_ticket(db_session, "What is the refund processing time?")
    add_refund_passage(db_session)
    calls = 0

    def failing_verifier(prompt):
        nonlocal calls
        calls += 1
        if calls == 1:
            return "Refunds take five business days."
        raise RuntimeError("verification unavailable")

    app.dependency_overrides[get_draft_provider] = lambda: failing_verifier
    response = client.post(f"/tickets/{ticket.id}/draft")

    assert response.status_code == 502
    assert response.json()["detail"] == "Draft provider failed"


def test_ticket_draft_returns_all_claim_verdicts(client, db_session):
    ticket = add_ticket(db_session, "What is the refund processing time?")
    passage = add_refund_passage(db_session)
    claims = [
        {
            "claim": "Refund processing takes five business days.",
            "verdict": "Supported",
            "rationale": "The evidence states this.",
            "references": [passage.id],
        },
        {
            "claim": "Refunds take ten days.",
            "verdict": "Contradicted",
            "rationale": "The evidence gives a different duration.",
            "references": [passage.id],
        },
        {
            "claim": "Refunds can be paid in cash.",
            "verdict": "Unsupported",
            "rationale": "The evidence does not address payment method.",
            "references": [],
        },
        {
            "claim": "Refunds take five or six days.",
            "verdict": "Uncertain",
            "rationale": "The evidence does not resolve the exact duration.",
            "references": [passage.id],
        },
    ]
    calls = 0

    def provider(_prompt):
        nonlocal calls
        calls += 1
        return (
            "A generated reply."
            if calls == 1
            else json.dumps({"claims": claims})
        )

    app.dependency_overrides[get_draft_provider] = lambda: provider
    response = client.post(f"/tickets/{ticket.id}/draft")

    assert response.status_code == 200
    assert [claim["verdict"] for claim in response.json()["verification"]["claims"]] == [
        "Supported",
        "Contradicted",
        "Unsupported",
        "Uncertain",
    ]


def test_ticket_draft_supports_empty_claim_list(client, db_session):
    ticket = add_ticket(db_session, "What is the refund processing time?")
    add_refund_passage(db_session)
    calls = 0

    def provider(_prompt):
        nonlocal calls
        calls += 1
        return "A non-factual acknowledgement." if calls == 1 else '{"claims":[]}'

    app.dependency_overrides[get_draft_provider] = lambda: provider
    response = client.post(f"/tickets/{ticket.id}/draft")

    assert response.status_code == 200
    assert response.json()["verification"]["claims"] == []


def test_conflicting_evidence_is_sent_to_verifier_and_cited(client, db_session):
    ticket = add_ticket(db_session, "What is the refund processing time?")
    first = add_refund_passage(db_session)
    second_document = KnowledgeDocument(
        title="Refund FAQ",
        content="Refund processing time is ten business days.",
        tier="T1",
    )
    db_session.add(second_document)
    db_session.flush()
    second = KnowledgePassage(
        document_id=second_document.id,
        passage_index=0,
        content=second_document.content,
    )
    db_session.add(second)
    db_session.flush()
    calls = 0

    def provider(prompt):
        nonlocal calls
        calls += 1
        if calls == 1:
            return "Refund processing takes five business days."
        assert f"[{first.id}]" in prompt and first.content in prompt
        assert f"[{second.id}]" in prompt and second.content in prompt
        return json.dumps(
            {
                "claims": [
                    {
                        "claim": "Refund processing takes five business days.",
                        "verdict": "Uncertain",
                        "rationale": "The active passages state conflicting times.",
                        "references": [first.id, second.id],
                    }
                ]
            }
        )

    app.dependency_overrides[get_draft_provider] = lambda: provider
    response = client.post(f"/tickets/{ticket.id}/draft")

    assert response.status_code == 200
    claim = response.json()["verification"]["claims"][0]
    assert claim["verdict"] == "Uncertain"
    assert claim["references"] == [first.id, second.id]


def test_ticket_draft_rejects_empty_provider_response(client, db_session):
    ticket = add_ticket(db_session, "What is the refund processing time?")
    add_refund_passage(db_session)
    app.dependency_overrides[get_draft_provider] = lambda: lambda _prompt: " "

    response = client.post(f"/tickets/{ticket.id}/draft")

    assert response.status_code == 502
    assert response.json()["detail"] == "Draft provider failed"


def test_ticket_draft_calls_gemini_interactions_with_retrieved_evidence(
    client,
    db_session,
    monkeypatch,
):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import app.api.tickets as tickets_api

    ticket = add_ticket(db_session, "What is the refund processing time?")
    passage = add_refund_passage(db_session)
    draft_text = f"Refunds take five business days. [{passage.id}]"
    gemini_client = MagicMock()
    gemini_client.__enter__.return_value = gemini_client
    gemini_client.interactions.create.side_effect = [
        SimpleNamespace(output_text=draft_text),
        SimpleNamespace(
            output_text=json.dumps(
                {
                    "claims": [
                        {
                            "claim": "Refunds take five business days.",
                            "verdict": "Supported",
                            "rationale": "The passage says so.",
                            "references": [passage.id],
                        }
                    ]
                }
            )
        ),
    ]
    client_factory = MagicMock(return_value=gemini_client)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(tickets_api.genai, "Client", client_factory)

    response = client.post(f"/tickets/{ticket.id}/draft")

    assert response.status_code == 200
    result = response.json()
    assert result["status"] == "draft_ready"
    assert result["draft"] == draft_text
    assert result["sources"][0]["passage_id"] == passage.id
    assert result["verification"]["claims"][0]["verdict"] == "Supported"
    assert client_factory.call_count == 2
    assert all(
        call.kwargs["api_key"] == "test-key"
        and call.kwargs["http_options"].retry_options.attempts == 1
        for call in client_factory.call_args_list
    )
    assert gemini_client.interactions.create.call_count == 2
    draft_call, verify_call = (
        call.kwargs for call in gemini_client.interactions.create.call_args_list
    )
    call = draft_call
    assert call["model"] == "gemini-3.8-flash"
    assert ticket.customer_message in call["input"]
    assert passage.content in call["input"]
    assert f"[{passage.id}]" in call["input"]
    assert verify_call["model"] == "gemini-3.8-flash"
    assert "Verify the factual claims" in verify_call["input"]
    assert passage.content in verify_call["input"]
    assert gemini_client.__exit__.call_count == 2


def test_ticket_draft_reports_gemini_interactions_failure(
    client,
    db_session,
    monkeypatch,
):
    from unittest.mock import MagicMock

    import app.api.tickets as tickets_api

    ticket = add_ticket(db_session, "What is the refund processing time?")
    add_refund_passage(db_session)
    gemini_client = MagicMock()
    gemini_client.__enter__.return_value = gemini_client
    gemini_client.interactions.create.side_effect = RuntimeError("request failed")
    client_factory = MagicMock(return_value=gemini_client)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(tickets_api.genai, "Client", client_factory)

    response = client.post(f"/tickets/{ticket.id}/draft")

    assert response.status_code == 502
    assert response.json()["detail"] == "Draft provider failed"
    client_factory.assert_called_once()
    assert client_factory.call_args.kwargs["api_key"] == "test-key"
    assert (
        client_factory.call_args.kwargs[
            "http_options"
        ].retry_options.attempts
        == 1
    )
    gemini_client.__exit__.assert_called_once()
