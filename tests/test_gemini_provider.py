from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from httpx import Request
from google.genai import types
from google.genai._gaos.lib.compat_errors import APITimeoutError
from google.genai.errors import ServerError

import app.api.tickets as tickets_api


class InteractionsSDKError(Exception):
    def __init__(self, status_code, code=None):
        self.status_code = status_code
        if code is not None:
            self.code = code
        super().__init__(f"HTTP {status_code}")


def mock_genai_client(monkeypatch, responses):
    client = MagicMock()
    client.__enter__.return_value = client
    client.interactions.create.side_effect = responses
    client_factory = MagicMock(return_value=client)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(tickets_api.genai, "Client", client_factory)
    return client, client_factory


def service_unavailable():
    return ServerError(
        503,
        {"status": "UNAVAILABLE", "message": "Service unavailable"},
    )


def test_provider_retries_sdk_503_with_capped_exponential_backoff(
    monkeypatch,
):
    client, _client_factory = mock_genai_client(
        monkeypatch,
        [
            InteractionsSDKError(503),
            InteractionsSDKError(503),
            SimpleNamespace(output_text="verified"),
        ],
    )
    sleep = MagicMock()
    monkeypatch.setattr(tickets_api.time, "sleep", sleep)

    provider = tickets_api.get_draft_provider()

    assert provider("prompt") == "verified"
    assert client.interactions.create.call_count == 3
    assert [call.args[0] for call in sleep.call_args_list] == [1, 2]


def test_provider_raises_after_retry_budget_is_exhausted(monkeypatch):
    client, _client_factory = mock_genai_client(
        monkeypatch,
        [service_unavailable() for _ in range(4)],
    )
    sleep = MagicMock()
    monkeypatch.setattr(tickets_api.time, "sleep", sleep)

    provider = tickets_api.get_draft_provider()

    with pytest.raises(ServerError) as error:
        provider("prompt")

    assert error.value.code == 503
    assert client.interactions.create.call_count == 4
    assert [call.args[0] for call in sleep.call_args_list] == [1, 2, 4]


def test_provider_configures_sdk_retry_options(monkeypatch):
    client, client_factory = mock_genai_client(
        monkeypatch,
        [SimpleNamespace(output_text="verified")],
    )

    provider = tickets_api.get_draft_provider()

    assert provider("prompt") == "verified"
    client_factory.assert_called_once()
    options = client_factory.call_args.kwargs["http_options"]
    assert isinstance(options, types.HttpOptions)
    assert options.retry_options.attempts == 1
    client.interactions.create.assert_called_once()


def test_provider_does_not_retry_429_and_raises_clear_provider_error(
    monkeypatch,
):
    rate_limit_error = InteractionsSDKError(429)
    client, _client_factory = mock_genai_client(monkeypatch, [rate_limit_error])
    sleep = MagicMock()
    monkeypatch.setattr(tickets_api.time, "sleep", sleep)

    provider = tickets_api.get_draft_provider()

    with pytest.raises(
        tickets_api.DraftProviderError,
        match="rate limit or quota exhausted",
    ):
        provider("prompt")

    client.interactions.create.assert_called_once()
    sleep.assert_not_called()


def test_provider_does_not_retry_other_non_503_errors(monkeypatch):
    server_error = InteractionsSDKError(500, code=503)
    client, _client_factory = mock_genai_client(monkeypatch, [server_error])
    sleep = MagicMock()
    monkeypatch.setattr(tickets_api.time, "sleep", sleep)

    provider = tickets_api.get_draft_provider()

    with pytest.raises(InteractionsSDKError) as error:
        provider("prompt")

    assert error.value.status_code == 500
    client.interactions.create.assert_called_once()
    sleep.assert_not_called()


def test_provider_propagates_timeout_without_retry(monkeypatch):
    timeout_error = APITimeoutError(
        request=Request("POST", "https://example.test")
    )
    client, _client_factory = mock_genai_client(monkeypatch, [timeout_error])
    sleep = MagicMock()
    monkeypatch.setattr(tickets_api.time, "sleep", sleep)

    provider = tickets_api.get_draft_provider()

    with pytest.raises(APITimeoutError) as error:
        provider("prompt")

    assert error.value is timeout_error
    client.interactions.create.assert_called_once()
    sleep.assert_not_called()
