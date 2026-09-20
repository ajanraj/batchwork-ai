"""Azure OpenAI adapter behavior."""

import json

import httpx
import pytest

from batchwork.body import BuiltRequest
from batchwork.errors import BatchworkError
from batchwork.providers import get_adapter
from batchwork.providers.azure import _resolve_base_url, azure_adapter
from batchwork.types import BatchProvider, ProviderCredentials


@pytest.mark.parametrize(
    "configured",
    [
        "https://r.openai.azure.com",
        "https://r.openai.azure.com/openai",
        "https://r.openai.azure.com/openai/v1",
        "https://r.openai.azure.com/openai/v1/",
    ],
)
def test_azure_base_url_normalizes_to_openai_v1(configured: str) -> None:
    resolved = _resolve_base_url(ProviderCredentials(api_key="k", base_url=configured))
    assert resolved == "https://r.openai.azure.com/openai/v1"


def test_azure_base_url_leaves_non_azure_hosts_untouched() -> None:
    resolved = _resolve_base_url(
        ProviderCredentials(api_key="k", base_url="https://gateway.example/v1")
    )
    assert resolved == "https://gateway.example/v1"


def test_azure_base_url_from_resource_name_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AZURE_RESOURCE_NAME", "myres")
    resolved = _resolve_base_url(ProviderCredentials(api_key="k"))
    assert resolved == "https://myres.openai.azure.com/openai/v1"


def test_azure_missing_resource_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AZURE_RESOURCE_NAME", raising=False)
    with pytest.raises(BatchworkError, match="missing Azure OpenAI resource"):
        _resolve_base_url(ProviderCredentials(api_key="k"))


def test_azure_missing_api_key_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AZURE_API_KEY", raising=False)
    monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
    adapter = azure_adapter(None)
    credentials = ProviderCredentials(base_url="https://r.openai.azure.com/openai/v1")
    with pytest.raises(BatchworkError, match="missing Azure OpenAI API key"):
        adapter._headers(credentials)


def test_azure_headers_use_api_key_and_no_bearer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AZURE_API_KEY", raising=False)
    adapter = azure_adapter(None)
    headers = adapter._headers(
        ProviderCredentials(api_key="secret", base_url="https://r.openai.azure.com")
    )
    assert headers == {"api-key": "secret"}


def test_azure_caller_authorization_header_suppresses_env_lookup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AZURE_API_KEY", raising=False)
    monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
    adapter = azure_adapter(None)
    headers = adapter._headers(
        ProviderCredentials(
            base_url="https://r.openai.azure.com",
            headers={"Authorization": "Bearer aad-token"},
        )
    )
    assert headers == {"Authorization": "Bearer aad-token"}


def test_azure_openai_api_key_env_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AZURE_API_KEY", raising=False)
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "env-key")
    adapter = azure_adapter(None)
    headers = adapter._headers(ProviderCredentials(base_url="https://r.openai.azure.com"))
    assert headers == {"api-key": "env-key"}


@pytest.mark.asyncio
async def test_azure_submit_uses_chat_completions_batch_endpoint() -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        if request.url.path == "/openai/v1/files":
            return httpx.Response(200, json={"id": "file-in"})
        if request.url.path == "/openai/v1/batches":
            return httpx.Response(
                200,
                json={
                    "id": "batch_1",
                    "status": "validating",
                    "request_counts": {"completed": 0, "failed": 0, "total": 1},
                },
            )
        raise AssertionError(f"unexpected request: {request.url}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = get_adapter(BatchProvider.AZURE, http_client=client)
        await adapter.submit(
            built=[
                BuiltRequest(
                    body={"model": "gpt-4o-batch", "input": []},
                    custom_id="r1",
                    endpoint="/v1/responses",
                )
            ],
            credentials=ProviderCredentials(
                api_key="secret", base_url="https://r.openai.azure.com"
            ),
            endpoint="/v1/responses",
            model_id="gpt-4o-batch",
        )

    upload, create = captured
    assert upload.url.path == "/openai/v1/files"
    assert upload.headers["api-key"] == "secret"
    assert "authorization" not in {name.lower() for name in upload.headers}
    assert b'"url":"/v1/responses"' in upload.content
    create_body = json.loads(create.content)
    assert create_body["endpoint"] == "/v1/chat/completions"
    assert create_body["input_file_id"] == "file-in"
