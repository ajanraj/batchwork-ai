"""Azure OpenAI batch adapter."""

from __future__ import annotations

import os
from collections.abc import Mapping
from urllib.parse import urlsplit

import httpx

from batchwork._base_url import normalize_base_url
from batchwork.errors import BatchworkError
from batchwork.types import BatchProvider, ProviderCredentials

from .openai_compatible import OpenAICompatibleAdapter


def _is_azure_host(value: str) -> bool:
    hostname = urlsplit(value).hostname
    return hostname is not None and hostname.endswith(".openai.azure.com")


def _resolve_base_url(credentials: ProviderCredentials) -> str:
    configured = credentials.base_url
    if configured is None:
        resource = os.getenv("AZURE_RESOURCE_NAME")
        if resource:
            configured = f"https://{resource}.openai.azure.com/openai"
    if configured is None:
        raise BatchworkError(
            "batchwork: missing Azure OpenAI resource. Set AZURE_RESOURCE_NAME or pass `base_url`."
        )
    normalized = normalize_base_url(configured)
    if not _is_azure_host(normalized):
        return normalized
    # Accept the bare resource URL, its `/openai` URL, or its `/openai/v1` API
    # root — batch calls always need the full `/openai/v1` root.
    if normalized.endswith("/v1"):
        return normalized
    if normalized.endswith("/openai"):
        return f"{normalized}/v1"
    return f"{normalized}/openai/v1"


def _has_caller_auth(headers: Mapping[str, str]) -> bool:
    return any(name.lower() in {"api-key", "authorization"} for name in headers)


def _auth_headers(credentials: ProviderCredentials) -> Mapping[str, str]:
    if credentials.api_key:
        return {"api-key": credentials.api_key}
    if _has_caller_auth(credentials.headers):
        return {}
    key = os.getenv("AZURE_API_KEY") or os.getenv("AZURE_OPENAI_API_KEY")
    if key:
        return {"api-key": key}
    raise BatchworkError(
        "batchwork: missing Azure OpenAI API key. Set AZURE_API_KEY or pass `api_key`."
    )


def azure_adapter(http_client: httpx.AsyncClient | None) -> OpenAICompatibleAdapter:
    return OpenAICompatibleAdapter(
        BatchProvider.AZURE,
        http_client=http_client,
        default_base_url=None,
        env_var="AZURE_API_KEY",
        label="Azure OpenAI",
        auth_headers=_auth_headers,
        resolve_base_url=_resolve_base_url,
        normalize_endpoint=lambda endpoint: endpoint.removeprefix("/openai"),
        # Azure batch creation only accepts `/v1/chat/completions` for text
        # batches and, unlike OpenAI, does not validate JSONL line URLs against
        # it — so Responses input lines (`/v1/responses`) ride on this endpoint.
        batch_endpoint=lambda _: "/v1/chat/completions",
    )
