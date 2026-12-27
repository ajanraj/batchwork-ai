"""HTTP, JSONL, credential, and result normalization helpers."""

from __future__ import annotations

import json
import os
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from datetime import UTC, datetime

import httpx

from batchwork._base_url import normalize_base_url
from batchwork._bounded_json import JsonSizeExceeded, encode_bounded_json
from batchwork._limits import (
    MAX_AGGREGATE_RESULTS_BYTES,
    MAX_PROVIDER_RESPONSE_BYTES,
    MAX_RESULT_RECORD_BYTES,
    MAX_UPLOAD_BYTES,
)
from batchwork._provider_failure import (
    ProviderFailure,
    ProviderFailureError,
    http_failure,
    protocol_failure,
    transport_failure,
)
from batchwork._typing import is_string_mapping
from batchwork.errors import BatchworkError, _LimitExceededError
from batchwork.types import (
    BatchImage,
    BatchLimits,
    BatchModeration,
    BatchProvider,
    BatchResult,
    BatchStatus,
    BatchTranscriptionSegment,
    BatchUsage,
    ProviderCredentials,
)

from ._environment import API_KEY_NAMES, api_key_variable


def api_key(credentials: ProviderCredentials, provider: BatchProvider, label: str) -> str:
    if credentials.api_key:
        return credentials.api_key
    value = os.getenv(api_key_variable(provider))
    if value:
        return value
    names = " or ".join(API_KEY_NAMES[provider])
    raise BatchworkError(f"batchwork: missing {label} API key. Set {names} or pass `api_key`.")


def base_url(credentials: ProviderCredentials, default: str) -> str:
    return normalize_base_url(credentials.base_url or default)


def merge_headers(defaults: Mapping[str, str], credentials: ProviderCredentials) -> dict[str, str]:
    return {**defaults, **credentials.headers}


def normalize_batch_status(
    value: object,
    statuses: Mapping[str, BatchStatus],
    *,
    provider_label: str,
    failure: ProviderFailure,
) -> BatchStatus:
    """Normalize a documented provider status or fail closed."""

    if not isinstance(value, str) or not value.strip():
        raise ProviderFailureError(
            f"batchwork: {provider_label} returned a missing or malformed batch status.",
            failure,
        )
    status = statuses.get(value.strip().casefold())
    if status is None:
        raise ProviderFailureError(
            f"batchwork: {provider_label} returned an unrecognized batch status.",
            failure,
        )
    return status


def max_upload_bytes(limits: BatchLimits | None) -> int:
    if limits is None or limits.max_upload_bytes is None:
        return MAX_UPLOAD_BYTES
    return limits.max_upload_bytes


def encode_jsonl(
    items: Sequence[Mapping[str, object]],
    limits: BatchLimits | None,
    *,
    max_line_bytes: int | None = None,
    validate_upload: Callable[[int], None] | None = None,
) -> bytes:
    maximum = max_upload_bytes(limits)
    payload = bytearray()
    try:
        for number, item in enumerate(items, 1):
            remaining = maximum - len(payload)
            line_limit = remaining if max_line_bytes is None else min(remaining, max_line_bytes)
            try:
                encoded = encode_bounded_json(item, line_limit)
            except JsonSizeExceeded as error:
                if line_limit < remaining:
                    raise _LimitExceededError(
                        f"batchwork: JSONL line {number} exceeds the {line_limit} byte limit. "
                        "Shorten the request before submitting."
                    ) from error
                raise
            if len(encoded) + 1 > remaining:
                raise JsonSizeExceeded(maximum, len(encoded) + 1)
            payload.extend(encoded)
            payload.append(ord("\n"))
    except JsonSizeExceeded as error:
        size = len(payload) + (error.known_size or maximum - len(payload) + 1)
        raise _LimitExceededError(
            f"batchwork: batch upload JSONL is at least {size} bytes, "
            f"exceeding the {maximum} byte limit."
        ) from error
    if validate_upload is not None:
        validate_upload(len(payload))
    return bytes(payload)


def encode_json(
    value: Mapping[str, object],
    limits: BatchLimits | None,
    *,
    validate_upload: Callable[[int], None] | None = None,
) -> bytes:
    maximum = max_upload_bytes(limits)
    try:
        payload = encode_bounded_json(value, maximum)
    except JsonSizeExceeded as error:
        size = error.known_size or maximum + 1
        raise _LimitExceededError(
            f"batchwork: batch upload payload is at least {size} bytes, "
            f"exceeding the {maximum} byte limit."
        ) from error
    if validate_upload is not None:
        validate_upload(len(payload))
    return payload


async def request(
    client: httpx.AsyncClient | None,
    method: str,
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    content: bytes | str | None = None,
    files: Mapping[str, tuple[str, bytes, str]] | None = None,
    data: Mapping[str, str] | None = None,
) -> httpx.Response:
    try:
        if client is None:
            async with httpx.AsyncClient() as owned:
                async with owned.stream(
                    method,
                    url,
                    headers=headers,
                    content=content,
                    files=files,
                    data=data,
                    follow_redirects=False,
                ) as streamed:
                    return await _bounded_response(streamed, method, url)
        else:
            async with client.stream(
                method,
                url,
                headers=headers,
                content=content,
                files=files,
                data=data,
                follow_redirects=False,
            ) as streamed:
                return await _bounded_response(streamed, method, url)
    except httpx.HTTPError as error:
        raise ProviderFailureError(
            "batchwork: provider request failed during transport.", transport_failure()
        ) from error


async def _bounded_response(response: httpx.Response, method: str, url: str) -> httpx.Response:
    _raise_for_provider_status(response, method, url)
    length = response.headers.get("content-length")
    if length is not None:
        try:
            oversized = int(length) > MAX_PROVIDER_RESPONSE_BYTES
        except ValueError:
            oversized = False
        if oversized:
            raise ProviderFailureError(
                "batchwork: provider response exceeded the safe byte limit.",
                protocol_failure(response),
            )
    content = bytearray()
    async for chunk in response.aiter_bytes(chunk_size=64 * 1024):
        if len(content) + len(chunk) > MAX_PROVIDER_RESPONSE_BYTES:
            raise ProviderFailureError(
                "batchwork: provider response exceeded the safe byte limit.",
                protocol_failure(response),
            )
        content.extend(chunk)
    # aiter_bytes() already decoded any content-encoding, so the rebuilt
    # response must not advertise the original encoding or stale length.
    headers = httpx.Headers(response.headers)
    headers.pop("content-encoding", None)
    headers.pop("content-length", None)
    return httpx.Response(
        response.status_code,
        headers=headers,
        content=bytes(content),
        request=response.request,
        extensions=response.extensions,
    )


@asynccontextmanager
async def stream_request(
    client: httpx.AsyncClient | None,
    method: str,
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
) -> AsyncGenerator[httpx.Response, None]:
    try:
        if client is None:
            async with httpx.AsyncClient() as owned:
                async with owned.stream(
                    method,
                    url,
                    headers=headers,
                    follow_redirects=False,
                ) as response:
                    _raise_for_provider_status(response, method, url)
                    yield response
            return

        async with client.stream(
            method,
            url,
            headers=headers,
            follow_redirects=False,
        ) as response:
            _raise_for_provider_status(response, method, url)
            yield response
    except httpx.HTTPError as error:
        raise ProviderFailureError(
            "batchwork: provider request failed during transport.", transport_failure()
        ) from error


async def request_json(
    client: httpx.AsyncClient | None,
    method: str,
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    content: bytes | str | None = None,
) -> dict[str, object]:
    response = await request(client, method, url, headers=headers, content=content)
    return response_json(response, method, url)


def response_json(response: httpx.Response, method: str, url: str) -> dict[str, object]:
    try:
        value = response.json()
    except ValueError as error:
        raise ProviderFailureError(
            f"batchwork: {method} {url} returned invalid JSON.", protocol_failure(response)
        ) from error
    if not isinstance(value, dict):
        raise ProviderFailureError(
            f"batchwork: {method} {url} returned a non-object JSON response.",
            protocol_failure(response),
        )
    return value


def _raise_for_provider_status(response: httpx.Response, method: str, url: str) -> None:
    if not 200 <= response.status_code < 300:
        raise ProviderFailureError(
            f"batchwork: {method} {url} failed with {response.status_code}", http_failure(response)
        )


async def jsonl(response: httpx.Response) -> AsyncIterator[dict[str, object]]:
    number = 0
    aggregate = 0
    pending = bytearray()
    length = response.headers.get("content-length")
    if length is not None:
        try:
            oversized = int(length) > MAX_AGGREGATE_RESULTS_BYTES
        except ValueError:
            oversized = False
        if oversized:
            raise BatchworkError("batchwork: provider result transport exceeded the safe limit.")
    async for chunk in response.aiter_bytes():
        for byte in chunk:
            aggregate += 1
            if aggregate > MAX_AGGREGATE_RESULTS_BYTES:
                raise BatchworkError(
                    "batchwork: provider result transport exceeded the safe limit."
                )
            if byte == ord("\n"):
                number += 1
                raw = bytes(pending).removesuffix(b"\r")
                pending.clear()
                if raw.strip():
                    yield _jsonl_object(raw, number)
                continue
            pending.append(byte)
            if len(pending) > MAX_RESULT_RECORD_BYTES:
                raise BatchworkError(
                    f"batchwork: provider result record at line {number + 1} exceeded "
                    "the safe limit."
                )
    if pending:
        number += 1
        yield _jsonl_object(bytes(pending).removesuffix(b"\r"), number)


def _jsonl_object(raw: bytes, number: int) -> dict[str, object]:
    try:
        decoded = raw.decode("utf-8")
        value = json.loads(decoded)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise BatchworkError(f"batchwork: malformed JSONL at line {number}.") from error
    if not isinstance(value, dict):
        raise BatchworkError(f"batchwork: malformed JSONL at line {number}: expected an object.")
    return value


def timestamp(value: object) -> datetime | None:
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, UTC)
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(UTC)
        except ValueError:
            return None
    return None


def _number(value: object) -> int | float | None:
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def text_from_body(value: object) -> str | None:
    if not is_string_mapping(value):
        return None
    choices = value.get("choices")
    if isinstance(choices, Sequence) and choices and is_string_mapping(choices[0]):
        choice = choices[0]
        message = choice.get("message")
        if is_string_mapping(message) and isinstance(message.get("content"), str):
            return str(message["content"])
        if isinstance(choice.get("text"), str):
            return str(choice["text"])
    output_text = value.get("output_text")
    if isinstance(output_text, str):
        return output_text
    direct_text = value.get("text")
    if isinstance(direct_text, str):
        return direct_text
    output = value.get("output")
    if isinstance(output, Sequence):
        parts: list[str] = []
        for item in output:
            if not is_string_mapping(item):
                continue
            content = item.get("content")
            if not isinstance(content, Sequence):
                continue
            for part in content:
                if is_string_mapping(part) and isinstance(part.get("text"), str):
                    part_text = part.get("text")
                    if isinstance(part_text, str):
                        parts.append(part_text)
        return "".join(parts) or None
    return None


def number_array(value: object) -> list[float] | None:
    if not isinstance(value, list) or not value:
        return None
    numbers: list[float] = []
    for item in value:
        if not isinstance(item, (int, float)) or isinstance(item, bool):
            return None
        numbers.append(float(item))
    return numbers


def embedding_from_body(value: object) -> list[float] | None:
    if not is_string_mapping(value):
        return None
    data = value.get("data")
    if not isinstance(data, Sequence) or not data or not is_string_mapping(data[0]):
        return None
    raw = data[0].get("embedding")
    return number_array(raw)


def images_from_body(value: object) -> list[BatchImage] | None:
    if not is_string_mapping(value):
        return None
    raw = value.get("data")
    if not isinstance(raw, Sequence):
        return None
    output_format = value.get("output_format", "png")
    media_type = "image/svg+xml" if output_format == "svg" else f"image/{output_format}"
    images: list[BatchImage] = []
    for item in raw:
        if not is_string_mapping(item):
            continue
        data = item.get("b64_json", item.get("base64"))
        url = item.get("url")
        if isinstance(data, str) or isinstance(url, str):
            images.append(
                BatchImage(
                    data=data if isinstance(data, str) else None,
                    media_type=media_type if isinstance(data, str) else None,
                    url=url if isinstance(url, str) else None,
                )
            )
    return images or None


def segments_from_body(value: object) -> list[BatchTranscriptionSegment] | None:
    """Read timestamped segments from a transcription-shaped response body."""

    if not is_string_mapping(value) or not isinstance(value.get("text"), str):
        return None
    raw = value.get("segments")
    if not isinstance(raw, Sequence):
        return None
    segments: list[BatchTranscriptionSegment] = []
    for item in raw:
        if not is_string_mapping(item):
            continue
        text = item.get("text")
        if not isinstance(text, str):
            continue
        segments.append(
            BatchTranscriptionSegment(
                text=text,
                start_second=_number(item.get("start")),
                end_second=_number(item.get("end")),
            )
        )
    return segments or None


def moderation_from_body(value: object) -> BatchModeration | None:
    """Read the verdict from a moderation-shaped response body."""

    if not is_string_mapping(value):
        return None
    raw = value.get("results")
    if not isinstance(raw, Sequence) or not raw or not is_string_mapping(raw[0]):
        return None
    first = raw[0]
    if not is_string_mapping(first):
        return None
    raw_categories = first.get("categories")
    categories = (
        {key: item for key, item in raw_categories.items() if isinstance(item, bool)}
        if is_string_mapping(raw_categories)
        else {}
    )
    if not categories:
        return None
    raw_scores = first.get("category_scores")
    category_scores = (
        {
            key: float(item)
            for key, item in raw_scores.items()
            if isinstance(item, (int, float)) and not isinstance(item, bool)
        }
        if is_string_mapping(raw_scores)
        else {}
    )
    flagged = first.get("flagged")
    if not isinstance(flagged, bool):
        flagged = any(categories.values())
    return BatchModeration(flagged=flagged, categories=categories, category_scores=category_scores)


def _token_count(value: object) -> int | None:
    # Optional usage metadata must not invalidate an otherwise usable response.
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def normalize_usage(
    input_count: object, output_count: object, total_count: object = None
) -> BatchUsage | None:
    input_tokens = _token_count(input_count)
    output_tokens = _token_count(output_count)
    total_tokens = _token_count(total_count)
    if input_tokens is None and output_tokens is None and total_tokens is None:
        return None
    if total_tokens is None and input_tokens is not None and output_tokens is not None:
        total_tokens = input_tokens + output_tokens
    return BatchUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
    )


def usage_from_body(value: object) -> BatchUsage | None:
    if not is_string_mapping(value):
        return None
    usage = value.get("usage")
    if not is_string_mapping(usage):
        return None
    return normalize_usage(
        usage.get("prompt_tokens", usage.get("input_tokens")),
        usage.get("completion_tokens", usage.get("output_tokens")),
        usage.get("total_tokens"),
    )


def normalize_openai_result(line: Mapping[str, object]) -> BatchResult:
    custom_id = line.get("custom_id") if isinstance(line.get("custom_id"), str) else ""
    top_error = line.get("error")
    if top_error:
        error = top_error if is_string_mapping(top_error) else {}
        nested_error = error.get("error")
        source = nested_error if is_string_mapping(nested_error) else error
        return BatchResult.model_validate(
            {
                "custom_id": custom_id,
                "status": "errored",
                "error": {
                    "message": source.get("message")
                    if isinstance(source.get("message"), str)
                    else "Request errored.",
                    "type": source.get("type") if isinstance(source.get("type"), str) else None,
                    "code": source.get("code"),
                },
                "response": top_error,
            }
        )
    response = line.get("response")
    response_map = response if is_string_mapping(response) else {}
    status_code = response_map.get("status_code")
    body = response_map.get("body")
    if isinstance(status_code, int) and 200 <= status_code < 300:
        return BatchResult.model_validate(
            {
                "custom_id": custom_id,
                "status": "succeeded",
                "response": body,
                "text": text_from_body(body),
                "embedding": embedding_from_body(body),
                "images": images_from_body(body),
                "moderation": moderation_from_body(body),
                "segments": segments_from_body(body),
                "usage": usage_from_body(body),
            }
        )
    body_map = body if is_string_mapping(body) else {}
    nested = body_map.get("error")
    source = nested if is_string_mapping(nested) else body_map
    return BatchResult.model_validate(
        {
            "custom_id": custom_id,
            "status": "errored",
            "response": body,
            "error": {
                "message": source.get("message")
                if isinstance(source.get("message"), str)
                else f"Request failed with status {status_code or 0}.",
                "type": source.get("type") if isinstance(source.get("type"), str) else None,
                "code": source.get("code"),
            },
        }
    )


async def upload_file(
    client: httpx.AsyncClient | None,
    url: str,
    headers: Mapping[str, str],
    payload: bytes,
    *,
    purpose: str | None = "batch",
    endpoint: str = "/files",
    file_name: str | None = None,
) -> str:
    data: dict[str, str] = {}
    if purpose is not None:
        data["purpose"] = purpose
    if file_name is not None:
        data["file_name"] = file_name
    response = await request(
        client,
        "POST",
        f"{url}{endpoint}",
        headers=headers,
        files={"file": ("batchwork.jsonl", payload, "application/jsonl")},
        data=data or None,
    )
    value = response_json(response, "POST", f"{url}{endpoint}")
    if not is_string_mapping(value) or not isinstance(value.get("id"), str):
        raise BatchworkError("batchwork: provider file upload returned no file id.")
    return str(value["id"])


async def stream_result_file(
    client: httpx.AsyncClient | None,
    url: str,
    headers: Mapping[str, str],
    file_id: str,
) -> AsyncIterator[BatchResult]:
    async with stream_request(
        client, "GET", f"{url}/files/{file_id}/content", headers=headers
    ) as response:
        async for line in jsonl(response):
            yield normalize_openai_result(line)
