"""Adapter behavior for the 1.3.0 modalities (edits, moderation, audio, video)."""

import json

import httpx
import pytest

from batchwork.body import BuiltRequest
from batchwork.providers import get_adapter
from batchwork.providers.openai_compatible import together_adapter
from batchwork.providers.shared import (
    moderation_from_body,
    normalize_openai_result,
    segments_from_body,
    text_from_body,
)
from batchwork.types import BatchProvider, ProviderCredentials


def test_text_from_body_reads_top_level_transcription_text() -> None:
    assert text_from_body({"text": "hello world", "segments": []}) == "hello world"
    assert text_from_body({"output_text": "output"}) == "output"
    assert text_from_body({"choices": [{"message": {"content": "chat"}}]}) == "chat"
    assert text_from_body({"data": []}) is None


def test_segments_from_body_reads_timestamped_segments() -> None:
    body = {
        "text": "hello world",
        "segments": [
            {"text": "hello", "start": 0.0, "end": 1.2},
            {"text": "world", "start": 1.2, "end": 2.5},
            {"start": 3.0},
        ],
    }
    segments = segments_from_body(body)
    assert segments is not None
    assert [segment.text for segment in segments] == ["hello", "world"]
    assert segments[0].start_second == 0.0
    assert segments[0].end_second == 1.2
    assert segments[1].end_second == 2.5


def test_segments_from_body_requires_top_level_text() -> None:
    assert segments_from_body({"segments": [{"text": "x"}]}) is None
    assert segments_from_body({"text": "t"}) is None
    assert segments_from_body({"text": "t", "segments": []}) is None
    assert segments_from_body("nope") is None


def test_moderation_from_body_openai_flagged() -> None:
    body = {
        "results": [
            {
                "flagged": True,
                "categories": {"hate": True, "violence": False},
                "category_scores": {"hate": 0.9, "violence": 0.01},
            }
        ]
    }
    moderation = moderation_from_body(body)
    assert moderation is not None
    assert moderation.flagged is True
    assert moderation.categories == {"hate": True, "violence": False}
    assert moderation.category_scores == {"hate": 0.9, "violence": 0.01}


def test_moderation_from_body_falls_back_to_any_category() -> None:
    flagged = moderation_from_body({"results": [{"categories": {"self_harm": True}}]})
    assert flagged is not None and flagged.flagged is True

    clean = moderation_from_body({"results": [{"categories": {"self_harm": False}}]})
    assert clean is not None and clean.flagged is False


def test_moderation_from_body_requires_categories() -> None:
    assert moderation_from_body({"results": [{"flagged": True}]}) is None
    assert moderation_from_body({"results": []}) is None
    assert moderation_from_body({"text": "t"}) is None


def test_normalize_openai_result_populates_moderation_and_segments() -> None:
    moderation_result = normalize_openai_result(
        {
            "custom_id": "m1",
            "response": {
                "status_code": 200,
                "body": {
                    "results": [
                        {
                            "flagged": False,
                            "categories": {"hate": False},
                            "category_scores": {"hate": 0.001},
                        }
                    ]
                },
            },
        }
    )
    assert moderation_result.moderation is not None
    assert moderation_result.moderation.flagged is False

    transcription_result = normalize_openai_result(
        {
            "custom_id": "t1",
            "response": {
                "status_code": 200,
                "body": {
                    "text": "hello",
                    "segments": [{"text": "hello", "start": 0.0, "end": 1.0}],
                },
            },
        }
    )
    assert transcription_result.text == "hello"
    assert transcription_result.segments is not None
    assert transcription_result.segments[0].end_second == 1.0


@pytest.mark.asyncio
async def test_xai_submit_uses_per_line_endpoint() -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        if request.url.path == "/v1/files":
            return httpx.Response(200, json={"id": "file-in"})
        if request.url.path == "/v1/batches":
            return httpx.Response(
                200,
                json={"batch_id": "batch_1", "state": {"num_requests": 2, "num_pending": 2}},
            )
        raise AssertionError(f"unexpected request: {request.url}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        await get_adapter(BatchProvider.XAI, http_client=client).submit(
            built=[
                BuiltRequest(
                    body={"model": "grok-imagine-video", "prompt": "a"},
                    custom_id="gen",
                    endpoint="/v1/videos/generations",
                ),
                BuiltRequest(
                    body={
                        "model": "grok-imagine-video",
                        "prompt": "b",
                        "video": {"url": "https://a/v.mp4"},
                    },
                    custom_id="edit",
                    endpoint="/v1/videos/edits",
                ),
            ],
            credentials=ProviderCredentials(api_key="secret"),
            endpoint="/v1/videos/generations",
            model_id="grok-imagine-video",
        )

    assert b'"url":"/v1/videos/generations"' in captured[0].content
    assert b'"url":"/v1/videos/edits"' in captured[0].content


def test_xai_result_detects_video_completion() -> None:
    from batchwork.providers.xai import XAIAdapter

    adapter = XAIAdapter(None)
    video_result = adapter._result(
        {
            "batch_request_id": "v1",
            "batch_result": {
                "response": {
                    "video_get_video": {
                        "video": {
                            "url": "https://a/video.mp4",
                            "duration": 6.5,
                        }
                    }
                }
            },
        }
    )
    assert video_result.videos is not None
    assert video_result.videos[0].url == "https://a/video.mp4"
    assert video_result.videos[0].duration_seconds == 6.5
    assert video_result.images is None

    flat_result = adapter._result(
        {
            "batch_request_id": "v2",
            "batch_result": {
                "response": {"video_get_video": {"url": "https://a/flat.mp4", "duration": 3}}
            },
        }
    )
    assert flat_result.videos is not None
    assert flat_result.videos[0].url == "https://a/flat.mp4"

    image_result = adapter._result(
        {
            "batch_request_id": "i1",
            "batch_result": {
                "response": {"image_response": {"data": [{"url": "https://a/image.png"}]}}
            },
        }
    )
    assert image_result.videos is None
    assert image_result.images is not None
    assert image_result.images[0].url == "https://a/image.png"


@pytest.mark.asyncio
async def test_together_audio_lines_carry_file_method() -> None:
    captured_payloads: list[bytes] = []

    async def fake_uploader(client, base, headers, payload, purpose):
        captured_payloads.append(payload)
        return "file-in"

    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(
            200,
            json={
                "id": "batch_1",
                "status": "validating",
                "request_counts": {"completed": 0, "failed": 0, "total": 2},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = together_adapter(client)
        adapter._file_uploader = fake_uploader
        await adapter.submit(
            built=[
                BuiltRequest(
                    body={"file": "https://a/a.mp3", "model": "whisper-large-v3"},
                    custom_id="t1",
                    endpoint="/v1/audio/transcriptions",
                ),
                BuiltRequest(
                    body={"model": "m", "messages": []},
                    custom_id="c1",
                    endpoint="/v1/chat/completions",
                ),
            ],
            credentials=ProviderCredentials(api_key="secret"),
            endpoint="/v1/audio/transcriptions",
            model_id="whisper-large-v3",
        )

    lines = [json.loads(line) for line in captured_payloads[0].decode().splitlines()]
    assert lines[0] == {
        "custom_id": "t1",
        "body": {"file": "https://a/a.mp3", "model": "whisper-large-v3"},
        "method": "FILE",
    }
    assert lines[1] == {
        "custom_id": "c1",
        "body": {"model": "m", "messages": []},
    }
    assert captured[0].url.path == "/v1/batches"


@pytest.mark.asyncio
async def test_mistral_strips_model_per_line_and_sets_job_endpoint() -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        if request.url.path == "/v1/files":
            return httpx.Response(200, json={"id": "file-in"})
        if request.url.path == "/v1/batch/jobs":
            return httpx.Response(
                200,
                json={"id": "job_1", "status": "queued", "total_requests": 1},
            )
        raise AssertionError(f"unexpected request: {request.url}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = get_adapter(BatchProvider.MISTRAL, http_client=client)
        await adapter.submit(
            built=[
                BuiltRequest(
                    body={"input": "hello", "model": "mistral-moderation-latest"},
                    custom_id="m1",
                    endpoint="/v1/moderations",
                )
            ],
            credentials=ProviderCredentials(api_key="secret"),
            endpoint="/v1/moderations",
            model_id="mistral-moderation-latest",
        )

    upload = captured[0].content
    assert b'"input":"hello"' in upload
    assert b'"model"' not in upload
    create = json.loads(captured[1].content)
    assert create["endpoint"] == "/v1/moderations"
    assert create["model"] == "mistral-moderation-latest"


@pytest.mark.asyncio
async def test_mistral_transcription_job_endpoint() -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        if request.url.path == "/v1/files":
            return httpx.Response(200, json={"id": "file-in"})
        if request.url.path == "/v1/batch/jobs":
            return httpx.Response(200, json={"id": "job_1", "status": "queued"})
        raise AssertionError(f"unexpected request: {request.url}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = get_adapter(BatchProvider.MISTRAL, http_client=client)
        await adapter.submit(
            built=[
                BuiltRequest(
                    body={
                        "file_url": "https://a/a.mp3",
                        "model": "voxtral-mini-latest",
                    },
                    custom_id="t1",
                    endpoint="/v1/audio/transcriptions",
                )
            ],
            credentials=ProviderCredentials(api_key="secret"),
            endpoint="/v1/audio/transcriptions",
            model_id="voxtral-mini-latest",
        )

    upload = captured[0].content
    assert b'"file_url":"https://a/a.mp3"' in upload
    assert b'"model"' not in upload
    create = json.loads(captured[1].content)
    assert create["endpoint"] == "/v1/audio/transcriptions"
