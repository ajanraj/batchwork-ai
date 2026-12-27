from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

import batchwork
from batchwork.types import (
    AssistantMessage,
    BatchEmbeddingDefaults,
    BatchEmbeddingRequest,
    BatchImage,
    BatchProvider,
    BatchRef,
    BatchRequest,
    BatchRequestCounts,
    BatchResult,
    BatchResultError,
    BatchResultStatus,
    BatchSnapshot,
    BatchStatus,
    ImagePart,
    ModelKind,
    ModelSpec,
    ProviderCredentials,
    TextPart,
    ToolMessage,
    UserMessage,
    provider_from_ref,
    resolve_model,
)


def test_public_exports_are_explicit_and_resolvable() -> None:
    assert len(batchwork.__all__) == len(set(batchwork.__all__))
    assert all(hasattr(batchwork, name) for name in batchwork.__all__)


def test_request_requires_exactly_one_input() -> None:
    assert BatchRequest(prompt="hello").prompt == "hello"
    with pytest.raises(ValidationError, match="exactly one"):
        BatchRequest()
    with pytest.raises(ValidationError, match="exactly one"):
        BatchRequest(prompt="hello", messages=[UserMessage(content="world")])


def test_embedding_settings_are_typed_and_additive() -> None:
    request = BatchEmbeddingRequest(value="hello", dimensions=256)
    defaults = BatchEmbeddingDefaults(dimensions=128)

    assert request.dimensions == 256
    assert defaults.dimensions == 128
    with pytest.raises(ValidationError):
        BatchEmbeddingRequest(value="hello", dimensions=0)


def test_content_union_validates_unknown_discriminator() -> None:
    message = UserMessage(content=[TextPart(text="hello"), ImagePart(image="aGVsbG8=")])
    assert len(message.content) == 2
    with pytest.raises(ValidationError, match="union_tag_invalid"):
        UserMessage.model_validate({"content": [{"type": "unknown"}], "role": "user"})


def test_ai_sdk_seven_message_extensions_validate() -> None:
    assistant = AssistantMessage.model_validate(
        {
            "content": [
                {
                    "type": "tool-approval-request",
                    "approvalId": "approval_1",
                    "toolCallId": "call_1",
                    "isAutomatic": True,
                    "signature": "signed",
                },
                {
                    "type": "custom",
                    "kind": "openai.compaction",
                    "providerOptions": {
                        "openai": {"itemId": "cmp_1", "encryptedContent": "ciphertext"}
                    },
                },
            ],
            "role": "assistant",
        }
    )
    tool = ToolMessage.model_validate(
        {
            "content": [
                {
                    "type": "tool-result",
                    "toolCallId": "call_1",
                    "toolName": "read",
                    "output": {
                        "type": "content",
                        "providerOptions": {"anthropic": {"cacheControl": {"type": "ephemeral"}}},
                        "value": [
                            {
                                "type": "file",
                                "data": {"type": "text", "text": "file contents"},
                                "mediaType": "text/plain",
                            }
                        ],
                    },
                }
            ],
            "role": "tool",
        }
    )

    assert assistant.model_dump()["content"][0]["tool_call_id"] == "call_1"
    assert assistant.model_dump()["content"][1]["kind"] == "openai.compaction"
    assert tool.model_dump()["content"][0]["output"]["type"] == "content"


def test_result_error_and_image_invariants() -> None:
    error = BatchResultError(message="bad request")
    result = BatchResult(custom_id="a", status=BatchResultStatus.ERRORED, error=error)
    assert result.error == error
    assert BatchImage(data="aGVsbG8=", media_type="text/plain").url is None
    assert BatchImage(data="aGVsbG8=").media_type is None
    with pytest.raises(ValidationError, match="requires error"):
        BatchResult(custom_id="a", status=BatchResultStatus.ERRORED)
    both = BatchImage(data="x", media_type="image/png", url="https://example.com/a.png")
    assert both.data == "x" and both.url is not None
    with pytest.raises(ValidationError, match="at least one"):
        BatchImage()


def test_snapshot_rejects_naive_datetime() -> None:
    counts = BatchRequestCounts(total=1, completed=0, failed=0)
    with pytest.raises(ValidationError, match="timezone-aware"):
        BatchSnapshot(
            id="batch_1",
            provider=BatchProvider.OPENAI,
            status=BatchStatus.IN_PROGRESS,
            request_counts=counts,
            created_at=datetime(2026, 1, 1),
        )
    snapshot = BatchSnapshot(
        id="batch_1",
        provider=BatchProvider.OPENAI,
        status=BatchStatus.IN_PROGRESS,
        request_counts=counts,
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    assert snapshot.created_at is not None


def test_ref_provider_precedes_model() -> None:
    ref = BatchRef(id="batch_1", provider="xai", model="openai/gpt-5")
    assert provider_from_ref(ref) is BatchProvider.XAI
    assert resolve_model("gemini/gemini-2.5-pro").provider is BatchProvider.GOOGLE
    assert resolve_model("togetherai/meta-llama/test").provider is BatchProvider.TOGETHER
    assert resolve_model("xai/grok-4").kind is ModelKind.RESPONSES
    assert ModelSpec(provider=BatchProvider.XAI, model_id="grok-4").kind is ModelKind.RESPONSES


@pytest.mark.parametrize("model", (ProviderCredentials, BatchRef))
def test_routing_models_normalize_and_validate_base_url(model: type) -> None:
    arguments = {"id": "batch_1", "provider": "openai"} if model is BatchRef else {}

    value = model(**arguments, base_url="https://gateway.example.com/v1/")
    assert value.base_url == "https://gateway.example.com/v1"

    rejected = "https://user:super-secret@example.com/v1"
    with pytest.raises(ValidationError, match="absolute HTTPS") as caught:
        model(**arguments, base_url=rejected)

    for rendered in (
        str(caught.value),
        repr(caught.value),
        repr(caught.value.errors()),
        caught.value.json(),
    ):
        assert "super-secret" not in rendered
        assert rejected not in rendered
        assert "base_url" in rendered
        assert "absolute HTTPS" in rendered
    assert caught.value.errors()[0]["input"] == "<redacted>"


def test_batch_ref_model_validation_hides_sensitive_inputs() -> None:
    with pytest.raises(ValidationError, match="provide provider or model") as caught:
        BatchRef(id="batch_1", api_key="super-secret")

    for rendered in (
        str(caught.value),
        repr(caught.value),
        repr(caught.value.errors()),
        caught.value.json(),
    ):
        assert "super-secret" not in rendered
    assert caught.value.errors()[0]["input"] == "<redacted>"


def test_image_edit_request_image_refs_discriminate_by_field() -> None:
    request = batchwork.BatchImageEditRequest.model_validate(
        {
            "prompt": "edit",
            "images": [{"imageUrl": "https://a/one.png"}, {"file_id": "file-2"}],
            "mask": {"imageUrl": "https://a/mask.png"},
        }
    )
    assert isinstance(request.images[0], batchwork.BatchImageUrlRef)
    assert isinstance(request.images[1], batchwork.BatchImageFileRef)
    assert isinstance(request.mask, batchwork.BatchImageUrlRef)

    with pytest.raises(ValidationError):
        batchwork.BatchImageEditRequest.model_validate(
            {"prompt": "edit", "images": [{"unknown": "x"}]}
        )


def test_moderation_request_requires_value_or_image_urls() -> None:
    assert batchwork.BatchModerationRequest(value="hi").value == "hi"
    assert batchwork.BatchModerationRequest.model_validate(
        {"imageUrls": ["https://a/one.png"]}
    ).image_urls == ["https://a/one.png"]
    with pytest.raises(ValidationError, match=r"value.*imageUrls"):
        batchwork.BatchModerationRequest()


def test_provider_credentials_repr_excludes_secrets() -> None:
    credentials = ProviderCredentials(
        api_key="super-secret",
        base_url="https://gateway.example.com/v1",
        headers={"authorization": "super-secret"},
    )

    assert "super-secret" not in repr(credentials)
