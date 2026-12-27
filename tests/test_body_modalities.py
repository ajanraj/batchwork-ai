"""Body builders for the image-edit, moderation, audio, and video modalities."""

import pytest

from batchwork.body import (
    build_image_edit_bodies,
    build_moderation_bodies,
    build_transcription_bodies,
    build_translation_bodies,
    build_video_bodies,
)
from batchwork.errors import BatchworkError, UnsupportedProviderError
from batchwork.types import (
    BatchImageEditRequest,
    BatchProvider,
    BatchTranscriptionRequest,
    BatchTranslationRequest,
    BatchVideoRequest,
)


def test_image_edit_openai_body_and_endpoint() -> None:
    built = build_image_edit_bodies(
        BatchProvider.OPENAI,
        "gpt-image-1",
        [
            BatchImageEditRequest(
                custom_id="edit-1",
                prompt="Make it blue.",
                images=[{"imageUrl": "https://a/one.png"}, {"file_id": "file-2"}],
                mask={"file_id": "mask-1"},
                n=2,
                size="1024x1024",
                provider_options={"openai": {"quality": "high"}},
            )
        ],
    )

    assert len(built) == 1
    assert built[0].endpoint == "/v1/images/edits"
    assert built[0].custom_id == "edit-1"
    assert built[0].body == {
        "images": [{"image_url": "https://a/one.png"}, {"file_id": "file-2"}],
        "model": "gpt-image-1",
        "prompt": "Make it blue.",
        "mask": {"file_id": "mask-1"},
        "n": 2,
        "size": "1024x1024",
        "quality": "high",
    }


def test_image_edit_xai_single_and_multiple_images() -> None:
    single = build_image_edit_bodies(
        BatchProvider.XAI,
        "grok-imagine-image",
        [{"prompt": "Edit.", "images": [{"imageUrl": "https://a/one.png"}], "n": 2}],
    )
    assert single[0].body == {
        "model": "grok-imagine-image",
        "prompt": "Edit.",
        "image": {"url": "https://a/one.png"},
        "n": 2,
    }

    multi = build_image_edit_bodies(
        BatchProvider.XAI,
        "grok-imagine-image",
        [
            {
                "prompt": "Edit.",
                "images": [
                    {"imageUrl": "https://a/one.png"},
                    {"fileId": "file-2"},
                ],
            }
        ],
    )
    assert multi[0].body == {
        "model": "grok-imagine-image",
        "prompt": "Edit.",
        "images": [{"url": "https://a/one.png"}, {"file_id": "file-2"}],
    }
    assert multi[0].endpoint == "/v1/images/edits"


@pytest.mark.parametrize(
    ("item", "message"),
    (
        (
            {
                "customId": "e1",
                "prompt": "x",
                "images": [{"imageUrl": "https://a/one.png"}],
                "mask": {"imageUrl": "https://a/mask.png"},
            },
            'batchwork: image-edit request "e1" has a `mask`, but xAI image edits '
            "do not support masks.",
        ),
        (
            {
                "customId": "e2",
                "prompt": "x",
                "images": [{"imageUrl": "https://a/one.png"}],
                "size": "1024x1024",
            },
            'batchwork: image-edit request "e2" has `size`, but xAI image edits take '
            "`providerOptions.xai.aspect_ratio` instead.",
        ),
        (
            {
                "customId": "e3",
                "prompt": "x",
                "images": [{"fileId": "file-1", "imageUrl": "https://a/one.png"}],
            },
            "batchwork: use exactly one non-empty fileId or imageUrl per image.",
        ),
    ),
)
def test_image_edit_xai_rejects_unsupported_shapes(item: dict[str, object], message: str) -> None:
    with pytest.raises(BatchworkError) as caught:
        build_image_edit_bodies(BatchProvider.XAI, "grok-imagine-image", [item])
    assert str(caught.value) == message


def test_image_edit_unsupported_provider_message() -> None:
    with pytest.raises(UnsupportedProviderError) as caught:
        build_image_edit_bodies(
            BatchProvider.ANTHROPIC,
            "claude",
            [{"prompt": "x", "images": [{"imageUrl": "https://a/one.png"}]}],
        )
    assert str(caught.value) == (
        'batchwork: provider "anthropic" does not offer batch image editing. '
        "Image edits are supported for: openai, xai."
    )


def test_moderation_openai_text_and_multimodal_bodies() -> None:
    text_only = build_moderation_bodies(
        BatchProvider.OPENAI,
        "omni-moderation-latest",
        [{"customId": "m1", "value": "hello"}],
    )
    assert text_only[0].endpoint == "/v1/moderations"
    assert text_only[0].body == {"input": "hello", "model": "omni-moderation-latest"}

    multimodal = build_moderation_bodies(
        BatchProvider.OPENAI,
        "omni-moderation-latest",
        [{"value": "hi", "imageUrls": ["https://a/one.png", "https://a/two.png"]}],
    )
    assert multimodal[0].body == {
        "input": [
            {"type": "text", "text": "hi"},
            {"type": "image_url", "image_url": {"url": "https://a/one.png"}},
            {"type": "image_url", "image_url": {"url": "https://a/two.png"}},
        ],
        "model": "omni-moderation-latest",
    }

    images_only = build_moderation_bodies(
        BatchProvider.OPENAI,
        "omni-moderation-latest",
        [{"imageUrls": ["https://a/one.png"]}],
    )
    assert images_only[0].body["input"] == [
        {"type": "image_url", "image_url": {"url": "https://a/one.png"}}
    ]


def test_moderation_requires_value_or_image_urls() -> None:
    with pytest.raises(BatchworkError) as caught:
        build_moderation_bodies(
            BatchProvider.OPENAI, "omni-moderation-latest", [{"customId": "m1"}]
        )
    assert str(caught.value) == ('batchwork: moderation request "m1" needs `value` or `imageUrls`.')


def test_moderation_mistral_body_and_image_rejection() -> None:
    built = build_moderation_bodies(
        BatchProvider.MISTRAL,
        "mistral-moderation-latest",
        [{"customId": "m1", "value": "hello"}],
    )
    assert built[0].body == {"input": "hello", "model": "mistral-moderation-latest"}
    assert built[0].endpoint == "/v1/moderations"

    with pytest.raises(BatchworkError) as caught:
        build_moderation_bodies(
            BatchProvider.MISTRAL,
            "mistral-moderation-latest",
            [{"customId": "m2", "value": "hi", "imageUrls": ["https://a/one.png"]}],
        )
    assert str(caught.value) == (
        'batchwork: moderation request "m2" has `imageUrls`, but Mistral moderation is text-only.'
    )


def test_moderation_unsupported_provider_message() -> None:
    with pytest.raises(UnsupportedProviderError) as caught:
        build_moderation_bodies(BatchProvider.GROQ, "model", [{"value": "hi"}])
    assert str(caught.value) == (
        'batchwork: provider "groq" does not offer batch moderation. '
        "Moderations are supported for: openai, mistral."
    )


@pytest.mark.parametrize(
    ("provider", "expected"),
    (
        (
            BatchProvider.GROQ,
            {"model": "whisper-large-v3", "url": "https://a/audio.mp3"},
        ),
        (
            BatchProvider.MISTRAL,
            {"file_url": "https://a/audio.mp3", "model": "voxtral-mini-latest"},
        ),
        (
            BatchProvider.TOGETHER,
            {"file": "https://a/audio.mp3", "model": "whisper-large-v3"},
        ),
    ),
)
def test_transcription_bodies_per_provider(
    provider: BatchProvider, expected: dict[str, object]
) -> None:
    model_id = "voxtral-mini-latest" if provider is BatchProvider.MISTRAL else "whisper-large-v3"
    built = build_transcription_bodies(
        provider,
        model_id,
        [BatchTranscriptionRequest(custom_id="t1", audio_url="https://a/audio.mp3")],
    )
    assert built[0].endpoint == "/v1/audio/transcriptions"
    assert built[0].custom_id == "t1"
    assert built[0].body == expected


def test_transcription_language_and_timestamp_granularities() -> None:
    groq = build_transcription_bodies(
        BatchProvider.GROQ,
        "whisper-large-v3",
        [
            BatchTranscriptionRequest(
                audio_url="https://a/audio.mp3",
                language="en",
                timestamp_granularities=["segment", "word"],
            )
        ],
    )
    assert groq[0].body == {
        "model": "whisper-large-v3",
        "url": "https://a/audio.mp3",
        "language": "en",
        "response_format": "verbose_json",
        "timestamp_granularities": ["segment", "word"],
    }

    mistral = build_transcription_bodies(
        BatchProvider.MISTRAL,
        "voxtral-mini-latest",
        [
            BatchTranscriptionRequest(
                audio_url="https://a/audio.mp3",
                timestamp_granularities=["segment"],
            )
        ],
    )
    assert mistral[0].body == {
        "file_url": "https://a/audio.mp3",
        "model": "voxtral-mini-latest",
        "timestamp_granularities": ["segment"],
    }


def test_transcription_defaults_merge_and_request_wins() -> None:
    built = build_transcription_bodies(
        BatchProvider.GROQ,
        "whisper-large-v3",
        [
            BatchTranscriptionRequest(
                audio_url="https://a/audio.mp3",
                language="fr",
                provider_options={"groq": {"prompt": "request"}},
            )
        ],
        {"language": "en", "providerOptions": {"groq": {"prompt": "default", "x": 1}}},
    )
    assert built[0].body["language"] == "fr"
    assert built[0].body["prompt"] == "request"
    assert built[0].body["x"] == 1


def test_transcription_unsupported_provider_message() -> None:
    with pytest.raises(UnsupportedProviderError) as caught:
        build_transcription_bodies(
            BatchProvider.OPENAI, "gpt-4o", [{"audioUrl": "https://a/a.mp3"}]
        )
    assert str(caught.value) == (
        'batchwork: provider "openai" does not offer batch transcription. '
        "Transcriptions are supported for: groq, mistral, together."
    )


def test_translation_bodies_and_endpoint() -> None:
    built = build_translation_bodies(
        BatchProvider.TOGETHER,
        "whisper-large-v3",
        [
            BatchTranslationRequest(
                audio_url="https://a/audio.mp3",
                timestamp_granularities=["word"],
            )
        ],
    )
    assert built[0].endpoint == "/v1/audio/translations"
    assert built[0].body == {
        "file": "https://a/audio.mp3",
        "model": "whisper-large-v3",
        "response_format": "verbose_json",
        "timestamp_granularities": ["word"],
    }


def test_translation_unsupported_provider_message() -> None:
    with pytest.raises(UnsupportedProviderError) as caught:
        build_translation_bodies(
            BatchProvider.MISTRAL, "voxtral", [{"audioUrl": "https://a/a.mp3"}]
        )
    assert str(caught.value) == (
        'batchwork: provider "mistral" does not offer batch translation. '
        "Translations are supported for: groq, together."
    )


def test_video_generation_body_and_endpoint() -> None:
    built = build_video_bodies(
        BatchProvider.XAI,
        "grok-imagine-video",
        [
            BatchVideoRequest(
                custom_id="v1",
                prompt="A timelapse.",
                duration=6,
                aspect_ratio="16:9",
                resolution="1280x720",
            )
        ],
    )
    assert built[0].endpoint == "/v1/videos/generations"
    assert built[0].body == {
        "model": "grok-imagine-video",
        "prompt": "A timelapse.",
        "duration": 6,
        "aspect_ratio": "16:9",
        "resolution": "720p",
    }


@pytest.mark.parametrize(
    ("resolution", "expected"),
    (("1280x720", "720p"), ("854x480", "480p"), ("640x480", "480p")),
)
def test_video_canonical_resolution_mapping(resolution: str, expected: str) -> None:
    built = build_video_bodies(
        BatchProvider.XAI,
        "grok-imagine-video",
        [{"prompt": "x", "resolution": resolution}],
    )
    assert built[0].body["resolution"] == expected


def test_video_unknown_canonical_resolution_is_rejected() -> None:
    with pytest.raises(BatchworkError, match="unrecognized resolution"):
        build_video_bodies(
            BatchProvider.XAI,
            "grok-imagine-video",
            [{"prompt": "x", "resolution": "1920x1080"}],
        )


def test_video_resolution_conflict_and_provider_option() -> None:
    with pytest.raises(BatchworkError, match="conflicts with provider"):
        build_video_bodies(
            BatchProvider.XAI,
            "grok-imagine-video",
            [
                {
                    "prompt": "x",
                    "resolution": "1280x720",
                    "providerOptions": {"xai": {"resolution": "480p"}},
                }
            ],
        )
    built = build_video_bodies(
        BatchProvider.XAI,
        "grok-imagine-video",
        [{"prompt": "x", "providerOptions": {"xai": {"resolution": "720p"}}}],
    )
    assert built[0].body["resolution"] == "720p"


def test_video_edit_and_extend_routing() -> None:
    edit = build_video_bodies(
        BatchProvider.XAI,
        "grok-imagine-video",
        [{"prompt": "x", "providerOptions": {"xai": {"videoUrl": "https://a/v.mp4"}}}],
    )
    assert edit[0].endpoint == "/v1/videos/edits"
    assert edit[0].body == {
        "model": "grok-imagine-video",
        "prompt": "x",
        "video": {"url": "https://a/v.mp4"},
    }

    extend = build_video_bodies(
        BatchProvider.XAI,
        "grok-imagine-video",
        [
            {
                "prompt": "x",
                "providerOptions": {"xai": {"mode": "extend-video", "videoUrl": "https://a/v.mp4"}},
            }
        ],
    )
    assert extend[0].endpoint == "/v1/videos/extensions"
    assert extend[0].body["video"] == {"url": "https://a/v.mp4"}

    reference = build_video_bodies(
        BatchProvider.XAI,
        "grok-imagine-video",
        [
            {
                "prompt": "x",
                "providerOptions": {
                    "xai": {"referenceImageUrls": ["https://a/1.png", "https://a/2.png"]}
                },
            }
        ],
    )
    assert reference[0].endpoint == "/v1/videos/generations"
    assert reference[0].body["reference_images"] == [
        {"url": "https://a/1.png"},
        {"url": "https://a/2.png"},
    ]


@pytest.mark.parametrize(
    ("item", "message"),
    (
        (
            {
                "customId": "v1",
                "prompt": "x",
                "duration": 5,
                "providerOptions": {"xai": {"videoUrl": "https://a/v.mp4"}},
            },
            "does not support custom duration",
        ),
        (
            {
                "customId": "v2",
                "prompt": "x",
                "aspectRatio": "16:9",
                "providerOptions": {"xai": {"videoUrl": "https://a/v.mp4"}},
            },
            "do not support custom aspect ratio",
        ),
        (
            {
                "customId": "v3",
                "prompt": "x",
                "providerOptions": {"xai": {"mode": "extend-video", "videoUrl": "https://a/v.mp4"}},
                "aspectRatio": "16:9",
            },
            "do not support custom aspect ratio",
        ),
        (
            {
                "customId": "v4",
                "prompt": "x",
                "providerOptions": {"xai": {"mode": "extend-video", "videoUrl": "https://a/v.mp4"}},
                "resolution": "1280x720",
            },
            "do not support custom resolution",
        ),
        (
            {
                "customId": "v5",
                "prompt": "x",
                "providerOptions": {"xai": {"mode": "edit-video"}},
            },
            "requires `providerOptions.xai.videoUrl`",
        ),
        (
            {
                "customId": "v6",
                "prompt": "x",
                "providerOptions": {"xai": {"mode": "reference-to-video"}},
            },
            "referenceImageUrls",
        ),
    ),
)
def test_video_strict_rejections(item: dict[str, object], message: str) -> None:
    with pytest.raises(BatchworkError, match=message):
        build_video_bodies(BatchProvider.XAI, "grok-imagine-video", [item])


@pytest.mark.parametrize(
    ("options", "field", "expected", "endpoint"),
    [
        ({"imageFileId": "file_photo"}, "image", {"file_id": "file_photo"}, "generations"),
        ({"videoFileId": "file_clip"}, "video", {"file_id": "file_clip"}, "edits"),
        (
            {"mode": "extend-video", "videoFileId": "file_clip"},
            "video",
            {"file_id": "file_clip"},
            "extensions",
        ),
        (
            {"referenceImageFileIds": ["file_photo"], "referenceImageUrls": ["https://a/1.png"]},
            "reference_images",
            [{"url": "https://a/1.png"}, {"file_id": "file_photo"}],
            "generations",
        ),
    ],
)
def test_xai_video_accepts_stored_files(
    options: dict[str, object], field: str, expected: object, endpoint: str
) -> None:
    (built,) = build_video_bodies(
        BatchProvider.XAI,
        "grok-imagine-video",
        [{"prompt": "pan", "providerOptions": {"xai": options}}],
        strict=True,
    )
    assert built.endpoint == f"/v1/videos/{endpoint}"
    assert built.body[field] == expected
    assert not options.keys() & built.body.keys()


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"videoUrl": "https://a/v.mp4", "videoFileId": "file_clip"}, "mutually exclusive"),
        (
            {"referenceImageUrls": ["https://a/a.png"] * 7, "referenceImageFileIds": ["file_1"]},
            "1 to 7",
        ),
        ({"mode": "generation", "videoFileId": "file_1"}, "incompatible"),
    ],
)
def test_xai_video_rejects_conflicting_inputs(options: dict[str, object], message: str) -> None:
    with pytest.raises(BatchworkError, match=message):
        build_video_bodies(
            BatchProvider.XAI,
            "grok-imagine-video",
            [{"prompt": "pan", "providerOptions": {"xai": options}}],
            strict=True,
        )


def test_video_image_url_and_unknown_options_pass_through() -> None:
    built = build_video_bodies(
        BatchProvider.XAI,
        "grok-imagine-video",
        [
            {
                "prompt": "x",
                "providerOptions": {"xai": {"imageUrl": "https://a/start.png", "customFlag": True}},
            }
        ],
    )
    assert built[0].body["image"] == {"url": "https://a/start.png"}
    assert built[0].body["customFlag"] is True


def test_video_defaults_merge_request_wins() -> None:
    built = build_video_bodies(
        BatchProvider.XAI,
        "grok-imagine-video",
        [BatchVideoRequest(prompt="x", duration=8)],
        {"duration": 4, "aspectRatio": "9:16"},
    )
    assert built[0].body["duration"] == 8
    assert built[0].body["aspect_ratio"] == "9:16"


def test_video_unsupported_provider_message() -> None:
    with pytest.raises(UnsupportedProviderError) as caught:
        build_video_bodies(BatchProvider.OPENAI, "sora", [{"prompt": "x"}])
    assert str(caught.value) == (
        'batchwork: provider "openai" does not offer batch video generation. '
        "Videos are supported for: xai."
    )


def test_duplicate_custom_id_rejected_for_new_builders() -> None:
    requests = [
        {"customId": "dup", "prompt": "x", "images": [{"imageUrl": "https://a/1.png"}]},
        {"customId": "dup", "prompt": "y", "images": [{"imageUrl": "https://a/2.png"}]},
    ]
    with pytest.raises(BatchworkError, match='duplicate customId "dup"'):
        build_image_edit_bodies(BatchProvider.OPENAI, "gpt-image-1", requests)

    with pytest.raises(BatchworkError, match='duplicate customId "dup"'):
        build_moderation_bodies(
            BatchProvider.OPENAI,
            "omni-moderation-latest",
            [{"customId": "dup", "value": "a"}, {"customId": "dup", "value": "b"}],
        )


def test_strict_rejects_non_mapping_provider_options() -> None:
    with pytest.raises(BatchworkError, match="string-keyed mapping"):
        build_transcription_bodies(
            BatchProvider.GROQ,
            "whisper-large-v3",
            [{"audioUrl": "https://a/a.mp3", "providerOptions": {"groq": "nope"}}],
            strict=True,
        )
