"""Adapter-owned image generation and editing options."""

from __future__ import annotations

import re
from collections.abc import Mapping

from batchwork._serialization import _provider_options
from batchwork._typing import is_string_mapping
from batchwork.errors import (
    _LimitExceededError,
    _OptionConflictError,
    _ProviderOptionError,
    _UnsupportedSettingError,
)
from batchwork.types import BatchProvider

_GOOGLE_ASPECT_RATIOS = frozenset(
    {
        "1:1",
        "2:3",
        "3:2",
        "3:4",
        "4:3",
        "4:5",
        "5:4",
        "9:16",
        "16:9",
        "21:9",
        "1:4",
        "4:1",
        "1:8",
        "8:1",
    }
)
_XAI_ASPECT_RATIOS = frozenset(
    {
        "auto",
        "1:1",
        "2:3",
        "3:2",
        "3:4",
        "4:3",
        "9:16",
        "16:9",
        "2:1",
        "1:2",
        "19.5:9",
        "9:19.5",
        "20:9",
        "9:20",
        "21:9",
        "5:2",
    }
)
_OPENAI_GPT_SIZES = frozenset({"1024x1024", "1024x1536", "1536x1024"})
_OPENAI_DALLE_3_SIZES = frozenset({"1024x1024", "1024x1792", "1792x1024"})
_OPENAI_DALLE_2_SIZES = frozenset({"256x256", "512x512", "1024x1024"})
OPENAI_IMAGE_OPTIONS = {
    "background": "background",
    "complexity": "complexity",
    "frameCount": "frame_count",
    "frameDurationMs": "frame_duration_ms",
    "moderation": "moderation",
    "outputCompression": "output_compression",
    "outputFormat": "output_format",
    "quality": "quality",
    "style": "style",
    "svg": "svg",
    "user": "user",
}
_OPENAI_EDIT_ALIASES = {v: k for k, v in OPENAI_IMAGE_OPTIONS.items() if k != v}


def normalize_openai_edit_options(item: dict[str, object]) -> None:
    """Normalize a private copy of one edit or its defaults before merging the two."""
    options = _provider_options(item, BatchProvider.OPENAI)
    if not options:
        return
    for alias, key in _OPENAI_EDIT_ALIASES.items():
        if alias in options:
            if key in options:
                raise _OptionConflictError(
                    f'batchwork: specify either "{alias}" or "{key}" in provider options.'
                )
            options[key] = options.pop(alias)
    # Older clients put these settings in OpenAI options, which override the same row.
    for key in ("n", "size"):
        if key in options:
            item[key] = options.pop(key)
    item["provider_options"] = {"openai": options}


def _value(item: Mapping[str, object], snake: str) -> object | None:
    if snake in item:
        return item[snake]
    head, *tail = snake.split("_")
    return item.get(head + "".join(part.title() for part in tail))


def _allowed_options(provider: BatchProvider) -> frozenset[str]:
    return {
        BatchProvider.OPENAI: frozenset(OPENAI_IMAGE_OPTIONS),
        BatchProvider.GOOGLE: frozenset(
            {
                "googleSearch",
                "imageConfig",
                "mediaResolution",
                "responseModalities",
                "thinkingConfig",
            }
        ),
        BatchProvider.XAI: frozenset(
            {"aspect_ratio", "output_format", "quality", "resolution", "sync_mode", "user"}
        ),
    }[provider]


def image_count(item: Mapping[str, object]) -> int:
    n = item.get("n", 1)
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise _UnsupportedSettingError('batchwork: canonical setting "n" must be positive.')
    return n


def _validate_count(provider: BatchProvider, model_id: str, item: Mapping[str, object]) -> None:
    n = image_count(item)
    maximum = 1 if provider is BatchProvider.GOOGLE or model_id.startswith("dall-e-3") else 10
    if n > maximum:
        raise _LimitExceededError(
            f"batchwork: provider {provider.value} supports at most {maximum} generated "
            f"image{'s' if maximum != 1 else ''} per request."
        )


def _validate_openai_size(model_id: str, size: object, *, animated: bool) -> None:
    if size is None:
        return
    if model_id.startswith("dall-e-3"):
        valid = isinstance(size, str) and size in _OPENAI_DALLE_3_SIZES
    elif model_id.startswith("dall-e-2"):
        valid = isinstance(size, str) and size in _OPENAI_DALLE_2_SIZES
    elif size == "auto":
        return
    elif model_id.startswith("gpt-image-2"):
        match = re.fullmatch(r"([1-9][0-9]{0,3})x([1-9][0-9]{0,3})", str(size))
        valid = False
        if match:
            width, height = map(int, match.groups())
            # GIFs have a separate, model-dependent pixel budget across all frames.
            valid = width % 16 == height % 16 == 0 and (
                animated
                or (
                    max(width, height) <= min(3840, 3 * min(width, height))
                    and 655_360 <= width * height <= 8_294_400
                )
            )
    else:
        valid = isinstance(size, str) and size in _OPENAI_GPT_SIZES
    if not valid:
        raise _UnsupportedSettingError(
            f'batchwork: OpenAI model "{model_id}" does not support image size "{size}".'
        )


def _validate_canonical_settings(
    provider: BatchProvider,
    model_id: str,
    item: Mapping[str, object],
    options: Mapping[str, object],
) -> None:
    unsupported = {
        BatchProvider.OPENAI: ("aspect_ratio", "seed"),
        BatchProvider.GOOGLE: ("size",),
        BatchProvider.XAI: ("seed", "size"),
    }[provider]
    for setting in unsupported:
        if _value(item, setting) is not None:
            raise _UnsupportedSettingError(
                f'batchwork: provider "{provider.value}" does not support canonical '
                f'setting "{setting}" for image generation.'
            )

    aspect = _value(item, "aspect_ratio")
    if aspect is not None and provider is not BatchProvider.OPENAI:
        allowed = _GOOGLE_ASPECT_RATIOS if provider is BatchProvider.GOOGLE else _XAI_ASPECT_RATIOS
        if aspect not in allowed:
            raise _UnsupportedSettingError(
                f'batchwork: provider "{provider.value}" does not support image '
                f'aspect_ratio "{aspect}".'
            )
    if provider is BatchProvider.OPENAI:
        _validate_openai_size(
            model_id, item.get("size"), animated=options.get("outputFormat") == "gif"
        )

    image_config = options.get("imageConfig")
    if aspect is not None and (
        (provider is BatchProvider.XAI and "aspect_ratio" in options)
        or (
            provider is BatchProvider.GOOGLE
            and is_string_mapping(image_config)
            and "aspectRatio" in image_config
        )
    ):
        key = "aspect_ratio" if provider is BatchProvider.XAI else "imageConfig.aspectRatio"
        raise _OptionConflictError(
            f'batchwork: canonical setting "aspect_ratio" conflicts with provider option "{key}".'
        )


def _validate_svg_author(svg: object) -> None:
    if not is_string_mapping(svg) or set(svg) - {"model", "reasoning"}:
        raise _ProviderOptionError("batchwork: svg accepts only model and optional reasoning.")
    model = svg.get("model")
    if not isinstance(model, str) or not model.strip():
        raise _ProviderOptionError("batchwork: svg.model must be a non-empty model name.")
    reasoning = svg.get("reasoning")
    if reasoning is not None:
        if not is_string_mapping(reasoning) or set(reasoning) - {"effort"}:
            raise _ProviderOptionError("batchwork: svg.reasoning accepts only effort.")
        if reasoning.get("effort") not in (
            None,
            "none",
            "minimal",
            "low",
            "medium",
            "high",
            "xhigh",
            "max",
        ):
            raise _ProviderOptionError(
                "batchwork: svg.reasoning.effort must be none, minimal, low, medium, "
                "high, xhigh or max."
            )


def _validate_openai_options(
    model_id: str, item: Mapping[str, object], options: Mapping[str, object]
) -> None:
    formats = {"jpeg", "png", "webp"}
    if model_id.startswith("dall-e-3"):
        model_options = {"quality", "style", "user"}
        quality_values = {"hd", "standard"}
    elif model_id.startswith("dall-e-2"):
        model_options = {"user"}
        quality_values = set()
    else:
        model_options = {
            "background",
            "moderation",
            "outputCompression",
            "outputFormat",
            "quality",
            "user",
        }
        quality_values = {"auto", "high", "low", "medium"}
        if model_id.startswith(("gpt-image-2.5", "gpt-image-2.6")):
            quality_values.update({"xhigh", "max"})
        if model_id.startswith("gpt-image-2.6-"):
            model_options.update({"complexity", "frameCount", "frameDurationMs", "svg"})
            formats.update({"svg", "gif"})
    unsupported = sorted(set(options) - model_options)
    if unsupported:
        raise _ProviderOptionError(
            f'batchwork: provider option "{unsupported[0]}" is not supported by '
            f'OpenAI image model "{model_id}".'
        )
    for key, minimum, maximum in (
        ("outputCompression", 0, 100),
        ("frameCount", 2, 16),
        ("frameDurationMs", 20, 2000),
    ):
        if key not in options:
            continue
        value = options[key]
        if not isinstance(value, int) or isinstance(value, bool) or not minimum <= value <= maximum:
            raise _ProviderOptionError(
                f'batchwork: provider option "{key}" must be an integer '
                f"between {minimum} and {maximum}."
            )
        if key != "outputCompression" and options.get("outputFormat") != "gif":
            raise _ProviderOptionError(f'batchwork: {key} requires outputFormat="gif".')
    enum_options = {
        "background": {"auto", "opaque", "transparent"},
        "complexity": {"low", "medium", "high"},
        "moderation": {"auto", "low"},
        "outputFormat": formats,
        "quality": quality_values,
        "style": {"natural", "vivid"},
    }
    for key, allowed_values in enum_options.items():
        value = options.get(key)
        if value is not None and value not in allowed_values:
            allowed = ", ".join(sorted(allowed_values))
            raise _ProviderOptionError(
                f'batchwork: provider option "{key}" must be one of: {allowed}.'
            )
    output_format = options.get("outputFormat", "png")
    if "outputCompression" in options and output_format not in {"jpeg", "webp"}:
        raise _ProviderOptionError(
            'batchwork: provider option "outputCompression" requires '
            '"outputFormat" to be "jpeg" or "webp".'
        )
    if options.get("background") == "transparent" and output_format not in {"png", "webp"}:
        raise _ProviderOptionError(
            "batchwork: a transparent background requires PNG or WebP output."
        )
    if output_format == "svg" and item.get("n", 1) != 1:
        raise _ProviderOptionError("batchwork: SVG output requires n=1.")
    if "svg" in options:
        if output_format != "svg":
            raise _ProviderOptionError('batchwork: svg requires outputFormat="svg".')
        _validate_svg_author(options["svg"])
    if output_format == "gif" and item.get("mask") is not None:
        raise _ProviderOptionError("batchwork: GIF edits do not support a mask.")


def _validate_google_options(options: Mapping[str, object]) -> None:
    for key in ("googleSearch", "imageConfig", "thinkingConfig"):
        if key in options and not is_string_mapping(options[key]):
            raise _ProviderOptionError(f'batchwork: provider option "{key}" must be an object.')
    image_config = options.get("imageConfig")
    if is_string_mapping(image_config) and "aspectRatio" in image_config:
        aspect = image_config["aspectRatio"]
        if not isinstance(aspect, str) or aspect not in _GOOGLE_ASPECT_RATIOS:
            raise _ProviderOptionError(
                'batchwork: provider option "imageConfig.aspectRatio" is not supported by Google.'
            )
    if is_string_mapping(image_config) and "imageSize" in image_config:
        if image_config["imageSize"] not in ("512", "1K", "2K", "4K", "8K"):
            raise _ProviderOptionError(
                'batchwork: provider option "imageConfig.imageSize" must be 512, 1K, 2K, 4K, or 8K.'
            )
    if "mediaResolution" in options and options["mediaResolution"] not in {
        "MEDIA_RESOLUTION_LOW",
        "MEDIA_RESOLUTION_MEDIUM",
        "MEDIA_RESOLUTION_HIGH",
        "MEDIA_RESOLUTION_ULTRA_HIGH",
    }:
        raise _ProviderOptionError(
            'batchwork: provider option "mediaResolution" is not a supported Google value.'
        )
    if "responseModalities" in options:
        modalities = options["responseModalities"]
        if (
            not isinstance(modalities, list)
            or "IMAGE" not in modalities
            or any(value not in {"IMAGE", "TEXT"} for value in modalities)
        ):
            raise _ProviderOptionError(
                'batchwork: provider option "responseModalities" must contain only '
                '"IMAGE" and optional "TEXT".'
            )


def _validate_xai_options(options: Mapping[str, object]) -> None:
    if "sync_mode" in options and not isinstance(options["sync_mode"], bool):
        raise _ProviderOptionError('batchwork: provider option "sync_mode" must be a boolean.')
    if "aspect_ratio" in options and options["aspect_ratio"] not in _XAI_ASPECT_RATIOS:
        raise _ProviderOptionError(
            'batchwork: provider option "aspect_ratio" is not supported by xAI.'
        )
    enum_options = {
        "output_format": {"jpeg", "jpg", "png", "webp"},
        "quality": {"auto", "high", "low", "medium"},
        "resolution": {"1k", "2k"},
    }
    for key, allowed_values in enum_options.items():
        value = options.get(key)
        if value is not None and value not in allowed_values:
            allowed = ", ".join(sorted(allowed_values))
            raise _ProviderOptionError(
                f'batchwork: provider option "{key}" must be one of: {allowed}.'
            )


def validate_image_preflight(
    provider: BatchProvider,
    model_id: str,
    item: Mapping[str, object],
    options: Mapping[str, object],
) -> None:
    """Validate the selected adapter's image capability matrix."""
    unknown = sorted(set(options) - _allowed_options(provider))
    if unknown:
        raise _ProviderOptionError(
            f'batchwork: provider option "{unknown[0]}" is not supported for '
            f"{provider.value} image generation."
        )
    _validate_count(provider, model_id, item)
    _validate_canonical_settings(provider, model_id, item, options)

    string_options = {
        BatchProvider.OPENAI: {
            "background",
            "complexity",
            "moderation",
            "outputFormat",
            "quality",
            "style",
            "user",
        },
        BatchProvider.GOOGLE: {"mediaResolution"},
        BatchProvider.XAI: {"aspect_ratio", "output_format", "quality", "resolution", "user"},
    }[provider]
    for key in string_options:
        if key in options and not isinstance(options[key], str):
            raise _ProviderOptionError(f'batchwork: provider option "{key}" must be a string.')

    if provider is BatchProvider.OPENAI:
        _validate_openai_options(model_id, item, options)
    elif provider is BatchProvider.GOOGLE:
        _validate_google_options(options)
    else:
        _validate_xai_options(options)


def validate_openai_edit_preflight(
    model_id: str, item: Mapping[str, object], options: Mapping[str, object]
) -> None:
    conflicts = options.keys() & {"model", "prompt", "images", "mask"}
    if conflicts:
        key = min(conflicts)
        raise _OptionConflictError(
            f'batchwork: set "{key}" on the edit request, outside provider options.'
        )
    # Preserve native edit fields such as input_fidelity while checking shared image settings.
    common = {key: value for key, value in options.items() if key in OPENAI_IMAGE_OPTIONS}
    validate_image_preflight(BatchProvider.OPENAI, model_id, item, common)
    if options.get("markup") is not None and item.get("mask") is not None:
        raise _OptionConflictError("batchwork: use either a mask or markup for an OpenAI edit.")
    if options.get("outputFormat") in {"gif", "svg"}:
        if options.get("stream") or options.get("partial_images"):
            raise _ProviderOptionError("batchwork: GIF and SVG edits cannot stream partial images.")
        if options["outputFormat"] == "svg" and options.get("prompt_rewriter") is not None:
            raise _ProviderOptionError("batchwork: SVG edits do not support prompt_rewriter.")
