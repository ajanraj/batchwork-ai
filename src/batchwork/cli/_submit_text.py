"""Framework-neutral text submission workflow."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import click
from pydantic import TypeAdapter, ValidationError

from batchwork._limits import MAX_PROVIDER_OPTIONS_BYTES
from batchwork._text_validation import _text_endpoint_kind
from batchwork.body import (
    build_embedding_bodies,
    build_image_bodies,
    build_image_edit_bodies,
    build_moderation_bodies,
    build_text_bodies,
    build_transcription_bodies,
    build_translation_bodies,
    build_video_bodies,
    validate_request_count,
    wire_provider,
)
from batchwork.client import Batchwork
from batchwork.errors import (
    BatchworkError,
    MediaResolutionError,
    _LimitExceededError,
    _OptionConflictError,
    _ProviderOptionError,
    _UnsupportedSettingError,
)
from batchwork.job import BatchJob
from batchwork.media import DefaultMediaResolver
from batchwork.providers._capabilities import supports_batch_metadata
from batchwork.providers._environment import API_KEY_NAMES, BASE_URL_ENV, api_key_variable
from batchwork.providers.azure import has_caller_auth, resource_endpoint
from batchwork.types import (
    BatchDefaults,
    BatchEmbeddingDefaults,
    BatchImageDefaults,
    BatchImageEditDefaults,
    BatchLimits,
    BatchProvider,
    BatchTranscriptionDefaults,
    BatchTranslationDefaults,
    BatchVideoDefaults,
    JsonValue,
    LiteralToolChoice,
    ModelSpec,
    ProviderOptions,
    resolve_model,
)

from ._config import (
    ENVIRONMENT_NAME,
    SENSITIVE_HEADERS,
    ConfigError,
    ProviderConfig,
    load_config,
    normalize_base_url,
    registry_path,
    select_profile,
)
from ._contract import (
    ErrorDetail,
    ErrorEnvelope,
    Job,
    JobEnvelope,
    Modality,
    Recovery,
    serialize_envelope,
)
from ._failures import (
    CliFailure,
    CliUsageError,
    FailureContext,
    InterruptionRequested,
    TerminationRequested,
    provider_failure,
)
from ._human import human_error, human_job
from ._input import (
    load_embedding_requests,
    load_image_edit_requests,
    load_image_requests,
    load_moderation_requests,
    load_text_requests,
    load_transcription_requests,
    load_translation_requests,
    load_video_requests,
)
from ._registry import RegistryRoute, insert_job
from ._signals import interruptible_io
from ._state import OutputMode, RootOptions
from ._volume import WorkloadVolume, require_large_batch_authorization

_JOB_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_RECORD_ID = re.compile(r"^bw_[0-9a-f]{32}$")
_JSON_OBJECT = TypeAdapter(dict[str, JsonValue])
_active_submission_context: FailureContext | None = None


@dataclass(frozen=True, slots=True)
class ResolvedRoute:
    api_key: str | None
    base_url: str | None
    headers: dict[str, str]
    registry: RegistryRoute


@dataclass(frozen=True, slots=True)
class SubmissionResult:
    job: Job
    error: ErrorEnvelope | None = None


@dataclass(frozen=True, slots=True)
class SubmitTextOptions:
    source: Path
    model: str | None
    input_format: str | None
    name: str | None
    batch_metadata: Sequence[str]
    provider_options: str | None
    provider_options_file: Path | None
    allow_large_batch: bool
    base_url: str | None
    api_key_env: str | None
    header: Sequence[str]
    header_env: Sequence[str]
    system: str | None
    max_output_tokens: int | None
    temperature: float | None
    top_p: float | None
    top_k: int | None
    seed: int | None
    frequency_penalty: float | None
    presence_penalty: float | None
    stop: Sequence[str]
    tool_choice: LiteralToolChoice | None
    endpoint: str | None


@dataclass(frozen=True, slots=True)
class SubmitEmbeddingOptions:
    source: Path
    model: str | None
    input_format: str | None
    name: str | None
    batch_metadata: Sequence[str]
    provider_options: str | None
    provider_options_file: Path | None
    allow_large_batch: bool
    base_url: str | None
    api_key_env: str | None
    header: Sequence[str]
    header_env: Sequence[str]
    dimensions: int | None


@dataclass(frozen=True, slots=True)
class SubmitImageOptions:
    source: Path
    model: str | None
    input_format: str | None
    name: str | None
    batch_metadata: Sequence[str]
    provider_options: str | None
    provider_options_file: Path | None
    allow_large_batch: bool
    base_url: str | None
    api_key_env: str | None
    header: Sequence[str]
    header_env: Sequence[str]
    n: int | None
    aspect_ratio: str | None
    seed: int | None
    size: str | None


@dataclass(frozen=True, slots=True)
class SubmitImageEditOptions:
    source: Path
    model: str | None
    input_format: str | None
    name: str | None
    batch_metadata: Sequence[str]
    provider_options: str | None
    provider_options_file: Path | None
    allow_large_batch: bool
    base_url: str | None
    api_key_env: str | None
    header: Sequence[str]
    header_env: Sequence[str]
    n: int | None
    size: str | None


@dataclass(frozen=True, slots=True)
class SubmitModerationOptions:
    source: Path
    model: str | None
    input_format: str | None
    name: str | None
    batch_metadata: Sequence[str]
    provider_options: str | None
    provider_options_file: Path | None
    allow_large_batch: bool
    base_url: str | None
    api_key_env: str | None
    header: Sequence[str]
    header_env: Sequence[str]


@dataclass(frozen=True, slots=True)
class SubmitTranscriptionOptions:
    source: Path
    model: str | None
    input_format: str | None
    name: str | None
    batch_metadata: Sequence[str]
    provider_options: str | None
    provider_options_file: Path | None
    allow_large_batch: bool
    base_url: str | None
    api_key_env: str | None
    header: Sequence[str]
    header_env: Sequence[str]
    language: str | None
    timestamp_granularity: Sequence[str]


@dataclass(frozen=True, slots=True)
class SubmitTranslationOptions:
    source: Path
    model: str | None
    input_format: str | None
    name: str | None
    batch_metadata: Sequence[str]
    provider_options: str | None
    provider_options_file: Path | None
    allow_large_batch: bool
    base_url: str | None
    api_key_env: str | None
    header: Sequence[str]
    header_env: Sequence[str]
    timestamp_granularity: Sequence[str]


@dataclass(frozen=True, slots=True)
class SubmitVideoOptions:
    source: Path
    model: str | None
    input_format: str | None
    name: str | None
    batch_metadata: Sequence[str]
    provider_options: str | None
    provider_options_file: Path | None
    allow_large_batch: bool
    base_url: str | None
    api_key_env: str | None
    header: Sequence[str]
    header_env: Sequence[str]
    aspect_ratio: str | None
    duration: int | None
    resolution: str | None


_CommonSubmitOptions = (
    SubmitTextOptions
    | SubmitEmbeddingOptions
    | SubmitImageOptions
    | SubmitImageEditOptions
    | SubmitModerationOptions
    | SubmitTranscriptionOptions
    | SubmitTranslationOptions
    | SubmitVideoOptions
)


@dataclass(frozen=True, slots=True)
class _PreparedSubmission:
    profile_name: str | None
    spec: ModelSpec
    route: ResolvedRoute
    route_overridden: bool


def active_submission_signal_failure(*, interrupted: bool) -> CliFailure | None:
    context = _active_submission_context
    if context is None:
        return None
    return _unknown_submission_signal_failure(interrupted, context)


def _unknown_submission_signal_failure(
    interrupted: bool,
    context: FailureContext,
) -> CliFailure:
    action = "interrupted" if interrupted else "terminated"
    return CliFailure(
        ErrorEnvelope(
            error=ErrorDetail(
                code=action,
                category=action,
                message=(
                    f"Batch submission was {action} before provider acceptance could be "
                    "confirmed. Do not resubmit blindly; inspect the provider account first "
                    "because resubmission may duplicate work or cost."
                ),
                exit_code=130 if interrupted else 143,
                retryable=False,
                operation="submit",
                provider=context.provider,
                routing_fingerprint=context.routing_fingerprint,
                profile=context.profile,
                submission_outcome="unknown",
                recovery=Recovery(action="inspect_provider_account"),
            )
        )
    )


def _usage(message: str) -> click.UsageError:
    return click.UsageError(message)


def _reject_json_constant(value: str) -> object:
    raise ValueError(f"non-finite JSON number {value}")


def _environment_value(name: str, purpose: str) -> str:
    if not ENVIRONMENT_NAME.fullmatch(name):
        raise ConfigError(f'{purpose} environment variable name is invalid: "{name}".')
    value = os.environ.get(name)
    if not value:
        raise ConfigError(
            f'{purpose} environment variable "{name}" is missing or empty.',
            code="missing_environment_variable",
        )
    return value


def _normalized_base_url(value: str | None) -> str | None:
    return normalize_base_url(value, "--base-url")


def _key_value(values: Sequence[str], label: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for value in values:
        name, separator, item = value.partition("=")
        normalized = name.strip().lower()
        if not separator or not normalized or not item:
            raise _usage(f"{label} must use non-empty NAME=VALUE syntax; value omitted.")
        if normalized in parsed:
            raise _usage(f'Duplicate {label} name: "{name}".')
        parsed[normalized] = item
    return parsed


def resolve_route_descriptor(
    provider: BatchProvider,
    *,
    api_key_env: str | None,
    base_url: str | None,
    header: Sequence[str],
    header_env: Sequence[str],
    profile: ProviderConfig | None = None,
    legacy_route: bool = False,
) -> RegistryRoute:
    selected_base_url = (
        base_url
        if base_url is not None
        else profile.base_url
        if profile and profile.base_url is not None
        else os.environ.get(BASE_URL_ENV[provider])
    )
    normalized_base_url = _normalized_base_url(selected_base_url)
    if provider is BatchProvider.AZURE and normalized_base_url is None and not legacy_route:
        # Bind the record to the resource used at submission, even if the environment changes.
        try:
            normalized_base_url = resource_endpoint()
        except BatchworkError as error:
            raise ConfigError(str(error)) from error
    literal_headers = dict(profile.headers) if profile else {}
    header_variables = dict(profile.header_env) if profile else {}
    command_headers = _key_value(header, "--header")
    command_header_variables = _key_value(header_env, "--header-env")
    forbidden = SENSITIVE_HEADERS.intersection(command_headers)
    if forbidden:
        name = sorted(forbidden)[0]
        raise ConfigError(
            f'Header "{name}" may contain secrets; use --header-env.',
            code="secret_header_literal",
        )
    for name, value in command_headers.items():
        header_variables.pop(name, None)
        literal_headers[name] = value
    for name, variable in command_header_variables.items():
        literal_headers.pop(name, None)
        header_variables[name] = variable
    selected_key_env = api_key_env or (profile.api_key_env if profile else None)
    if selected_key_env is None:
        # 0.3.0 always used the primary Azure key, even with an Authorization header.
        if provider is BatchProvider.AZURE and legacy_route:
            selected_key_env = API_KEY_NAMES[provider][0]
        elif provider is not BatchProvider.AZURE or not has_caller_auth(header_variables):
            selected_key_env = api_key_variable(provider)
    descriptor = {
        "provider": provider.value,
        "base_url": normalized_base_url or "default",
        "api_key_env": selected_key_env,
        "headers": literal_headers,
        "header_env": header_variables,
    }
    canonical = json.dumps(
        descriptor, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode()
    return RegistryRoute(
        fingerprint=hashlib.sha256(canonical).hexdigest(),
        api_key_env=selected_key_env,
        base_url=normalized_base_url,
        headers=literal_headers,
        header_env=header_variables,
    )


def _resolve_route(
    provider: BatchProvider,
    *,
    api_key_env: str | None,
    base_url: str | None,
    header: Sequence[str],
    header_env: Sequence[str],
    profile: ProviderConfig | None = None,
) -> ResolvedRoute:
    route = resolve_route_descriptor(
        provider,
        api_key_env=api_key_env,
        base_url=base_url,
        header=header,
        header_env=header_env,
        profile=profile,
    )
    return resolve_registered_route(provider, route)


def resolve_registered_route(provider: BatchProvider, route: RegistryRoute) -> ResolvedRoute:
    base_url = normalize_base_url(route.base_url, "registered base URL")
    resolved_headers = dict(route.headers)
    for name, variable in route.header_env.items():
        resolved_headers[name] = _environment_value(variable, f'Header "{name}"')
    api_key = None
    if route.api_key_env is not None:
        api_key = _environment_value(route.api_key_env, "API key")
    elif provider is not BatchProvider.AZURE or not has_caller_auth(resolved_headers):
        raise ConfigError("The registered route has no credential. Check the saved job's profile.")
    return ResolvedRoute(api_key, base_url, resolved_headers, route)


def _parse_json_object(document: str, label: str) -> dict[str, JsonValue]:
    if len(document.encode()) > MAX_PROVIDER_OPTIONS_BYTES:
        raise CliUsageError(
            f"{label} exceeds the {MAX_PROVIDER_OPTIONS_BYTES} byte limit.",
            code="hard_limit_exceeded",
        )
    try:
        json.loads(document, parse_constant=_reject_json_constant)
        return _JSON_OBJECT.validate_json(document)
    except json.JSONDecodeError as error:
        raise _usage(f"{label} is not valid JSON: {error.msg}.") from error
    except ValidationError as error:
        raise _usage(f"{label} must be a JSON object containing valid JSON values.") from error
    except ValueError as error:
        raise _usage(f"{label} is not valid JSON: {error}.") from error


def _provider_options(
    provider: BatchProvider,
    inline: str | None,
    source: Path | None,
) -> ProviderOptions | None:
    if inline is not None and source is not None:
        raise _usage("--provider-options and --provider-options-file are mutually exclusive.")
    if source is not None:
        try:
            with source.open("rb") as stream:
                encoded = stream.read(MAX_PROVIDER_OPTIONS_BYTES + 1)
            if len(encoded) > MAX_PROVIDER_OPTIONS_BYTES:
                raise CliUsageError(
                    f"Provider options exceed the {MAX_PROVIDER_OPTIONS_BYTES} byte limit.",
                    code="hard_limit_exceeded",
                )
            document = encoded.decode("utf-8-sig")
        except click.UsageError:
            raise
        except (OSError, UnicodeError) as error:
            raise _usage(f'Could not read --provider-options-file "{source}": {error}.') from error
    elif inline is not None:
        document = inline
    else:
        return None
    selected = _parse_json_object(document, "Provider options")
    return {wire_provider(provider).value: selected}


def _metadata(values: Sequence[str]) -> dict[str, str] | None:
    parsed = _key_value(values, "--batch-metadata")
    return parsed or None


def _model_spec(model: str, endpoint: str | None) -> ModelSpec:
    try:
        resolved = resolve_model(model)
    except (BatchworkError, ValueError) as error:
        code = "hard_limit_exceeded" if isinstance(error, _LimitExceededError) else "usage_error"
        raise CliUsageError(str(error), code=code) from error
    if endpoint is None:
        return resolved
    try:
        kind = _text_endpoint_kind(wire_provider(resolved.provider), endpoint)
    except _UnsupportedSettingError as error:
        raise CliUsageError(
            str(error),
            code="unsupported_setting",
        ) from error
    return resolved.model_copy(update={"kind": kind})


def _defaults(
    *,
    provider_options: ProviderOptions | None,
    system: str | None,
    max_output_tokens: int | None,
    temperature: float | None,
    top_p: float | None,
    top_k: int | None,
    seed: int | None,
    frequency_penalty: float | None,
    presence_penalty: float | None,
    stop: Sequence[str],
    tool_choice: LiteralToolChoice | None,
) -> BatchDefaults:
    try:
        return BatchDefaults(
            provider_options=provider_options,
            system=system,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            seed=seed,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty,
            stop_sequences=list(stop) or None,
            tool_choice=tool_choice,
        )
    except ValidationError as error:
        raise _usage(
            f"Invalid text defaults: {error.errors(include_url=False)[0]['msg']}."
        ) from error


def _prepare_submission(
    root: RootOptions,
    options: _CommonSubmitOptions,
    *,
    modality: Modality,
    endpoint: str | None,
) -> _PreparedSubmission:
    loaded = load_config(root.config)
    profile_name, profile = select_profile(loaded, root.profile)
    selected_model = options.model or (profile.models.get(modality) if profile else None)
    if selected_model is None:
        raise _usage(f"--model is required for submit {modality}.")
    spec = _model_spec(selected_model, endpoint)
    if options.batch_metadata and not supports_batch_metadata(spec.provider):
        raise CliUsageError(
            f"Provider {spec.provider.value} does not support submission-level batch metadata.",
            code="unsupported_setting",
        )
    if options.name is not None and (
        not _JOB_NAME.fullmatch(options.name) or _RECORD_ID.fullmatch(options.name)
    ):
        raise _usage("--name must be 1-64 shell-safe characters and cannot be a record ID.")
    route = _resolve_route(
        spec.provider,
        api_key_env=options.api_key_env,
        base_url=options.base_url,
        header=options.header,
        header_env=options.header_env,
        profile=profile.providers.get(spec.provider) if profile else None,
    )
    route_overridden = bool(
        options.api_key_env or options.base_url or options.header or options.header_env
    )
    return _PreparedSubmission(profile_name, spec, route, route_overridden)


async def _submit_to_provider(
    submit: Callable[[], Awaitable[BatchJob]],
    context: FailureContext,
    *,
    input_errors: tuple[type[Exception], ...] = (),
) -> BatchJob:
    global _active_submission_context
    _active_submission_context = context
    try:
        async with interruptible_io():
            job = await submit()
    except (InterruptionRequested, TerminationRequested) as error:
        _active_submission_context = None
        raise _unknown_submission_signal_failure(
            isinstance(error, InterruptionRequested), context
        ) from None
    except _LimitExceededError as error:
        _active_submission_context = None
        raise CliUsageError(str(error), code="hard_limit_exceeded") from error
    except input_errors as error:
        _active_submission_context = None
        raise CliUsageError(str(error), code="input_validation_failed") from error
    except Exception as error:
        _active_submission_context = None
        failure = provider_failure(error, context, submission=True)
        if failure is None:
            raise
        raise failure from error
    _active_submission_context = None
    return job


def _accepted_submission_error(
    *,
    job: BatchJob,
    provider_reference: str,
    prepared: _PreparedSubmission,
    registry: Path,
    interruption: InterruptionRequested | TerminationRequested | None = None,
) -> ErrorEnvelope:
    if interruption is not None:
        interrupted = isinstance(interruption, InterruptionRequested)
        action = "interrupted" if interrupted else "terminated"
        code = action
        category = action
        message = (
            f"Batchwork was {action} after the provider accepted the batch. "
            "The remote job was not cancelled; resume with the direct reference."
        )
        exit_code = 130 if interrupted else 143
    else:
        code = "registry_write_failed_after_submit"
        category = "local_state"
        message = "The provider accepted the batch, but Batchwork could not record it locally."
        exit_code = 8
    return ErrorEnvelope(
        error=ErrorDetail(
            code=code,
            category=category,
            message=message,
            exit_code=exit_code,
            retryable=False,
            operation="submit",
            provider=job.provider,
            job=provider_reference,
            routing_fingerprint=prepared.route.registry.fingerprint,
            profile=prepared.profile_name,
            registry_path=str(registry),
            submission_outcome="accepted",
            partial_output=True,
            records_emitted=1,
            recovery=Recovery(
                action="resume_with_direct_reference",
                command=_direct_recovery_command(
                    provider_reference,
                    None if prepared.route_overridden else prepared.profile_name,
                    prepared.route.registry,
                ),
            ),
        )
    )


def _register_submission(
    root: RootOptions,
    *,
    name: str | None,
    prepared: _PreparedSubmission,
    job: BatchJob,
    modality: Modality,
) -> SubmissionResult:
    canonical_model = f"{prepared.spec.provider.value}/{prepared.spec.model_id}"
    provider_reference = f"{job.provider.value}:{job.id}"
    direct_job = Job(
        provider=job.provider,
        provider_job_id=job.id,
        provider_reference=provider_reference,
        routing_fingerprint=prepared.route.registry.fingerprint,
        modality=modality,
        model=canonical_model,
        profile=prepared.profile_name,
        status=job.status,
        request_counts=job.request_counts,
        provider_created_at=job.snapshot.created_at,
    )
    selected_registry_path = registry_path(root.registry)
    try:
        registered_job = insert_job(
            selected_registry_path,
            name=name,
            model=canonical_model,
            profile=prepared.profile_name,
            route=prepared.route.registry,
            snapshot=job.snapshot,
            registered_at=datetime.now(UTC),
            modality=modality,
        )
    except (InterruptionRequested, TerminationRequested) as error:
        return SubmissionResult(
            direct_job,
            _accepted_submission_error(
                job=job,
                provider_reference=provider_reference,
                prepared=prepared,
                registry=selected_registry_path,
                interruption=error,
            ),
        )
    except (OSError, sqlite3.Error):
        return SubmissionResult(
            direct_job,
            _accepted_submission_error(
                job=job,
                provider_reference=provider_reference,
                prepared=prepared,
                registry=selected_registry_path,
            ),
        )
    return SubmissionResult(registered_job)


async def submit_text(
    root: RootOptions,
    options: SubmitTextOptions,
) -> SubmissionResult:
    prepared = _prepare_submission(
        root,
        options,
        modality="text",
        endpoint=options.endpoint,
    )
    spec = prepared.spec
    route = prepared.route
    requests = load_text_requests(options.source, options.input_format)
    defaults = _defaults(
        provider_options=_provider_options(
            spec.provider, options.provider_options, options.provider_options_file
        ),
        system=options.system,
        max_output_tokens=options.max_output_tokens,
        temperature=options.temperature,
        top_p=options.top_p,
        top_k=options.top_k,
        seed=options.seed,
        frequency_penalty=options.frequency_penalty,
        presence_penalty=options.presence_penalty,
        stop=options.stop,
        tool_choice=options.tool_choice,
    )
    limits = BatchLimits()
    try:
        validate_request_count(requests, limits)
        built = build_text_bodies(
            spec.provider,
            spec.model_id,
            requests,
            defaults,
            limits,
            kind=spec.kind,
            strict=True,
        )
    except _ProviderOptionError as error:
        raise CliUsageError(str(error), code="provider_option_invalid") from error
    except _OptionConflictError as error:
        raise CliUsageError(str(error), code="option_conflict") from error
    except _UnsupportedSettingError as error:
        raise CliUsageError(str(error), code="unsupported_setting") from error
    except (BatchworkError, ValueError) as error:
        raise _usage(str(error)) from error
    require_large_batch_authorization(
        WorkloadVolume(requests=len(built)), authorized=options.allow_large_batch
    )

    def validate_upload_size(size: int) -> None:
        require_large_batch_authorization(
            WorkloadVolume(upload_bytes=size), authorized=options.allow_large_batch
        )

    submission_context = FailureContext(
        operation="submit",
        provider=spec.provider,
        routing_fingerprint=route.registry.fingerprint,
        profile=prepared.profile_name,
    )
    media_base_path = Path.cwd() if options.source == Path("-") else options.source.resolve().parent

    async def submit() -> BatchJob:
        async with Batchwork(
            media_resolver=DefaultMediaResolver(base_path=media_base_path)
        ) as client:
            return await client._submit_text_batch(
                model=spec,
                requests=requests,
                defaults=defaults,
                metadata=_metadata(options.batch_metadata),
                limits=limits,
                api_key=route.api_key,
                base_url=route.base_url,
                headers=route.headers,
                validate_upload=validate_upload_size,
            )

    job = await _submit_to_provider(
        submit,
        submission_context,
        input_errors=(MediaResolutionError,),
    )
    return _register_submission(
        root,
        name=options.name,
        prepared=prepared,
        job=job,
        modality="text",
    )


async def submit_embeddings(
    root: RootOptions,
    options: SubmitEmbeddingOptions,
) -> SubmissionResult:
    """Validate, submit, and durably identify one embedding batch."""
    prepared = _prepare_submission(
        root,
        options,
        modality="embeddings",
        endpoint=None,
    )
    spec = prepared.spec
    route = prepared.route
    requests = load_embedding_requests(options.source, options.input_format)
    try:
        defaults = BatchEmbeddingDefaults(
            dimensions=options.dimensions,
            provider_options=_provider_options(
                spec.provider, options.provider_options, options.provider_options_file
            ),
        )
    except ValidationError as error:
        raise _usage(
            f"Invalid embedding defaults: {error.errors(include_url=False)[0]['msg']}."
        ) from error
    limits = BatchLimits()
    try:
        validate_request_count(requests, limits)
        built = build_embedding_bodies(
            spec.provider,
            spec.model_id,
            requests,
            limits,
            defaults=defaults,
            strict=True,
        )
    except _ProviderOptionError as error:
        raise CliUsageError(str(error), code="provider_option_invalid") from error
    except _OptionConflictError as error:
        raise CliUsageError(str(error), code="option_conflict") from error
    except _UnsupportedSettingError as error:
        raise CliUsageError(str(error), code="unsupported_setting") from error
    except (BatchworkError, ValueError) as error:
        raise _usage(str(error)) from error
    require_large_batch_authorization(
        WorkloadVolume(requests=len(built)), authorized=options.allow_large_batch
    )

    def validate_upload_size(size: int) -> None:
        require_large_batch_authorization(
            WorkloadVolume(upload_bytes=size), authorized=options.allow_large_batch
        )

    submission_context = FailureContext(
        operation="submit",
        provider=spec.provider,
        routing_fingerprint=route.registry.fingerprint,
        profile=prepared.profile_name,
    )

    async def submit() -> BatchJob:
        async with Batchwork() as client:
            return await client._submit_embedding_batch(
                model=spec,
                requests=requests,
                defaults=defaults,
                metadata=_metadata(options.batch_metadata),
                limits=limits,
                api_key=route.api_key,
                base_url=route.base_url,
                headers=route.headers,
                validate_upload=validate_upload_size,
            )

    job = await _submit_to_provider(submit, submission_context)
    return _register_submission(
        root,
        name=options.name,
        prepared=prepared,
        job=job,
        modality="embeddings",
    )


async def submit_images(
    root: RootOptions,
    options: SubmitImageOptions,
) -> SubmissionResult:
    """Validate, submit, and durably identify one image-generation batch."""
    prepared = _prepare_submission(
        root,
        options,
        modality="images",
        endpoint=None,
    )
    spec = prepared.spec
    route = prepared.route
    requests = load_image_requests(options.source, options.input_format)
    try:
        defaults = BatchImageDefaults(
            n=options.n if options.n is not None else 1,
            aspect_ratio=options.aspect_ratio,
            provider_options=_provider_options(
                spec.provider, options.provider_options, options.provider_options_file
            ),
            seed=options.seed,
            size=options.size,
        )
    except ValidationError as error:
        raise _usage(
            f"Invalid image defaults: {error.errors(include_url=False)[0]['msg']}."
        ) from error
    limits = BatchLimits()
    try:
        validate_request_count(requests, limits)
        built = build_image_bodies(
            spec.provider,
            spec.model_id,
            requests,
            defaults,
            limits,
            strict=True,
        )
    except _ProviderOptionError as error:
        raise CliUsageError(str(error), code="provider_option_invalid") from error
    except _OptionConflictError as error:
        raise CliUsageError(str(error), code="option_conflict") from error
    except _UnsupportedSettingError as error:
        raise CliUsageError(str(error), code="unsupported_setting") from error
    except _LimitExceededError as error:
        raise CliUsageError(str(error), code="hard_limit_exceeded") from error
    except (BatchworkError, ValueError) as error:
        raise _usage(str(error)) from error
    requested_images = sum(
        request.n if request.n is not None else defaults.n for request in requests
    )
    require_large_batch_authorization(
        WorkloadVolume(requests=len(built), generated_images=requested_images),
        authorized=options.allow_large_batch,
    )

    def validate_upload_size(size: int) -> None:
        require_large_batch_authorization(
            WorkloadVolume(upload_bytes=size, generated_images=requested_images),
            authorized=options.allow_large_batch,
        )

    submission_context = FailureContext(
        operation="submit",
        provider=spec.provider,
        routing_fingerprint=route.registry.fingerprint,
        profile=prepared.profile_name,
    )

    async def submit() -> BatchJob:
        async with Batchwork() as client:
            return await client._submit_image_batch(
                model=spec,
                requests=requests,
                defaults=defaults,
                metadata=_metadata(options.batch_metadata),
                limits=limits,
                api_key=route.api_key,
                base_url=route.base_url,
                headers=route.headers,
                validate_upload=validate_upload_size,
            )

    job = await _submit_to_provider(submit, submission_context)
    return _register_submission(
        root,
        name=options.name,
        prepared=prepared,
        job=job,
        modality="images",
    )


def _timestamp_granularities(values: Sequence[str]) -> list[Literal["segment", "word"]] | None:
    if not values:
        return None
    granularities: list[Literal["segment", "word"]] = []
    for value in values:
        if value not in {"segment", "word"}:
            raise _usage('--timestamp-granularity must be "segment" or "word".')
        granularities.append(value)
    return granularities


async def submit_image_edits(
    root: RootOptions,
    options: SubmitImageEditOptions,
) -> SubmissionResult:
    """Validate, submit, and durably identify one image-edit batch."""
    prepared = _prepare_submission(
        root,
        options,
        modality="image-edits",
        endpoint=None,
    )
    spec = prepared.spec
    route = prepared.route
    requests = load_image_edit_requests(options.source, options.input_format)
    try:
        defaults = BatchImageEditDefaults(
            n=options.n if options.n is not None else 1,
            provider_options=_provider_options(
                spec.provider, options.provider_options, options.provider_options_file
            ),
            size=options.size,
        )
    except ValidationError as error:
        raise _usage(
            f"Invalid image edit defaults: {error.errors(include_url=False)[0]['msg']}."
        ) from error
    limits = BatchLimits()
    try:
        validate_request_count(requests, limits)
        built = build_image_edit_bodies(
            spec.provider,
            spec.model_id,
            requests,
            defaults,
            limits,
            strict=True,
        )
    except _ProviderOptionError as error:
        raise CliUsageError(str(error), code="provider_option_invalid") from error
    except _OptionConflictError as error:
        raise CliUsageError(str(error), code="option_conflict") from error
    except _UnsupportedSettingError as error:
        raise CliUsageError(str(error), code="unsupported_setting") from error
    except _LimitExceededError as error:
        raise CliUsageError(str(error), code="hard_limit_exceeded") from error
    except (BatchworkError, ValueError) as error:
        raise _usage(str(error)) from error
    requested_images = sum(
        request.n if request.n is not None else defaults.n for request in requests
    )
    require_large_batch_authorization(
        WorkloadVolume(requests=len(built), generated_images=requested_images),
        authorized=options.allow_large_batch,
    )

    def validate_upload_size(size: int) -> None:
        require_large_batch_authorization(
            WorkloadVolume(upload_bytes=size, generated_images=requested_images),
            authorized=options.allow_large_batch,
        )

    submission_context = FailureContext(
        operation="submit",
        provider=spec.provider,
        routing_fingerprint=route.registry.fingerprint,
        profile=prepared.profile_name,
    )
    media_base_path = Path.cwd() if options.source == Path("-") else options.source.resolve().parent

    async def submit() -> BatchJob:
        async with Batchwork(
            media_resolver=DefaultMediaResolver(base_path=media_base_path)
        ) as client:
            return await client._submit_image_edit_batch(
                model=spec,
                requests=requests,
                defaults=defaults,
                metadata=_metadata(options.batch_metadata),
                limits=limits,
                api_key=route.api_key,
                base_url=route.base_url,
                headers=route.headers,
                validate_upload=validate_upload_size,
            )

    job = await _submit_to_provider(
        submit,
        submission_context,
        input_errors=(MediaResolutionError,),
    )
    return _register_submission(
        root,
        name=options.name,
        prepared=prepared,
        job=job,
        modality="image-edits",
    )


async def submit_moderations(
    root: RootOptions,
    options: SubmitModerationOptions,
) -> SubmissionResult:
    """Validate, submit, and durably identify one moderation batch."""
    prepared = _prepare_submission(
        root,
        options,
        modality="moderations",
        endpoint=None,
    )
    spec = prepared.spec
    route = prepared.route
    requests = load_moderation_requests(options.source, options.input_format)
    provider_options = _provider_options(
        spec.provider, options.provider_options, options.provider_options_file
    )
    if provider_options is not None:
        requests = [
            request.model_copy(
                update={
                    "provider_options": {
                        **(request.provider_options or {}),
                        spec.provider.value: {
                            **provider_options.get(spec.provider.value, {}),
                            **(request.provider_options or {}).get(spec.provider.value, {}),
                        },
                    }
                }
            )
            for request in requests
        ]
    limits = BatchLimits()
    try:
        validate_request_count(requests, limits)
        built = build_moderation_bodies(
            spec.provider,
            spec.model_id,
            requests,
            limits,
            strict=True,
        )
    except _ProviderOptionError as error:
        raise CliUsageError(str(error), code="provider_option_invalid") from error
    except _OptionConflictError as error:
        raise CliUsageError(str(error), code="option_conflict") from error
    except _UnsupportedSettingError as error:
        raise CliUsageError(str(error), code="unsupported_setting") from error
    except (BatchworkError, ValueError) as error:
        raise _usage(str(error)) from error
    require_large_batch_authorization(
        WorkloadVolume(requests=len(built)), authorized=options.allow_large_batch
    )

    def validate_upload_size(size: int) -> None:
        require_large_batch_authorization(
            WorkloadVolume(upload_bytes=size), authorized=options.allow_large_batch
        )

    submission_context = FailureContext(
        operation="submit",
        provider=spec.provider,
        routing_fingerprint=route.registry.fingerprint,
        profile=prepared.profile_name,
    )

    async def submit() -> BatchJob:
        async with Batchwork() as client:
            return await client._submit_moderation_batch(
                model=spec,
                requests=requests,
                metadata=_metadata(options.batch_metadata),
                limits=limits,
                api_key=route.api_key,
                base_url=route.base_url,
                headers=route.headers,
                validate_upload=validate_upload_size,
            )

    job = await _submit_to_provider(submit, submission_context)
    return _register_submission(
        root,
        name=options.name,
        prepared=prepared,
        job=job,
        modality="moderations",
    )


async def submit_transcriptions(
    root: RootOptions,
    options: SubmitTranscriptionOptions,
) -> SubmissionResult:
    """Validate, submit, and durably identify one transcription batch."""
    prepared = _prepare_submission(
        root,
        options,
        modality="transcriptions",
        endpoint=None,
    )
    spec = prepared.spec
    route = prepared.route
    requests = load_transcription_requests(options.source, options.input_format)
    try:
        defaults = BatchTranscriptionDefaults(
            language=options.language,
            provider_options=_provider_options(
                spec.provider, options.provider_options, options.provider_options_file
            ),
            timestamp_granularities=_timestamp_granularities(options.timestamp_granularity),
        )
    except ValidationError as error:
        raise _usage(
            f"Invalid transcription defaults: {error.errors(include_url=False)[0]['msg']}."
        ) from error
    limits = BatchLimits()
    try:
        validate_request_count(requests, limits)
        built = build_transcription_bodies(
            spec.provider,
            spec.model_id,
            requests,
            defaults,
            limits,
            strict=True,
        )
    except _ProviderOptionError as error:
        raise CliUsageError(str(error), code="provider_option_invalid") from error
    except _OptionConflictError as error:
        raise CliUsageError(str(error), code="option_conflict") from error
    except _UnsupportedSettingError as error:
        raise CliUsageError(str(error), code="unsupported_setting") from error
    except (BatchworkError, ValueError) as error:
        raise _usage(str(error)) from error
    require_large_batch_authorization(
        WorkloadVolume(requests=len(built)), authorized=options.allow_large_batch
    )

    def validate_upload_size(size: int) -> None:
        require_large_batch_authorization(
            WorkloadVolume(upload_bytes=size), authorized=options.allow_large_batch
        )

    submission_context = FailureContext(
        operation="submit",
        provider=spec.provider,
        routing_fingerprint=route.registry.fingerprint,
        profile=prepared.profile_name,
    )
    media_base_path = Path.cwd() if options.source == Path("-") else options.source.resolve().parent

    async def submit() -> BatchJob:
        async with Batchwork(
            media_resolver=DefaultMediaResolver(base_path=media_base_path)
        ) as client:
            return await client._submit_transcription_batch(
                model=spec,
                requests=requests,
                defaults=defaults,
                metadata=_metadata(options.batch_metadata),
                limits=limits,
                api_key=route.api_key,
                base_url=route.base_url,
                headers=route.headers,
                validate_upload=validate_upload_size,
            )

    job = await _submit_to_provider(
        submit,
        submission_context,
        input_errors=(MediaResolutionError,),
    )
    return _register_submission(
        root,
        name=options.name,
        prepared=prepared,
        job=job,
        modality="transcriptions",
    )


async def submit_translations(
    root: RootOptions,
    options: SubmitTranslationOptions,
) -> SubmissionResult:
    """Validate, submit, and durably identify one translation batch."""
    prepared = _prepare_submission(
        root,
        options,
        modality="translations",
        endpoint=None,
    )
    spec = prepared.spec
    route = prepared.route
    requests = load_translation_requests(options.source, options.input_format)
    try:
        defaults = BatchTranslationDefaults(
            provider_options=_provider_options(
                spec.provider, options.provider_options, options.provider_options_file
            ),
            timestamp_granularities=_timestamp_granularities(options.timestamp_granularity),
        )
    except ValidationError as error:
        raise _usage(
            f"Invalid translation defaults: {error.errors(include_url=False)[0]['msg']}."
        ) from error
    limits = BatchLimits()
    try:
        validate_request_count(requests, limits)
        built = build_translation_bodies(
            spec.provider,
            spec.model_id,
            requests,
            defaults,
            limits,
            strict=True,
        )
    except _ProviderOptionError as error:
        raise CliUsageError(str(error), code="provider_option_invalid") from error
    except _OptionConflictError as error:
        raise CliUsageError(str(error), code="option_conflict") from error
    except _UnsupportedSettingError as error:
        raise CliUsageError(str(error), code="unsupported_setting") from error
    except (BatchworkError, ValueError) as error:
        raise _usage(str(error)) from error
    require_large_batch_authorization(
        WorkloadVolume(requests=len(built)), authorized=options.allow_large_batch
    )

    def validate_upload_size(size: int) -> None:
        require_large_batch_authorization(
            WorkloadVolume(upload_bytes=size), authorized=options.allow_large_batch
        )

    submission_context = FailureContext(
        operation="submit",
        provider=spec.provider,
        routing_fingerprint=route.registry.fingerprint,
        profile=prepared.profile_name,
    )
    media_base_path = Path.cwd() if options.source == Path("-") else options.source.resolve().parent

    async def submit() -> BatchJob:
        async with Batchwork(
            media_resolver=DefaultMediaResolver(base_path=media_base_path)
        ) as client:
            return await client._submit_translation_batch(
                model=spec,
                requests=requests,
                defaults=defaults,
                metadata=_metadata(options.batch_metadata),
                limits=limits,
                api_key=route.api_key,
                base_url=route.base_url,
                headers=route.headers,
                validate_upload=validate_upload_size,
            )

    job = await _submit_to_provider(
        submit,
        submission_context,
        input_errors=(MediaResolutionError,),
    )
    return _register_submission(
        root,
        name=options.name,
        prepared=prepared,
        job=job,
        modality="translations",
    )


async def submit_videos(
    root: RootOptions,
    options: SubmitVideoOptions,
) -> SubmissionResult:
    """Validate, submit, and durably identify one video-generation batch."""
    prepared = _prepare_submission(
        root,
        options,
        modality="videos",
        endpoint=None,
    )
    spec = prepared.spec
    route = prepared.route
    requests = load_video_requests(options.source, options.input_format)
    try:
        defaults = BatchVideoDefaults(
            aspect_ratio=options.aspect_ratio,
            duration=options.duration,
            provider_options=_provider_options(
                spec.provider, options.provider_options, options.provider_options_file
            ),
            resolution=options.resolution,
        )
    except ValidationError as error:
        raise _usage(
            f"Invalid video defaults: {error.errors(include_url=False)[0]['msg']}."
        ) from error
    limits = BatchLimits()
    try:
        validate_request_count(requests, limits)
        built = build_video_bodies(
            spec.provider,
            spec.model_id,
            requests,
            defaults,
            limits,
            strict=True,
        )
    except _ProviderOptionError as error:
        raise CliUsageError(str(error), code="provider_option_invalid") from error
    except _OptionConflictError as error:
        raise CliUsageError(str(error), code="option_conflict") from error
    except _UnsupportedSettingError as error:
        raise CliUsageError(str(error), code="unsupported_setting") from error
    except _LimitExceededError as error:
        raise CliUsageError(str(error), code="hard_limit_exceeded") from error
    except (BatchworkError, ValueError) as error:
        raise _usage(str(error)) from error
    require_large_batch_authorization(
        WorkloadVolume(requests=len(built), generated_videos=len(requests)),
        authorized=options.allow_large_batch,
    )

    def validate_upload_size(size: int) -> None:
        require_large_batch_authorization(
            WorkloadVolume(upload_bytes=size, generated_videos=len(requests)),
            authorized=options.allow_large_batch,
        )

    submission_context = FailureContext(
        operation="submit",
        provider=spec.provider,
        routing_fingerprint=route.registry.fingerprint,
        profile=prepared.profile_name,
    )

    async def submit() -> BatchJob:
        async with Batchwork() as client:
            return await client._submit_video_batch(
                model=spec,
                requests=requests,
                defaults=defaults,
                metadata=_metadata(options.batch_metadata),
                limits=limits,
                api_key=route.api_key,
                base_url=route.base_url,
                headers=route.headers,
                validate_upload=validate_upload_size,
            )

    job = await _submit_to_provider(submit, submission_context)
    return _register_submission(
        root,
        name=options.name,
        prepared=prepared,
        job=job,
        modality="videos",
    )


def recovery_route_args(route: RegistryRoute) -> list[str]:
    # Replaying a route must not add credentials from a different default profile.
    args = ["--no-profile"]
    if route.api_key_env is not None:
        args.extend(["--api-key-env", route.api_key_env])
    if route.base_url:
        args.extend(["--base-url", route.base_url])
    for name, variable in sorted(route.header_env.items()):
        args.extend(["--header-env", f"{name}={variable}"])
    return args


def _direct_recovery_command(
    provider_reference: str,
    profile: str | None,
    route: RegistryRoute,
) -> list[str]:
    command = ["batchwork"]
    if profile:
        command.extend(["--profile", profile])
    command.extend(["status", provider_reference])
    if not profile:
        command.extend(recovery_route_args(route))
    return command


def render_job(job: Job, mode: OutputMode, *, color: bool = False) -> str:
    if mode in {OutputMode.JSON, OutputMode.JSONL}:
        return serialize_envelope(JobEnvelope(job=job))
    return human_job(job, color=color)


def render_error(error: ErrorEnvelope, mode: OutputMode) -> str:
    if mode in {OutputMode.JSON, OutputMode.JSONL}:
        return serialize_envelope(error)
    return human_error(error.error)
