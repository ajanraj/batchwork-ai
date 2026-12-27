"""Canonical CLI input transports."""

from __future__ import annotations

import csv
import json
import math
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from io import StringIO
from pathlib import Path
from typing import BinaryIO, Final, Generic, TypeVar, get_args

import click
from pydantic import ValidationError

from batchwork._limits import MAX_RECORD_BYTES, MAX_REQUESTS, MAX_SOURCE_BYTES
from batchwork.types import (
    BatchEmbeddingRequest,
    BatchImageEditRequest,
    BatchImageRequest,
    BatchModerationRequest,
    BatchRequest,
    BatchTranscriptionRequest,
    BatchTranslationRequest,
    BatchVideoRequest,
    BatchworkModel,
    LiteralToolChoice,
)

from ._contract import KnownErrorCode
from ._failures import CliUsageError

_READ_CHUNK_BYTES = 64 * 1024
TOOL_CHOICES: Final = get_args(LiteralToolChoice)


class InputFormat(StrEnum):
    CSV = "csv"
    JSON = "json"
    JSONL = "jsonl"
    TEXT = "text"


INPUT_FORMATS = tuple(input_format.value for input_format in InputFormat)
_EXTENSION_FORMATS = {
    **{
        f".{input_format.value}": input_format
        for input_format in InputFormat
        if input_format is not InputFormat.TEXT
    },
    ".txt": InputFormat.TEXT,
}


@dataclass(frozen=True, slots=True)
class _CsvField:
    convert: Callable[[str], object]
    expected: str


def _tool_choice(value: str) -> str:
    if value not in TOOL_CHOICES:
        raise ValueError
    return value


def _finite_float(value: str) -> float:
    converted = float(value)
    if not math.isfinite(converted):
        raise ValueError
    return converted


_CSV_FIELDS = {
    "custom_id": _CsvField(str, "text"),
    "frequency_penalty": _CsvField(_finite_float, "finite number"),
    "max_output_tokens": _CsvField(int, "integer"),
    "presence_penalty": _CsvField(_finite_float, "finite number"),
    "prompt": _CsvField(str, "non-empty text"),
    "seed": _CsvField(int, "integer"),
    "system": _CsvField(str, "text"),
    "temperature": _CsvField(_finite_float, "finite number"),
    "tool_choice": _CsvField(_tool_choice, "auto, none, or required"),
    "top_k": _CsvField(int, "integer"),
    "top_p": _CsvField(_finite_float, "finite number"),
}

_RequestT = TypeVar(
    "_RequestT",
    BatchRequest,
    BatchEmbeddingRequest,
    BatchImageRequest,
    BatchImageEditRequest,
    BatchModerationRequest,
    BatchTranscriptionRequest,
    BatchTranslationRequest,
    BatchVideoRequest,
)


@dataclass(frozen=True, slots=True)
class _ParsedRequest(Generic[_RequestT]):
    request: _RequestT
    coordinate: str


def _usage(message: str, *, code: KnownErrorCode = "input_validation_failed") -> click.UsageError:
    return CliUsageError(message, code=code)


def _reject_json_constant(value: str) -> object:
    raise ValueError(f"non-finite JSON number {value}")


def _reject_non_finite_numbers(value: object) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("non-finite JSON number")
    if isinstance(value, list):
        for item in value:
            _reject_non_finite_numbers(item)
    elif isinstance(value, dict):
        for item in value.values():
            _reject_non_finite_numbers(item)


def _input_format(source: Path, explicit: str | None) -> InputFormat:
    if explicit is not None:
        try:
            return InputFormat(explicit)
        except ValueError as error:
            raise _usage(f'Unsupported input format: "{explicit}".', code="usage_error") from error
    if source == Path("-"):
        raise _usage("stdin requires --format; input content is never sniffed.", code="usage_error")
    inferred = _EXTENSION_FORMATS.get(source.suffix.lower())
    if inferred is None:
        raise _usage(
            f'SOURCE "{source}" has an unknown extension and requires --format.',
            code="usage_error",
        )
    return inferred


def _read_source(source: Path, stdin: BinaryIO | None, input_format: InputFormat) -> str:
    if source == Path("-"):
        if stdin is None:
            try:
                stdin = sys.stdin.buffer
            except AttributeError as error:
                raise _usage("stdin is unavailable.", code="input_read_failed") from error
        stream = stdin
        label = "stdin"
        close = False
    else:
        if not source.exists():
            raise _usage(f'SOURCE does not exist: "{source}".', code="input_read_failed")
        if not source.is_file():
            raise _usage(f'SOURCE must be a regular file: "{source}".', code="input_read_failed")
        try:
            stream = source.open("rb")
        except OSError as error:
            raise _usage(
                f'Could not read SOURCE "{source}": {error}.', code="input_read_failed"
            ) from error
        label = f'SOURCE "{source}"'
        close = True
    encoded = bytearray()
    record_bytes = 0
    record_number = 1
    previous_cr = False
    csv_quoted = False
    csv_pending_quote = False
    try:
        while True:
            remaining_source = MAX_SOURCE_BYTES - len(encoded) + 1
            remaining_record = (
                remaining_source
                if input_format is InputFormat.JSON
                else MAX_RECORD_BYTES - record_bytes + 1
            )
            chunk = stream.read(min(_READ_CHUNK_BYTES, remaining_source, remaining_record))
            if not chunk:
                break
            for byte in chunk:
                encoded.append(byte)
                if len(encoded) > MAX_SOURCE_BYTES:
                    raise _usage(
                        f"{label} exceeds the {MAX_SOURCE_BYTES} byte transport limit.",
                        code="hard_limit_exceeded",
                    )
                if input_format is InputFormat.JSON:
                    continue
                record_bytes += 1
                if input_format is InputFormat.CSV:
                    if byte == ord('"'):
                        if csv_quoted and csv_pending_quote:
                            csv_pending_quote = False
                        elif csv_quoted:
                            csv_pending_quote = True
                        else:
                            csv_quoted = True
                    elif csv_pending_quote:
                        csv_quoted = False
                        csv_pending_quote = False
                    if byte in {ord("\n"), ord("\r")} and not csv_quoted:
                        record_bytes = 0
                        if not (byte == ord("\n") and previous_cr):
                            record_number += 1
                elif byte in {ord("\n"), ord("\r")}:
                    record_bytes = 0
                    if not (byte == ord("\n") and previous_cr):
                        record_number += 1
                if record_bytes > MAX_RECORD_BYTES:
                    unit = "record" if input_format is InputFormat.CSV else "line"
                    raise _usage(
                        f"{label} {unit} {record_number} exceeds the "
                        f"{MAX_RECORD_BYTES} byte limit.",
                        code="hard_limit_exceeded",
                    )
                previous_cr = byte == ord("\r")
    except OSError as error:
        raise _usage(f"Could not read {label}: {error}.", code="input_read_failed") from error
    finally:
        if close:
            stream.close()
    try:
        return bytes(encoded).decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise _usage(
            f"Could not read {label}: input must be UTF-8 with an optional BOM.",
            code="input_read_failed",
        ) from error


def _conflicting_alias(
    document: object,
    model: type[BatchworkModel] = BatchRequest,
) -> tuple[str, str] | None:
    if not isinstance(document, Mapping):
        return None
    for field_name, field in model.model_fields.items():
        alias = field.alias
        if alias is not None and alias != field_name:
            if field_name in document and alias in document:
                return field_name, alias
    return None


def _validate_request(
    document: object,
    coordinate: str,
    model: type[_RequestT],
    *,
    label: str,
) -> _ParsedRequest[_RequestT]:
    if not isinstance(document, dict):
        raise _usage(f"Invalid {label} at {coordinate}: expected a JSON object.")
    conflict = _conflicting_alias(document, model)
    if conflict is not None:
        field_name, alias = conflict
        raise _usage(
            f'Invalid {label} at {coordinate}: "{field_name}" and "{alias}" cannot both be present.'
        )
    try:
        request = model.model_validate(document)
    except ValidationError as error:
        detail = error.errors(include_url=False)[0]["msg"]
        raise _usage(f"Invalid {label} at {coordinate}: {detail}.") from error
    return _ParsedRequest(request, coordinate)


def _validate_text_request(document: object, coordinate: str) -> _ParsedRequest[BatchRequest]:
    return _validate_request(document, coordinate, BatchRequest, label="request")


def _decode_json(contents: str, error_prefix: str) -> object:
    try:
        document = json.loads(contents, parse_constant=_reject_json_constant)
        _reject_non_finite_numbers(document)
    except json.JSONDecodeError as error:
        raise _usage(f"{error_prefix}: {error.msg}.", code="input_parse_failed") from error
    except ValueError as error:
        raise _usage(f"{error_prefix}: {error}.", code="input_parse_failed") from error
    return document


def _requests_from_json(
    contents: str,
    validate: Callable[[object, str], _ParsedRequest[_RequestT]],
    *,
    empty_item: str,
) -> list[_ParsedRequest[_RequestT]]:
    document = _decode_json(contents, "SOURCE is not valid JSON")
    if isinstance(document, list):
        if not document:
            raise _usage(f"SOURCE must contain at least one {empty_item}.")
        if len(document) > MAX_REQUESTS:
            raise _usage(
                f"SOURCE exceeds the {MAX_REQUESTS} request limit.",
                code="hard_limit_exceeded",
            )
        return [validate(item, f"JSON index {index}") for index, item in enumerate(document)]
    return [validate(document, "JSON object")]


def _json_requests(contents: str) -> list[_ParsedRequest[BatchRequest]]:
    return _requests_from_json(
        contents,
        _validate_text_request,
        empty_item="JSON request object",
    )


def _requests_from_jsonl(
    contents: str,
    validate: Callable[[object, str], _ParsedRequest[_RequestT]],
) -> list[_ParsedRequest[_RequestT]]:
    parsed: list[_ParsedRequest[_RequestT]] = []
    for line_number, line in enumerate(_lines(contents), start=1):
        if not line.strip():
            continue
        _ensure_request_slot(parsed, f"JSONL line {line_number}")
        document = _decode_json(line, f"Invalid JSONL object at line {line_number}")
        parsed.append(validate(document, f"JSONL line {line_number}"))
    if not parsed:
        raise _usage("SOURCE must contain at least one non-empty JSONL object.")
    return parsed


def _jsonl_requests(contents: str) -> list[_ParsedRequest[BatchRequest]]:
    return _requests_from_jsonl(contents, _validate_text_request)


def _csv_requests(contents: str) -> list[_ParsedRequest[BatchRequest]]:
    reader = csv.reader(StringIO(contents, newline=""), strict=True)
    try:
        header = next(reader)
    except StopIteration as error:
        raise _usage("SOURCE must contain a CSV header row.") from error
    except csv.Error as error:
        raise _usage(f"Invalid CSV header at row 1: {error}.", code="input_parse_failed") from error
    seen: set[str] = set()
    for column, name in enumerate(header, start=1):
        if name in seen:
            raise _usage(f'Duplicate CSV header "{name}" at row 1, column {column}.')
        seen.add(name)
        if name not in _CSV_FIELDS:
            raise _usage(f'Unknown CSV header "{name}" at row 1, column {column}.')
    if "prompt" not in seen:
        raise _usage('CSV header at row 1, column 1 must include the canonical "prompt" field.')

    parsed: list[_ParsedRequest[BatchRequest]] = []
    try:
        for row_number, row in enumerate(reader, start=2):
            _ensure_request_slot(parsed, f"CSV row {row_number}")
            if len(row) != len(header):
                column = header[len(row)] if len(row) < len(header) else str(len(header) + 1)
                raise _usage(
                    f"Invalid CSV record at row {row_number}, column {column}: "
                    f"expected {len(header)} columns, received {len(row)}."
                )
            document: dict[str, object] = {}
            for name, value in zip(header, row, strict=True):
                if value == "" and name != "prompt":
                    continue
                field = _CSV_FIELDS[name]
                try:
                    if name == "prompt" and value == "":
                        raise ValueError
                    document[name] = field.convert(value)
                except ValueError as error:
                    raise _usage(
                        f"Invalid CSV record at row {row_number}, column {name}: "
                        f"expected {field.expected}."
                    ) from error
            try:
                request = BatchRequest.model_validate(document)
            except ValidationError as error:
                detail = error.errors(include_url=False)[0]
                location = detail["loc"]
                column = location[0] if location and isinstance(location[0], str) else "prompt"
                raise _usage(
                    f"Invalid CSV record at row {row_number}, column {column}: {detail['msg']}."
                ) from error
            parsed.append(_ParsedRequest(request, f"CSV row {row_number}"))
    except csv.Error as error:
        raise _usage(
            f"Invalid CSV record at row {reader.line_num}: {error}.", code="input_parse_failed"
        ) from error
    if not parsed:
        raise _usage("SOURCE must contain at least one CSV request row.")
    return parsed


def _requests_from_text(
    contents: str,
    create: Callable[[str], _RequestT],
) -> list[_ParsedRequest[_RequestT]]:
    parsed: list[_ParsedRequest[_RequestT]] = []
    for line_number, line in enumerate(_lines(contents), start=1):
        if not line.strip():
            continue
        _ensure_request_slot(parsed, f"text line {line_number}")
        parsed.append(_ParsedRequest(create(line), f"text line {line_number}"))
    if not parsed:
        raise _usage("SOURCE must contain at least one non-whitespace text line.")
    return parsed


def _text_requests(contents: str) -> list[_ParsedRequest[BatchRequest]]:
    return _requests_from_text(contents, lambda line: BatchRequest(prompt=line))


def _ensure_request_slot(parsed: Sequence[object], coordinate: str) -> None:
    if len(parsed) == MAX_REQUESTS:
        raise _usage(
            f"SOURCE exceeds the {MAX_REQUESTS} request limit at {coordinate}.",
            code="hard_limit_exceeded",
        )


def _normalize_ids(parsed: Sequence[_ParsedRequest[_RequestT]]) -> list[_RequestT]:
    seen: dict[str, str] = {}
    normalized: list[_RequestT] = []
    for index, item in enumerate(parsed):
        custom_id = (
            item.request.custom_id if item.request.custom_id is not None else f"request-{index}"
        )
        previous = seen.get(custom_id)
        if previous is not None:
            raise _usage(
                f'Invalid custom_id "{custom_id}" at {item.coordinate}: '
                f"already used at {previous}.",
                code="duplicate_custom_id",
            )
        seen[custom_id] = item.coordinate
        normalized.append(item.request.model_copy(update={"custom_id": custom_id}))
    return normalized


def _lines(contents: str) -> list[str]:
    return contents.replace("\r\n", "\n").replace("\r", "\n").split("\n")


def _validate_embedding_request(
    document: object, coordinate: str
) -> _ParsedRequest[BatchEmbeddingRequest]:
    return _validate_request(
        document,
        coordinate,
        BatchEmbeddingRequest,
        label="embedding request",
    )


def _embedding_json_requests(contents: str) -> list[_ParsedRequest[BatchEmbeddingRequest]]:
    return _requests_from_json(
        contents,
        _validate_embedding_request,
        empty_item="JSON embedding request object",
    )


def _embedding_jsonl_requests(contents: str) -> list[_ParsedRequest[BatchEmbeddingRequest]]:
    return _requests_from_jsonl(contents, _validate_embedding_request)


def _embedding_csv_requests(contents: str) -> list[_ParsedRequest[BatchEmbeddingRequest]]:
    reader = csv.reader(StringIO(contents, newline=""), strict=True)
    try:
        header = next(reader)
    except StopIteration as error:
        raise _usage("SOURCE must contain a CSV header row.") from error
    except csv.Error as error:
        raise _usage(f"Invalid CSV header at row 1: {error}.", code="input_parse_failed") from error
    allowed = {"custom_id", "dimensions", "value"}
    seen: set[str] = set()
    for column, name in enumerate(header, start=1):
        if name in seen:
            raise _usage(f'Duplicate CSV header "{name}" at row 1, column {column}.')
        seen.add(name)
        if name not in allowed:
            raise _usage(f'Unknown CSV header "{name}" at row 1, column {column}.')
    if "value" not in seen:
        raise _usage('CSV header at row 1, column 1 must include the canonical "value" field.')
    parsed: list[_ParsedRequest[BatchEmbeddingRequest]] = []
    try:
        for row_number, row in enumerate(reader, start=2):
            _ensure_request_slot(parsed, f"CSV row {row_number}")
            if len(row) != len(header):
                column = header[len(row)] if len(row) < len(header) else str(len(header) + 1)
                raise _usage(
                    f"Invalid CSV record at row {row_number}, column {column}: "
                    f"expected {len(header)} columns, received {len(row)}."
                )
            document: dict[str, object] = {}
            for name, value in zip(header, row, strict=True):
                if value == "" and name != "value":
                    continue
                if name == "dimensions":
                    try:
                        document[name] = int(value)
                    except ValueError as error:
                        raise _usage(
                            f"Invalid CSV record at row {row_number}, column dimensions: "
                            "expected integer."
                        ) from error
                else:
                    document[name] = value
            parsed.append(_validate_embedding_request(document, f"CSV row {row_number}"))
    except csv.Error as error:
        raise _usage(
            f"Invalid CSV record at row {reader.line_num}: {error}.", code="input_parse_failed"
        ) from error
    if not parsed:
        raise _usage("SOURCE must contain at least one CSV request row.")
    return parsed


def _embedding_text_requests(contents: str) -> list[_ParsedRequest[BatchEmbeddingRequest]]:
    return _requests_from_text(contents, lambda line: BatchEmbeddingRequest(value=line))


def load_embedding_requests(
    source: Path,
    input_format: str | None,
    *,
    stdin: BinaryIO | None = None,
) -> list[BatchEmbeddingRequest]:
    """Read, validate, and identify one canonical embedding-request source."""
    selected = _input_format(source, input_format)
    contents = _read_source(source, stdin, selected)
    parsers = {
        InputFormat.CSV: _embedding_csv_requests,
        InputFormat.JSON: _embedding_json_requests,
        InputFormat.JSONL: _embedding_jsonl_requests,
        InputFormat.TEXT: _embedding_text_requests,
    }
    return _normalize_ids(parsers[selected](contents))


def _validate_image_request(document: object, coordinate: str) -> _ParsedRequest[BatchImageRequest]:
    return _validate_request(
        document,
        coordinate,
        BatchImageRequest,
        label="image request",
    )


def _image_json_requests(contents: str) -> list[_ParsedRequest[BatchImageRequest]]:
    return _requests_from_json(
        contents,
        _validate_image_request,
        empty_item="JSON image request object",
    )


def _image_jsonl_requests(contents: str) -> list[_ParsedRequest[BatchImageRequest]]:
    return _requests_from_jsonl(contents, _validate_image_request)


def _image_csv_requests(contents: str) -> list[_ParsedRequest[BatchImageRequest]]:
    reader = csv.reader(StringIO(contents, newline=""), strict=True)
    try:
        header = next(reader)
    except StopIteration as error:
        raise _usage("SOURCE must contain a CSV header row.") from error
    except csv.Error as error:
        raise _usage(f"Invalid CSV header at row 1: {error}.", code="input_parse_failed") from error
    allowed = {"aspect_ratio", "custom_id", "n", "prompt", "seed", "size"}
    seen: set[str] = set()
    for column, name in enumerate(header, start=1):
        if name in seen:
            raise _usage(f'Duplicate CSV header "{name}" at row 1, column {column}.')
        seen.add(name)
        if name not in allowed:
            raise _usage(f'Unknown CSV header "{name}" at row 1, column {column}.')
    if "prompt" not in seen:
        raise _usage('CSV header at row 1, column 1 must include the canonical "prompt" field.')
    parsed: list[_ParsedRequest[BatchImageRequest]] = []
    try:
        for row_number, row in enumerate(reader, start=2):
            _ensure_request_slot(parsed, f"CSV row {row_number}")
            if len(row) != len(header):
                column = header[len(row)] if len(row) < len(header) else str(len(header) + 1)
                raise _usage(
                    f"Invalid CSV record at row {row_number}, column {column}: "
                    f"expected {len(header)} columns, received {len(row)}."
                )
            document: dict[str, object] = {}
            for name, value in zip(header, row, strict=True):
                if value == "" and name != "prompt":
                    continue
                if name in {"n", "seed"}:
                    try:
                        document[name] = int(value)
                    except ValueError as error:
                        raise _usage(
                            f"Invalid CSV record at row {row_number}, column {name}: "
                            "expected integer."
                        ) from error
                else:
                    document[name] = value
            parsed.append(_validate_image_request(document, f"CSV row {row_number}"))
    except csv.Error as error:
        raise _usage(
            f"Invalid CSV record at row {reader.line_num}: {error}.", code="input_parse_failed"
        ) from error
    if not parsed:
        raise _usage("SOURCE must contain at least one CSV request row.")
    return parsed


def _image_text_requests(contents: str) -> list[_ParsedRequest[BatchImageRequest]]:
    return _requests_from_text(contents, lambda line: BatchImageRequest(prompt=line))


def load_image_requests(
    source: Path,
    input_format: str | None,
    *,
    stdin: BinaryIO | None = None,
) -> list[BatchImageRequest]:
    """Read, validate, and identify one canonical image-request source."""
    selected = _input_format(source, input_format)
    contents = _read_source(source, stdin, selected)
    parsers = {
        InputFormat.CSV: _image_csv_requests,
        InputFormat.JSON: _image_json_requests,
        InputFormat.JSONL: _image_jsonl_requests,
        InputFormat.TEXT: _image_text_requests,
    }
    return _normalize_ids(parsers[selected](contents))


def load_text_requests(
    source: Path,
    input_format: str | None,
    *,
    stdin: BinaryIO | None = None,
) -> list[BatchRequest]:
    """Read, validate, and identify one canonical text-request source."""
    selected = _input_format(source, input_format)
    contents = _read_source(source, stdin, selected)
    parsers = {
        InputFormat.CSV: _csv_requests,
        InputFormat.JSON: _json_requests,
        InputFormat.JSONL: _jsonl_requests,
        InputFormat.TEXT: _text_requests,
    }
    return _normalize_ids(parsers[selected](contents))


def _csv_rows(
    contents: str,
    *,
    allowed: set[str],
    required: str | None,
) -> Iterator[tuple[int, dict[str, str]]]:
    """Yield ``(row_number, fields)`` pairs enforcing the shared CSV contract."""
    reader = csv.reader(StringIO(contents, newline=""), strict=True)
    try:
        header = next(reader)
    except StopIteration as error:
        raise _usage("SOURCE must contain a CSV header row.") from error
    except csv.Error as error:
        raise _usage(f"Invalid CSV header at row 1: {error}.", code="input_parse_failed") from error
    seen: set[str] = set()
    for column, name in enumerate(header, start=1):
        if name in seen:
            raise _usage(f'Duplicate CSV header "{name}" at row 1, column {column}.')
        seen.add(name)
        if name not in allowed:
            raise _usage(f'Unknown CSV header "{name}" at row 1, column {column}.')
    if required is not None and required not in seen:
        raise _usage(
            f'CSV header at row 1, column 1 must include the canonical "{required}" field.'
        )
    try:
        for row_number, row in enumerate(reader, start=2):
            if len(row) != len(header):
                column = header[len(row)] if len(row) < len(header) else str(len(header) + 1)
                raise _usage(
                    f"Invalid CSV record at row {row_number}, column {column}: "
                    f"expected {len(header)} columns, received {len(row)}."
                )
            fields = {
                name: value
                for name, value in zip(header, row, strict=True)
                if value != "" or name == required
            }
            yield row_number, fields
    except csv.Error as error:
        raise _usage(
            f"Invalid CSV record at row {reader.line_num}: {error}.", code="input_parse_failed"
        ) from error


def _csv_integer(fields: Mapping[str, str], name: str, row_number: int) -> int | None:
    value = fields.get(name)
    if value is None:
        return None
    try:
        return int(value)
    except ValueError as error:
        raise _usage(
            f"Invalid CSV record at row {row_number}, column {name}: expected integer."
        ) from error


def _finish_csv_requests(
    parsed: list[_ParsedRequest[_RequestT]],
) -> list[_ParsedRequest[_RequestT]]:
    if not parsed:
        raise _usage("SOURCE must contain at least one CSV request row.")
    return parsed


def _validate_image_edit_request(
    document: object, coordinate: str
) -> _ParsedRequest[BatchImageEditRequest]:
    return _validate_request(
        document,
        coordinate,
        BatchImageEditRequest,
        label="image edit request",
    )


def _image_edit_json_requests(contents: str) -> list[_ParsedRequest[BatchImageEditRequest]]:
    return _requests_from_json(
        contents,
        _validate_image_edit_request,
        empty_item="JSON image edit request object",
    )


def _image_edit_jsonl_requests(contents: str) -> list[_ParsedRequest[BatchImageEditRequest]]:
    return _requests_from_jsonl(contents, _validate_image_edit_request)


def _image_edit_csv_requests(contents: str) -> list[_ParsedRequest[BatchImageEditRequest]]:
    parsed: list[_ParsedRequest[BatchImageEditRequest]] = []
    rows = _csv_rows(
        contents,
        allowed={
            "custom_id",
            "file_id",
            "image_url",
            "mask_file_id",
            "mask_url",
            "n",
            "prompt",
            "size",
        },
        required="prompt",
    )
    for row_number, fields in rows:
        _ensure_request_slot(parsed, f"CSV row {row_number}")
        sources = [name for name in ("image_url", "file_id") if fields.get(name)]
        if len(sources) != 1:
            raise _usage(
                f'Invalid CSV record at row {row_number}: exactly one of "image_url" or '
                '"file_id" is required.'
            )
        masks = [name for name in ("mask_url", "mask_file_id") if fields.get(name)]
        if len(masks) > 1:
            raise _usage(
                f'Invalid CSV record at row {row_number}: at most one of "mask_url" or '
                '"mask_file_id" is allowed.'
            )
        image = (
            {"file_id": fields["file_id"]}
            if fields.get("file_id")
            else {"image_url": fields["image_url"]}
        )
        document: dict[str, object] = {"prompt": fields["prompt"], "images": [image]}
        if fields.get("mask_file_id"):
            document["mask"] = {"file_id": fields["mask_file_id"]}
        elif fields.get("mask_url"):
            document["mask"] = {"image_url": fields["mask_url"]}
        for name in ("custom_id", "size"):
            if fields.get(name):
                document[name] = fields[name]
        count = _csv_integer(fields, "n", row_number)
        if count is not None:
            document["n"] = count
        parsed.append(_validate_image_edit_request(document, f"CSV row {row_number}"))
    return _finish_csv_requests(parsed)


def _image_edit_text_requests(contents: str) -> list[_ParsedRequest[BatchImageEditRequest]]:
    raise _usage(
        "Text input is not supported for image edits; use CSV, JSON, or JSONL.",
        code="usage_error",
    )


def load_image_edit_requests(
    source: Path,
    input_format: str | None,
    *,
    stdin: BinaryIO | None = None,
) -> list[BatchImageEditRequest]:
    """Read, validate, and identify one canonical image-edit-request source."""
    selected = _input_format(source, input_format)
    contents = _read_source(source, stdin, selected)
    parsers = {
        InputFormat.CSV: _image_edit_csv_requests,
        InputFormat.JSON: _image_edit_json_requests,
        InputFormat.JSONL: _image_edit_jsonl_requests,
        InputFormat.TEXT: _image_edit_text_requests,
    }
    return _normalize_ids(parsers[selected](contents))


def _validate_moderation_request(
    document: object, coordinate: str
) -> _ParsedRequest[BatchModerationRequest]:
    return _validate_request(
        document,
        coordinate,
        BatchModerationRequest,
        label="moderation request",
    )


def _moderation_json_requests(contents: str) -> list[_ParsedRequest[BatchModerationRequest]]:
    return _requests_from_json(
        contents,
        _validate_moderation_request,
        empty_item="JSON moderation request object",
    )


def _moderation_jsonl_requests(contents: str) -> list[_ParsedRequest[BatchModerationRequest]]:
    return _requests_from_jsonl(contents, _validate_moderation_request)


def _moderation_csv_requests(contents: str) -> list[_ParsedRequest[BatchModerationRequest]]:
    parsed: list[_ParsedRequest[BatchModerationRequest]] = []
    rows = _csv_rows(
        contents,
        allowed={"custom_id", "image_url", "value"},
        required=None,
    )
    for row_number, fields in rows:
        _ensure_request_slot(parsed, f"CSV row {row_number}")
        document: dict[str, object] = {}
        if fields.get("custom_id"):
            document["custom_id"] = fields["custom_id"]
        if fields.get("value"):
            document["value"] = fields["value"]
        if fields.get("image_url"):
            document["image_urls"] = [fields["image_url"]]
        parsed.append(_validate_moderation_request(document, f"CSV row {row_number}"))
    return _finish_csv_requests(parsed)


def _moderation_text_requests(contents: str) -> list[_ParsedRequest[BatchModerationRequest]]:
    return _requests_from_text(contents, lambda line: BatchModerationRequest(value=line))


def load_moderation_requests(
    source: Path,
    input_format: str | None,
    *,
    stdin: BinaryIO | None = None,
) -> list[BatchModerationRequest]:
    """Read, validate, and identify one canonical moderation-request source."""
    selected = _input_format(source, input_format)
    contents = _read_source(source, stdin, selected)
    parsers = {
        InputFormat.CSV: _moderation_csv_requests,
        InputFormat.JSON: _moderation_json_requests,
        InputFormat.JSONL: _moderation_jsonl_requests,
        InputFormat.TEXT: _moderation_text_requests,
    }
    return _normalize_ids(parsers[selected](contents))


def _validate_transcription_request(
    document: object, coordinate: str
) -> _ParsedRequest[BatchTranscriptionRequest]:
    return _validate_request(
        document,
        coordinate,
        BatchTranscriptionRequest,
        label="transcription request",
    )


def _transcription_json_requests(contents: str) -> list[_ParsedRequest[BatchTranscriptionRequest]]:
    return _requests_from_json(
        contents,
        _validate_transcription_request,
        empty_item="JSON transcription request object",
    )


def _transcription_jsonl_requests(contents: str) -> list[_ParsedRequest[BatchTranscriptionRequest]]:
    return _requests_from_jsonl(contents, _validate_transcription_request)


def _transcription_csv_requests(contents: str) -> list[_ParsedRequest[BatchTranscriptionRequest]]:
    parsed: list[_ParsedRequest[BatchTranscriptionRequest]] = []
    rows = _csv_rows(
        contents,
        allowed={"audio_url", "custom_id", "language"},
        required="audio_url",
    )
    for row_number, fields in rows:
        _ensure_request_slot(parsed, f"CSV row {row_number}")
        document: dict[str, object] = {"audio_url": fields["audio_url"]}
        for name in ("custom_id", "language"):
            if fields.get(name):
                document[name] = fields[name]
        parsed.append(_validate_transcription_request(document, f"CSV row {row_number}"))
    return _finish_csv_requests(parsed)


def _transcription_text_requests(contents: str) -> list[_ParsedRequest[BatchTranscriptionRequest]]:
    return _requests_from_text(contents, lambda line: BatchTranscriptionRequest(audio_url=line))


def load_transcription_requests(
    source: Path,
    input_format: str | None,
    *,
    stdin: BinaryIO | None = None,
) -> list[BatchTranscriptionRequest]:
    """Read, validate, and identify one canonical transcription-request source."""
    selected = _input_format(source, input_format)
    contents = _read_source(source, stdin, selected)
    parsers = {
        InputFormat.CSV: _transcription_csv_requests,
        InputFormat.JSON: _transcription_json_requests,
        InputFormat.JSONL: _transcription_jsonl_requests,
        InputFormat.TEXT: _transcription_text_requests,
    }
    return _normalize_ids(parsers[selected](contents))


def _validate_translation_request(
    document: object, coordinate: str
) -> _ParsedRequest[BatchTranslationRequest]:
    return _validate_request(
        document,
        coordinate,
        BatchTranslationRequest,
        label="translation request",
    )


def _translation_json_requests(contents: str) -> list[_ParsedRequest[BatchTranslationRequest]]:
    return _requests_from_json(
        contents,
        _validate_translation_request,
        empty_item="JSON translation request object",
    )


def _translation_jsonl_requests(contents: str) -> list[_ParsedRequest[BatchTranslationRequest]]:
    return _requests_from_jsonl(contents, _validate_translation_request)


def _translation_csv_requests(contents: str) -> list[_ParsedRequest[BatchTranslationRequest]]:
    parsed: list[_ParsedRequest[BatchTranslationRequest]] = []
    rows = _csv_rows(
        contents,
        allowed={"audio_url", "custom_id"},
        required="audio_url",
    )
    for row_number, fields in rows:
        _ensure_request_slot(parsed, f"CSV row {row_number}")
        document: dict[str, object] = {"audio_url": fields["audio_url"]}
        if fields.get("custom_id"):
            document["custom_id"] = fields["custom_id"]
        parsed.append(_validate_translation_request(document, f"CSV row {row_number}"))
    return _finish_csv_requests(parsed)


def _translation_text_requests(contents: str) -> list[_ParsedRequest[BatchTranslationRequest]]:
    return _requests_from_text(contents, lambda line: BatchTranslationRequest(audio_url=line))


def load_translation_requests(
    source: Path,
    input_format: str | None,
    *,
    stdin: BinaryIO | None = None,
) -> list[BatchTranslationRequest]:
    """Read, validate, and identify one canonical translation-request source."""
    selected = _input_format(source, input_format)
    contents = _read_source(source, stdin, selected)
    parsers = {
        InputFormat.CSV: _translation_csv_requests,
        InputFormat.JSON: _translation_json_requests,
        InputFormat.JSONL: _translation_jsonl_requests,
        InputFormat.TEXT: _translation_text_requests,
    }
    return _normalize_ids(parsers[selected](contents))


def _validate_video_request(document: object, coordinate: str) -> _ParsedRequest[BatchVideoRequest]:
    return _validate_request(
        document,
        coordinate,
        BatchVideoRequest,
        label="video request",
    )


def _video_json_requests(contents: str) -> list[_ParsedRequest[BatchVideoRequest]]:
    return _requests_from_json(
        contents,
        _validate_video_request,
        empty_item="JSON video request object",
    )


def _video_jsonl_requests(contents: str) -> list[_ParsedRequest[BatchVideoRequest]]:
    return _requests_from_jsonl(contents, _validate_video_request)


def _video_csv_requests(contents: str) -> list[_ParsedRequest[BatchVideoRequest]]:
    parsed: list[_ParsedRequest[BatchVideoRequest]] = []
    rows = _csv_rows(
        contents,
        allowed={"aspect_ratio", "custom_id", "duration", "prompt", "resolution"},
        required="prompt",
    )
    for row_number, fields in rows:
        _ensure_request_slot(parsed, f"CSV row {row_number}")
        document: dict[str, object] = {"prompt": fields["prompt"]}
        for name in ("aspect_ratio", "custom_id", "resolution"):
            if fields.get(name):
                document[name] = fields[name]
        duration = _csv_integer(fields, "duration", row_number)
        if duration is not None:
            document["duration"] = duration
        parsed.append(_validate_video_request(document, f"CSV row {row_number}"))
    return _finish_csv_requests(parsed)


def _video_text_requests(contents: str) -> list[_ParsedRequest[BatchVideoRequest]]:
    return _requests_from_text(contents, lambda line: BatchVideoRequest(prompt=line))


def load_video_requests(
    source: Path,
    input_format: str | None,
    *,
    stdin: BinaryIO | None = None,
) -> list[BatchVideoRequest]:
    """Read, validate, and identify one canonical video-request source."""
    selected = _input_format(source, input_format)
    contents = _read_source(source, stdin, selected)
    parsers = {
        InputFormat.CSV: _video_csv_requests,
        InputFormat.JSON: _video_json_requests,
        InputFormat.JSONL: _video_jsonl_requests,
        InputFormat.TEXT: _video_text_requests,
    }
    return _normalize_ids(parsers[selected](contents))
