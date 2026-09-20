from __future__ import annotations

from io import BytesIO
from pathlib import Path

import click
import pytest

import batchwork.cli._input as input_module
from batchwork.cli._input import (
    load_embedding_requests,
    load_image_edit_requests,
    load_image_requests,
    load_moderation_requests,
    load_text_requests,
    load_transcription_requests,
    load_translation_requests,
    load_video_requests,
)


def _write_source(tmp_path: Path, name: str, contents: bytes) -> Path:
    source = tmp_path / name
    source.write_bytes(contents)
    return source


@pytest.mark.parametrize(
    ("name", "contents", "expected_prompts"),
    (
        ("requests.json", b'{"prompt":"one"}', ["one"]),
        ("requests.json", b'[{"prompt":"one"},{"prompt":"two"}]', ["one", "two"]),
        ("requests.jsonl", b'\n{"prompt":"one"}\n\n{"prompt":"two"}\n', ["one", "two"]),
        ("requests.jsonl", b'{"prompt":"one"}\r{"prompt":"two"}\r', ["one", "two"]),
        ("requests.txt", b"  one  \n\t\n two\t\r\n", ["  one  ", " two\t"]),
        ("requests.txt", b"one\rtwo\r", ["one", "two"]),
    ),
)
def test_load_text_requests_accepts_inferred_transports(
    tmp_path: Path,
    name: str,
    contents: bytes,
    expected_prompts: list[str],
) -> None:
    requests = load_text_requests(_write_source(tmp_path, name, contents), None)

    assert [request.prompt for request in requests] == expected_prompts
    assert [request.custom_id for request in requests] == [
        f"request-{index}" for index in range(len(requests))
    ]


def test_load_text_requests_accepts_utf8_bom_and_explicit_stdin_format() -> None:
    requests = load_text_requests(
        Path("-"),
        "json",
        stdin=BytesIO(b'\xef\xbb\xbf{"prompt":"hello"}'),
    )

    assert requests[0].prompt == "hello"


@pytest.mark.parametrize(
    ("name", "contents", "values"),
    (
        ("embeddings.json", b'{"value":"one","dimensions":32}', ["one"]),
        ("embeddings.jsonl", b'{"value":"one"}\n{"value":"two"}\n', ["one", "two"]),
        ("embeddings.csv", b"value,dimensions\none,32\ntwo,\n", ["one", "two"]),
        ("embeddings.txt", b"  one  \n\ntwo\n", ["  one  ", "two"]),
    ),
)
def test_load_embedding_requests_accepts_all_transports(
    tmp_path: Path,
    name: str,
    contents: bytes,
    values: list[str],
) -> None:
    requests = load_embedding_requests(_write_source(tmp_path, name, contents), None)

    assert [request.value for request in requests] == values
    assert [request.custom_id for request in requests] == [
        f"request-{index}" for index in range(len(requests))
    ]


def test_load_embedding_requests_rejects_whole_source_with_coordinates(tmp_path: Path) -> None:
    source = _write_source(
        tmp_path,
        "embeddings.jsonl",
        b'{"value":"one"}\n{"value":"two","dimensions":0}\n',
    )

    with pytest.raises(click.UsageError, match="JSONL line 2"):
        load_embedding_requests(source, None)


@pytest.mark.parametrize(
    ("name", "contents", "prompts"),
    (
        ("images.json", b'{"prompt":"one","n":2,"aspect_ratio":"16:9"}', ["one"]),
        ("images.jsonl", b'{"prompt":"one"}\n{"prompt":"two"}\n', ["one", "two"]),
        (
            "images.csv",
            b"prompt,n,aspect_ratio,seed,size\none,2,16:9,42,1024x1024\ntwo,,,,\n",
            ["one", "two"],
        ),
        ("images.txt", b"  one  \n\ntwo\n", ["  one  ", "two"]),
    ),
)
def test_load_image_requests_accepts_all_transports(
    tmp_path: Path,
    name: str,
    contents: bytes,
    prompts: list[str],
) -> None:
    requests = load_image_requests(_write_source(tmp_path, name, contents), None)

    assert [request.prompt for request in requests] == prompts
    assert [request.custom_id for request in requests] == [
        f"request-{index}" for index in range(len(requests))
    ]


def test_load_image_requests_rejects_whole_source_with_coordinates(tmp_path: Path) -> None:
    source = _write_source(
        tmp_path,
        "images.jsonl",
        b'{"prompt":"one"}\n{"prompt":"two","n":0}\n',
    )

    with pytest.raises(click.UsageError, match="JSONL line 2"):
        load_image_requests(source, None)


def test_load_image_requests_rejects_nested_csv_fields(tmp_path: Path) -> None:
    source = _write_source(
        tmp_path,
        "images.csv",
        b"prompt,provider_options\none,{}\n",
    )

    with pytest.raises(click.UsageError, match="row 1, column 2"):
        load_image_requests(source, None)


@pytest.mark.parametrize("name", ("requests.data", "requests"))
def test_load_text_requests_requires_format_for_unknown_extension(
    tmp_path: Path, name: str
) -> None:
    source = _write_source(tmp_path, name, b'{"prompt":"hello"}')

    with pytest.raises(click.UsageError, match="requires --format"):
        load_text_requests(source, None)


def test_load_text_requests_explicit_format_overrides_extension(tmp_path: Path) -> None:
    source = _write_source(tmp_path, "requests.json", b"first\nsecond\n")

    requests = load_text_requests(source, "text")

    assert [request.prompt for request in requests] == ["first", "second"]


@pytest.mark.parametrize(
    ("contents", "message"),
    (
        (b"[]", "at least one"),
        (b'{"requests":[{"prompt":"one"}]}', "Extra inputs"),
        (b'{"prompt":"one",}', "valid JSON"),
        (b'// comment\n{"prompt":"one"}', "valid JSON"),
        (b'{"prompt":"one","temperature":1e400}', "non-finite JSON number"),
        (b'{"prompt":"one","custom_id":"a","customId":"b"}', "cannot both"),
        (b'[{"prompt":"one"},{"messages":[]}]', "index 1"),
    ),
)
def test_load_text_requests_rejects_invalid_json(
    tmp_path: Path, contents: bytes, message: str
) -> None:
    source = _write_source(tmp_path, "requests.json", contents)

    with pytest.raises(click.UsageError, match=message):
        load_text_requests(source, None)


@pytest.mark.parametrize(
    ("contents", "message"),
    (
        (b'{"prompt":"one"}\n[]\n', "line 2"),
        (b'{"prompt":"one"}\nnot-json\n', "line 2"),
        (b'{"prompt":"one"}\n{"prompt":"two","temperature":1e400}\n', "line 2"),
        (b"\n\t\n", "at least one"),
    ),
)
def test_load_text_requests_reports_jsonl_lines(
    tmp_path: Path, contents: bytes, message: str
) -> None:
    source = _write_source(tmp_path, "requests.jsonl", contents)

    with pytest.raises(click.UsageError, match=message):
        load_text_requests(source, None)


def test_load_text_requests_converts_csv_scalar_fields(tmp_path: Path) -> None:
    source = _write_source(
        tmp_path,
        "requests.csv",
        b"prompt,custom_id,max_output_tokens,temperature,system,tool_choice\r\n"
        b'" hello ",kept,42,0.25,"be useful",required\r\n'
        b"second,,,,,\r\n",
    )

    requests = load_text_requests(source, None)

    assert requests[0].prompt == " hello "
    assert requests[0].custom_id == "kept"
    assert requests[0].max_output_tokens == 42
    assert requests[0].temperature == 0.25
    assert requests[0].system == "be useful"
    assert requests[0].tool_choice == "required"
    assert requests[1].custom_id == "request-1"
    assert requests[1].max_output_tokens is None


@pytest.mark.parametrize(
    ("contents", "message"),
    (
        ("prompt,prompt\none,two\n", "row 1, column 2"),
        ("prompt,unknown\none,two\n", "row 1, column 2"),
        ("prompt,messages\none,[]\n", "row 1, column 2"),
        ("prompt,max_output_tokens\none,nope\n", "row 2, column max_output_tokens"),
        ("prompt,tool_choice\none,sometimes\n", "row 2, column tool_choice"),
        ("prompt,temperature\none,nan\n", "row 2, column temperature"),
        ("prompt\n\n", "row 2, column prompt"),
    ),
)
def test_load_text_requests_rejects_invalid_csv_with_coordinates(
    tmp_path: Path, contents: str, message: str
) -> None:
    source = _write_source(tmp_path, "requests.csv", contents.encode())

    with pytest.raises(click.UsageError, match=message):
        load_text_requests(source, None)


@pytest.mark.parametrize(
    "contents",
    (
        b'{"prompt":"one","custom_id":"request-1"}\n{"prompt":"two"}\n',
        b'{"prompt":"one"}\n{"prompt":"two","custom_id":"request-0"}\n',
        b'{"prompt":"one","custom_id":"same"}\n{"prompt":"two","custom_id":"same"}\n',
    ),
)
def test_load_text_requests_rejects_explicit_and_generated_id_collisions(
    tmp_path: Path, contents: bytes
) -> None:
    source = _write_source(tmp_path, "requests.jsonl", contents)

    with pytest.raises(click.UsageError, match="custom_id"):
        load_text_requests(source, None)


def test_load_text_requests_preserves_explicit_empty_id(tmp_path: Path) -> None:
    source = _write_source(tmp_path, "requests.json", b'{"prompt":"one","custom_id":""}')

    requests = load_text_requests(source, None)

    assert requests[0].custom_id == ""


def test_load_text_requests_rejects_non_regular_file(tmp_path: Path) -> None:
    with pytest.raises(click.UsageError, match="regular file"):
        load_text_requests(tmp_path, "text")


def test_load_text_requests_rejects_non_utf8(tmp_path: Path) -> None:
    source = _write_source(tmp_path, "requests.txt", b"\x96\n")

    with pytest.raises(click.UsageError, match="UTF-8"):
        load_text_requests(source, None)


def test_load_text_requests_stops_at_first_request_over_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _write_source(
        tmp_path,
        "requests.jsonl",
        b'{"prompt":"one"}\n{"prompt":"two"}\n{"prompt":"unparsed","unknown":true}\n',
    )
    monkeypatch.setattr(input_module, "MAX_REQUESTS", 1)

    with pytest.raises(click.UsageError, match="request limit at JSONL line 2"):
        load_text_requests(source, None)


@pytest.mark.parametrize(
    ("name", "contents"),
    (
        (
            "edits.json",
            b'{"prompt":"blue","images":[{"image_url":"https://example.com/a.png"}]}',
        ),
        (
            "edits.jsonl",
            b'{"prompt":"blue","images":[{"file_id":"file-1"}],"mask":{"image_url":"https://example.com/m.png"},"n":2}\n',
        ),
        (
            "edits.csv",
            b"prompt,image_url,mask_url,n,size\nblue,https://example.com/a.png,,2,1024x1024\n",
        ),
        (
            "edits.csv",
            b"prompt,file_id,mask_file_id\nblue,file-1,file-mask\n",
        ),
    ),
)
def test_load_image_edit_requests_accepts_supported_transports(
    tmp_path: Path, name: str, contents: bytes
) -> None:
    requests = load_image_edit_requests(_write_source(tmp_path, name, contents), None)

    assert requests[0].prompt == "blue"
    assert requests[0].custom_id == "request-0"
    assert len(requests[0].images) == 1


@pytest.mark.parametrize(
    ("contents", "message"),
    (
        (b"prompt,image_url,file_id\nblue,u,f\n", "exactly one"),
        (b"prompt\nblue\n", "exactly one"),
        (b"prompt,image_url,mask_url,mask_file_id\nb,u,m,f\n", "at most one"),
        (b"prompt,image_url,unknown\nb,u,x\n", "row 1, column 3"),
        (b"prompt,image_url,image_url\nb,u,u\n", "Duplicate CSV header"),
        (b"image_url\nu\n", 'canonical "prompt" field'),
        (b"prompt,image_url,n\nb,u,two\n", "expected integer"),
        (b"prompt,image_url\nb,u,extra\n", "expected 2 columns"),
        (b"prompt,image_url\n", "at least one CSV request row"),
    ),
)
def test_load_image_edit_requests_rejects_invalid_csv(
    tmp_path: Path, contents: bytes, message: str
) -> None:
    source = _write_source(tmp_path, "edits.csv", contents)

    with pytest.raises(click.UsageError, match=message):
        load_image_edit_requests(source, None)


@pytest.mark.parametrize("name", ("edits.txt", "edits.bin"))
def test_load_image_edit_requests_rejects_text_transport(tmp_path: Path, name: str) -> None:
    source = _write_source(tmp_path, name, b"a prompt\n")
    input_format = None if name == "edits.txt" else "text"

    with pytest.raises(click.UsageError, match="Text input is not supported for image edits"):
        load_image_edit_requests(source, input_format)


@pytest.mark.parametrize(
    ("name", "contents", "values"),
    (
        ("moderations.json", b'{"value":"one"}', ["one"]),
        ("moderations.json", b'{"image_urls":["https://example.com/a.png"]}', [None]),
        ("moderations.jsonl", b'{"value":"one"}\n{"value":"two"}\n', ["one", "two"]),
        ("moderations.csv", b"value\none\ntwo\n", ["one", "two"]),
        ("moderations.csv", b"image_url\nhttps://example.com/a.png\n", [None]),
        ("moderations.txt", b"one\ntwo\n", ["one", "two"]),
    ),
)
def test_load_moderation_requests_accepts_supported_transports(
    tmp_path: Path, name: str, contents: bytes, values: list[str | None]
) -> None:
    requests = load_moderation_requests(_write_source(tmp_path, name, contents), None)

    assert [request.value for request in requests] == values


def test_load_moderation_requests_maps_csv_image_url(tmp_path: Path) -> None:
    source = _write_source(
        tmp_path,
        "moderations.csv",
        b"custom_id,value,image_url\nkept,text,https://example.com/a.png\n",
    )

    requests = load_moderation_requests(source, None)

    assert requests[0].custom_id == "kept"
    assert requests[0].value == "text"
    assert requests[0].image_urls == ["https://example.com/a.png"]


@pytest.mark.parametrize(
    ("name", "contents", "message"),
    (
        ("moderations.csv", b"value,dimensions\none,2\n", "row 1, column 2"),
        ("moderations.csv", b"custom_id\nkept\n", "CSV row 2"),
        (
            "moderations.jsonl",
            b'{"value":"one","custom_id":"same"}\n{"value":"two","custom_id":"same"}\n',
            "custom_id",
        ),
    ),
)
def test_load_moderation_requests_rejects_invalid_input(
    tmp_path: Path, name: str, contents: bytes, message: str
) -> None:
    source = _write_source(tmp_path, name, contents)

    with pytest.raises(click.UsageError, match=message):
        load_moderation_requests(source, None)


@pytest.mark.parametrize(
    ("name", "contents"),
    (
        ("transcriptions.json", b'{"audio_url":"https://example.com/a.mp3","language":"en"}'),
        ("transcriptions.jsonl", b'{"audio_url":"https://example.com/a.mp3"}\n'),
        ("transcriptions.csv", b"audio_url,language\nhttps://example.com/a.mp3,en\n"),
        ("transcriptions.txt", b"https://example.com/a.mp3\n"),
    ),
)
def test_load_transcription_requests_accepts_supported_transports(
    tmp_path: Path, name: str, contents: bytes
) -> None:
    requests = load_transcription_requests(_write_source(tmp_path, name, contents), None)

    assert requests[0].audio_url == "https://example.com/a.mp3"
    assert requests[0].custom_id == "request-0"


@pytest.mark.parametrize(
    ("contents", "message"),
    (
        (b"audio_url,file_id\nu,f\n", "row 1, column 2"),
        (b"language\nen\n", 'canonical "audio_url" field'),
        (b"audio_url\n\n", "row 2"),
    ),
)
def test_load_transcription_requests_rejects_invalid_csv(
    tmp_path: Path, contents: bytes, message: str
) -> None:
    source = _write_source(tmp_path, "transcriptions.csv", contents)

    with pytest.raises(click.UsageError, match=message):
        load_transcription_requests(source, None)


@pytest.mark.parametrize(
    ("name", "contents"),
    (
        ("translations.json", b'{"audio_url":"https://example.com/a.mp3"}'),
        ("translations.jsonl", b'{"audio_url":"https://example.com/a.mp3"}\n'),
        ("translations.csv", b"audio_url\nhttps://example.com/a.mp3\n"),
        ("translations.txt", b"https://example.com/a.mp3\n"),
    ),
)
def test_load_translation_requests_accepts_supported_transports(
    tmp_path: Path, name: str, contents: bytes
) -> None:
    requests = load_translation_requests(_write_source(tmp_path, name, contents), None)

    assert requests[0].audio_url == "https://example.com/a.mp3"


def test_load_translation_requests_rejects_language_column(tmp_path: Path) -> None:
    source = _write_source(tmp_path, "translations.csv", b"audio_url,language\nu,en\n")

    with pytest.raises(click.UsageError, match="row 1, column 2"):
        load_translation_requests(source, None)


@pytest.mark.parametrize(
    ("name", "contents"),
    (
        ("videos.json", b'{"prompt":"one","aspect_ratio":"16:9","duration":8}'),
        ("videos.jsonl", b'{"prompt":"one"}\n{"prompt":"two"}\n'),
        ("videos.csv", b"prompt,aspect_ratio,duration,resolution\none,16:9,8,1280x720\n"),
        ("videos.txt", b"one\ntwo\n"),
    ),
)
def test_load_video_requests_accepts_supported_transports(
    tmp_path: Path, name: str, contents: bytes
) -> None:
    requests = load_video_requests(_write_source(tmp_path, name, contents), None)

    assert requests[0].prompt == "one"


@pytest.mark.parametrize(
    ("contents", "message"),
    (
        (b"prompt,seed\none,4\n", "row 1, column 2"),
        (b"prompt,duration\none,long\n", "expected integer"),
        (b"prompt,duration\none,0\n", "CSV row 2"),
        (b"aspect_ratio\n16:9\n", 'canonical "prompt" field'),
        (
            b'{"prompt":"one","custom_id":"same"}\n{"prompt":"two","custom_id":"same"}\n',
            "custom_id",
        ),
    ),
)
def test_load_video_requests_rejects_invalid_input(
    tmp_path: Path, contents: bytes, message: str
) -> None:
    name = "videos.jsonl" if contents.startswith(b"{") else "videos.csv"
    source = _write_source(tmp_path, name, contents)

    with pytest.raises(click.UsageError, match=message):
        load_video_requests(source, None)
