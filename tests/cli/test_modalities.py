from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar

import pytest
from click.testing import CliRunner

from batchwork.cli._commands import cli


class _FakeBatchHandler(BaseHTTPRequestHandler):
    """OpenAI-compatible and xAI batch endpoints for modality e2e tests."""

    requests: ClassVar[list[tuple[str, str, dict[str, str], bytes]]] = []
    create_response: ClassVar[dict[str, object]] = {
        "id": "batch_123",
        "status": "validating",
        "request_counts": {"total": 1, "completed": 0, "failed": 0},
    }
    snapshot_response: ClassVar[dict[str, object]] = {
        "id": "batch_123",
        "status": "completed",
        "request_counts": {"total": 1, "completed": 1, "failed": 0},
        "output_file_id": "file-output",
    }
    result_documents: ClassVar[list[dict[str, object]]] = []
    xai_result_items: ClassVar[list[dict[str, object]]] = []

    def _json(self, document: object) -> None:
        encoded = json.dumps(document).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        self.requests.append(("POST", self.path, dict(self.headers), body))
        if self.path == "/v1/files":
            self._json({"id": "file-input"})
        elif self.path == "/v1/batches":
            self._json(type(self).create_response)
        else:
            self.send_error(404)

    def do_GET(self) -> None:
        self.requests.append(("GET", self.path, dict(self.headers), b""))
        if self.path == "/v1/batches/batch_123":
            self._json(type(self).snapshot_response)
        elif self.path == "/v1/files/file-output/content":
            encoded = "".join(
                json.dumps(document) + "\n" for document in type(self).result_documents
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/jsonl")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)
        elif self.path.startswith("/v1/batches/batch_123/results"):
            self._json({"results": type(self).xai_result_items})
        else:
            self.send_error(404)

    def log_message(self, format: str, *args: object) -> None:
        return


@pytest.fixture
def fake_batch() -> tuple[str, list[tuple[str, str, dict[str, str], bytes]]]:
    _FakeBatchHandler.requests = []
    _FakeBatchHandler.create_response = {
        "id": "batch_123",
        "status": "validating",
        "request_counts": {"total": 1, "completed": 0, "failed": 0},
    }
    _FakeBatchHandler.snapshot_response = {
        "id": "batch_123",
        "status": "completed",
        "request_counts": {"total": 1, "completed": 1, "failed": 0},
        "output_file_id": "file-output",
    }
    _FakeBatchHandler.result_documents = []
    _FakeBatchHandler.xai_result_items = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeBatchHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield f"http://{host}:{port}/v1", _FakeBatchHandler.requests
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def _submit(
    tmp_path: Path,
    base_url: str,
    modality: str,
    contents: str,
    *,
    model: str,
    filename: str = "requests.jsonl",
    extra: list[str] | None = None,
    env: dict[str, str] | None = None,
) -> object:
    source = tmp_path / filename
    source.write_text(contents)
    return CliRunner().invoke(
        cli,
        [
            "--json",
            "--registry",
            str(tmp_path / "registry.sqlite3"),
            "submit",
            modality,
            str(source),
            "--model",
            model,
            "--base-url",
            base_url,
            "--api-key-env",
            "TEST_KEY",
            *(extra or []),
        ],
        env={"TEST_KEY": "secret", **(env or {})},
    )


def _run(
    tmp_path: Path,
    base_url: str,
    modality: str,
    contents: str,
    *,
    model: str,
    filename: str = "requests.jsonl",
    extra: list[str] | None = None,
    env: dict[str, str] | None = None,
) -> object:
    source = tmp_path / filename
    source.write_text(contents)
    return CliRunner().invoke(
        cli,
        [
            "--json",
            "--registry",
            str(tmp_path / "registry.sqlite3"),
            "run",
            modality,
            str(source),
            "--model",
            model,
            "--base-url",
            base_url,
            "--api-key-env",
            "TEST_KEY",
            *(extra or []),
        ],
        env={"TEST_KEY": "secret", **(env or {})},
    )


def _upload_lines(
    requests: list[tuple[str, str, dict[str, str], bytes]],
) -> list[dict[str, object]]:
    upload = next(body for method, path, _, body in requests if path == "/v1/files")
    boundary = upload.split(b"\r\n\r\n", 1)[1].rsplit(b"\r\n--", 1)[0]
    return [json.loads(line) for line in boundary.splitlines() if line.strip().startswith(b"{")]


def test_submit_image_edits_emits_registered_job_and_edit_endpoint(
    tmp_path: Path,
    fake_batch: tuple[str, list[tuple[str, str, dict[str, str], bytes]]],
) -> None:
    base_url, provider_requests = fake_batch
    result = _submit(
        tmp_path,
        base_url,
        "image-edits",
        '{"prompt":"make it blue","images":[{"image_url":"https://example.com/a.png"}]}\n',
        model="openai/gpt-image-2.6-flare",
        extra=["--provider-options", '{"outputFormat":"gif","frameCount":8,"frameDurationMs":120}'],
    )

    assert result.exit_code == 0, result.stderr
    job = json.loads(result.stdout)["job"]
    assert job["modality"] == "image-edits"
    lines = _upload_lines(provider_requests)
    assert lines[0]["url"] == "/v1/images/edits"
    assert lines[0]["body"]["images"] == [{"image_url": "https://example.com/a.png"}]
    assert lines[0]["body"]["output_format"] == "gif"
    assert lines[0]["body"]["frame_count"] == 8
    assert lines[0]["body"]["frame_duration_ms"] == 120


def test_native_image_edit_count_needs_large_batch_authorization(
    tmp_path: Path,
    fake_batch: tuple[str, list[tuple[str, str, dict[str, str], bytes]]],
) -> None:
    base_url, requests = fake_batch
    result = _submit(
        tmp_path,
        base_url,
        "image-edits",
        '{"prompt":"Crop.","images":[{"file_id":"photo"}]}\n' * 11,
        model="openai/gpt-image-2.6-flare",
        extra=["--provider-options", '{"n":10}'],
    )
    assert result.exit_code == 2
    error = json.loads(result.stderr)["error"]
    assert error["code"] == "large_batch_not_allowed"
    assert "110 requested generated images" in error["message"]
    assert not requests


@pytest.mark.parametrize(
    ("extra", "endpoint", "content_key"),
    [
        ([], "/v1/responses", "input"),
        (["--endpoint", "chat-completions"], "/v1/chat/completions", "messages"),
    ],
)
def test_xai_text_defaults_to_responses_and_allows_chat(
    tmp_path: Path,
    fake_batch: tuple[str, list[tuple[str, str, dict[str, str], bytes]]],
    extra: list[str],
    endpoint: str,
    content_key: str,
) -> None:
    base_url, requests = fake_batch
    _FakeBatchHandler.create_response = {
        "batch_id": "batch_123",
        "state": {"num_requests": 1, "num_pending": 1},
    }
    result = _submit(
        tmp_path,
        base_url,
        "text",
        '{"prompt":"hello"}\n',
        model="xai/grok-4.7",
        extra=[*extra, "--provider-options", '{"topLogprobs":2,"reasoningEffort":"high"}'],
    )
    assert result.exit_code == 0, result.stderr
    (line,) = _upload_lines(requests)
    assert line["url"] == endpoint
    assert line["body"][content_key][0]["role"] == "user"
    assert line["body"]["top_logprobs"] == 2
    if endpoint == "/v1/responses":
        assert line["body"]["reasoning"]["effort"] == "high"
    else:
        assert line["body"]["reasoning_effort"] == "high"


def test_xai_edit_upload_uses_the_stored_image(
    tmp_path: Path,
    fake_batch: tuple[str, list[tuple[str, str, dict[str, str], bytes]]],
) -> None:
    base_url, requests = fake_batch
    _FakeBatchHandler.create_response = {
        "batch_id": "batch_123",
        "state": {"num_requests": 1, "num_pending": 1},
    }
    result = _submit(
        tmp_path,
        base_url,
        "image-edits",
        '{"prompt":"make it blue","images":[{"file_id":"file_photo"}]}\n',
        model="xai/grok-imagine-image-2.0",
    )
    assert result.exit_code == 0, result.stderr
    (line,) = _upload_lines(requests)
    assert line["url"] == "/v1/images/edits"
    assert line["body"]["image"] == {"file_id": "file_photo"}


def test_run_image_edits_streams_normalized_images(
    tmp_path: Path,
    fake_batch: tuple[str, list[tuple[str, str, dict[str, str], bytes]]],
) -> None:
    base_url, _ = fake_batch
    _FakeBatchHandler.result_documents = [
        {
            "custom_id": "request-0",
            "response": {
                "status_code": 200,
                "body": {"data": [{"url": "https://example.com/edited.png"}]},
            },
        }
    ]
    result = _run(
        tmp_path,
        base_url,
        "image-edits",
        '{"prompt":"make it blue","images":[{"image_url":"https://example.com/a.png"}]}\n',
        model="openai/gpt-image-1",
    )

    assert result.exit_code == 0, result.stderr
    document = json.loads(result.stdout)
    assert document["job"]["modality"] == "image-edits"
    assert document["results"][0]["images"] == [{"url": "https://example.com/edited.png"}]


def test_submit_moderations_emits_registered_job_and_endpoint(
    tmp_path: Path,
    fake_batch: tuple[str, list[tuple[str, str, dict[str, str], bytes]]],
) -> None:
    base_url, provider_requests = fake_batch
    result = _submit(
        tmp_path,
        base_url,
        "moderations",
        "check this text\n",
        model="openai/omni-moderation-latest",
        filename="requests.txt",
    )

    assert result.exit_code == 0, result.stderr
    job = json.loads(result.stdout)["job"]
    assert job["modality"] == "moderations"
    lines = _upload_lines(provider_requests)
    assert lines[0]["url"] == "/v1/moderations"
    assert lines[0]["body"] == {
        "input": "check this text",
        "model": "omni-moderation-latest",
    }


def test_run_moderations_streams_normalized_flag(
    tmp_path: Path,
    fake_batch: tuple[str, list[tuple[str, str, dict[str, str], bytes]]],
) -> None:
    base_url, _ = fake_batch
    _FakeBatchHandler.result_documents = [
        {
            "custom_id": "request-0",
            "response": {
                "status_code": 200,
                "body": {
                    "results": [
                        {
                            "flagged": True,
                            "categories": {"violence": True},
                            "category_scores": {"violence": 0.9},
                        }
                    ]
                },
            },
        }
    ]
    result = _run(
        tmp_path,
        base_url,
        "moderations",
        "check this text\n",
        model="openai/omni-moderation-latest",
        filename="requests.txt",
    )

    assert result.exit_code == 0, result.stderr
    document = json.loads(result.stdout)
    assert document["results"][0]["moderation"]["flagged"] is True


def test_submit_transcriptions_emits_groq_body_and_endpoint(
    tmp_path: Path,
    fake_batch: tuple[str, list[tuple[str, str, dict[str, str], bytes]]],
) -> None:
    base_url, provider_requests = fake_batch
    result = _submit(
        tmp_path,
        base_url,
        "transcriptions",
        "https://example.com/audio.mp3\n",
        model="groq/whisper-large-v3",
        filename="requests.txt",
        extra=["--language", "en", "--timestamp-granularity", "word"],
    )

    assert result.exit_code == 0, result.stderr
    job = json.loads(result.stdout)["job"]
    assert job["modality"] == "transcriptions"
    lines = _upload_lines(provider_requests)
    assert lines[0]["url"] == "/v1/audio/transcriptions"
    assert lines[0]["body"]["url"] == "https://example.com/audio.mp3"
    assert lines[0]["body"]["language"] == "en"
    assert lines[0]["body"]["timestamp_granularities"] == ["word"]
    assert lines[0]["body"]["response_format"] == "verbose_json"


def test_run_transcriptions_streams_text_and_segments(
    tmp_path: Path,
    fake_batch: tuple[str, list[tuple[str, str, dict[str, str], bytes]]],
) -> None:
    base_url, _ = fake_batch
    _FakeBatchHandler.result_documents = [
        {
            "custom_id": "request-0",
            "response": {
                "status_code": 200,
                "body": {
                    "text": "hello",
                    "segments": [{"text": "hello", "start": 0.0, "end": 1.0}],
                },
            },
        }
    ]
    result = _run(
        tmp_path,
        base_url,
        "transcriptions",
        "https://example.com/audio.mp3\n",
        model="groq/whisper-large-v3",
        filename="requests.txt",
    )

    assert result.exit_code == 0, result.stderr
    document = json.loads(result.stdout)
    assert document["results"][0]["text"] == "hello"
    assert document["results"][0]["segments"] == [
        {"text": "hello", "start_second": 0.0, "end_second": 1.0}
    ]


def test_submit_translations_emits_endpoint(
    tmp_path: Path,
    fake_batch: tuple[str, list[tuple[str, str, dict[str, str], bytes]]],
) -> None:
    base_url, provider_requests = fake_batch
    result = _submit(
        tmp_path,
        base_url,
        "translations",
        "https://example.com/audio.mp3\n",
        model="groq/whisper-large-v3",
        filename="requests.txt",
    )

    assert result.exit_code == 0, result.stderr
    job = json.loads(result.stdout)["job"]
    assert job["modality"] == "translations"
    lines = _upload_lines(provider_requests)
    assert lines[0]["url"] == "/v1/audio/translations"


def test_run_translations_streams_normalized_text(
    tmp_path: Path,
    fake_batch: tuple[str, list[tuple[str, str, dict[str, str], bytes]]],
) -> None:
    base_url, _ = fake_batch
    _FakeBatchHandler.result_documents = [
        {
            "custom_id": "request-0",
            "response": {"status_code": 200, "body": {"text": "bonjour"}},
        }
    ]
    result = _run(
        tmp_path,
        base_url,
        "translations",
        "https://example.com/audio.mp3\n",
        model="groq/whisper-large-v3",
        filename="requests.txt",
    )

    assert result.exit_code == 0, result.stderr
    document = json.loads(result.stdout)
    assert document["results"][0]["text"] == "bonjour"


def test_submit_videos_emits_xai_generation_endpoint(
    tmp_path: Path,
    fake_batch: tuple[str, list[tuple[str, str, dict[str, str], bytes]]],
) -> None:
    base_url, provider_requests = fake_batch
    _FakeBatchHandler.create_response = {
        "batch_id": "batch_123",
        "state": {"num_requests": 1, "num_pending": 1},
    }
    result = _submit(
        tmp_path,
        base_url,
        "videos",
        "a spaceship over mars\n",
        model="xai/grok-imagine-video",
        filename="requests.txt",
        extra=["--duration", "8", "--aspect-ratio", "16:9", "--resolution", "1280x720"],
    )

    assert result.exit_code == 0, result.stderr
    job = json.loads(result.stdout)["job"]
    assert job["modality"] == "videos"
    assert job["provider"] == "xai"
    lines = _upload_lines(provider_requests)
    assert lines[0]["url"] == "/v1/videos/generations"
    assert lines[0]["body"]["duration"] == 8
    assert lines[0]["body"]["aspect_ratio"] == "16:9"
    assert lines[0]["body"]["resolution"] == "720p"


def test_run_videos_streams_signed_urls(
    tmp_path: Path,
    fake_batch: tuple[str, list[tuple[str, str, dict[str, str], bytes]]],
) -> None:
    base_url, _ = fake_batch
    _FakeBatchHandler.create_response = {
        "batch_id": "batch_123",
        "state": {"num_requests": 1, "num_pending": 1},
    }
    _FakeBatchHandler.snapshot_response = {
        "batch_id": "batch_123",
        "state": {"num_requests": 1, "num_pending": 0, "num_success": 1},
    }
    _FakeBatchHandler.xai_result_items = [
        {
            "batch_request_id": "request-0",
            "batch_result": {
                "response": {
                    "video_generate_completion": {
                        "video": {"url": "https://example.com/video.mp4", "duration": 8.0}
                    }
                }
            },
        }
    ]
    result = _run(
        tmp_path,
        base_url,
        "videos",
        "a spaceship over mars\n",
        model="xai/grok-imagine-video",
        filename="requests.txt",
    )

    assert result.exit_code == 0, result.stderr
    document = json.loads(result.stdout)
    assert document["job"]["modality"] == "videos"
    assert document["results"][0]["videos"] == [
        {"url": "https://example.com/video.mp4", "duration_seconds": 8.0}
    ]


def test_submit_text_azure_uses_api_key_and_chat_completions_endpoint(
    tmp_path: Path,
    fake_batch: tuple[str, list[tuple[str, str, dict[str, str], bytes]]],
) -> None:
    base_url, provider_requests = fake_batch
    result = _submit(
        tmp_path,
        base_url,
        "text",
        '{"prompt":"hello"}\n',
        model="azure/gpt-4o-batch",
    )

    assert result.exit_code == 0, result.stderr
    job = json.loads(result.stdout)["job"]
    assert job["provider"] == "azure"
    upload_headers = next(
        headers for _, path, headers, _ in provider_requests if path == "/v1/files"
    )
    assert upload_headers["api-key"] == "secret"
    assert "Authorization" not in upload_headers
    create = next(body for _, path, _, body in provider_requests if path == "/v1/batches")
    assert json.loads(create)["endpoint"] == "/v1/chat/completions"


@pytest.mark.parametrize("key_env", [None, "AZURE_API_KEY", "WORK_API_KEY"])
def test_azure_gateway_sends_only_selected_credentials_when_saving_and_resuming(
    tmp_path: Path,
    fake_batch: tuple[str, list[tuple[str, str, dict[str, str], bytes]]],
    key_env: str | None,
) -> None:
    base_url, requests = fake_batch
    config = tmp_path / "config.toml"
    config.write_text(
        f'schema_version = 1\n[profiles.work.providers.azure]\nbase_url = "{base_url}"\n'
        + (f'api_key_env = "{key_env}"\n' if key_env else "")
        + '[profiles.work.providers.azure.header_env]\nAuthorization = "GATEWAY_AUTH"\n'
    )
    root = ["--config", str(config), "--registry", str(tmp_path / "registry.sqlite3")]
    env = {"AZURE_API_KEY": "default", "WORK_API_KEY": "selected", "GATEWAY_AUTH": "Bearer test"}
    flags = ["--base-url", base_url, "--header-env", "Authorization=GATEWAY_AUTH"]
    if key_env:
        flags.extend(["--api-key-env", key_env])
    runner = CliRunner()
    saved = runner.invoke(
        cli, [*root, "status", "azure:batch_123", "--save", "--name", "reports", *flags], env=env
    )
    assert saved.exit_code == 0, saved.stderr
    resumed = runner.invoke(cli, [*root, "--profile", "work", "status", "reports"], env=env)
    assert resumed.exit_code == 0, resumed.stderr
    assert len(requests) == 2
    for _, _, headers, _ in requests:
        assert headers["authorization"] == "Bearer test"
        assert headers.get("api-key") == (env[key_env] if key_env else None)


def test_azure_recovery_replays_a_key_override_with_the_profile_header(
    tmp_path: Path,
    fake_batch: tuple[str, list[tuple[str, str, dict[str, str], bytes]]],
) -> None:
    base_url, requests = fake_batch
    config = tmp_path / "config.toml"
    config.write_text(
        f'schema_version = 1\n[profiles.work.providers.azure]\nbase_url = "{base_url}"\n'
        '[profiles.work.providers.azure.header_env]\nAuthorization = "GATEWAY_AUTH"\n'
    )
    source = tmp_path / "input.txt"
    source.write_text("hello\n")
    # A file as the registry parent forces a local failure after the provider accepts the job.
    other = tmp_path / "other.toml"
    other.write_text(
        'schema_version = 1\ndefault_profile = "other"\n'
        '[profiles.other.providers.azure.header_env]\nX-Api-Key = "OTHER_KEY"\n'
    )
    env = {
        "WORK_API_KEY": "selected",
        "GATEWAY_AUTH": "Bearer test",
        "BATCHWORK_CONFIG": str(other),
        "OTHER_KEY": "unrelated",
    }
    runner = CliRunner()
    result = runner.invoke(
        cli,
        [
            "--json",
            "--config",
            str(config),
            "--profile",
            "work",
            "--registry",
            str(source / "registry.sqlite3"),
            "submit",
            "text",
            str(source),
            "--model",
            "azure/reports",
            "--api-key-env",
            "WORK_API_KEY",
        ],
        env=env,
    )
    assert result.exit_code == 8, result.stderr
    command = json.loads(result.stderr)["error"]["recovery"]["command"]
    assert command[:3] == ["batchwork", "status", "azure:batch_123"]
    resumed = runner.invoke(cli, command[1:], env=env)
    assert resumed.exit_code == 0, resumed.stderr
    assert len(requests) == 3
    for _, _, headers, _ in requests:
        assert headers["authorization"] == "Bearer test"
        assert headers["api-key"] == "selected"
        assert "x-api-key" not in headers


def test_azure_responses_preserves_cli_options_and_resource_key_alias(
    tmp_path: Path,
    fake_batch: tuple[str, list[tuple[str, str, dict[str, str], bytes]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_url, requests = fake_batch
    source = tmp_path / "azure.jsonl"
    source.write_text('{"prompt":"hello"}\n')
    monkeypatch.delenv("AZURE_API_KEY", raising=False)
    result = CliRunner().invoke(
        cli,
        [
            "--json",
            "--registry",
            str(tmp_path / "registry.sqlite3"),
            "submit",
            "text",
            str(source),
            "--model",
            "azure/my-deployment",
            "--base-url",
            base_url,
            "--endpoint",
            "responses",
            "--provider-options",
            '{"instructions":"Keep it short."}',
        ],
        env={"AZURE_OPENAI_API_KEY": "test-fallback"},
    )

    assert result.exit_code == 0, result.stderr
    upload, create = requests
    assert upload[2]["api-key"] == "test-fallback"
    assert b'"url":"/v1/responses"' in upload[3]
    assert b'"instructions":"Keep it short."' in upload[3]
    assert json.loads(create[3])["endpoint"] == "/v1/chat/completions"


def test_output_dir_rejects_direct_non_image_job(
    tmp_path: Path,
    fake_batch: tuple[str, list[tuple[str, str, dict[str, str], bytes]]],
) -> None:
    base_url, _ = fake_batch
    result = CliRunner().invoke(
        cli,
        [
            "--json",
            "results",
            "xai:batch_123",
            "--output-dir",
            str(tmp_path / "out"),
            "--base-url",
            base_url,
            "--api-key-env",
            "TEST_KEY",
        ],
        env={"TEST_KEY": "secret"},
    )

    assert result.exit_code == 2
    assert "requires --modality images" in result.stderr
