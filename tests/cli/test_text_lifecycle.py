from __future__ import annotations

import json
import os
import signal
import socket
import sqlite3
import subprocess
import sysconfig
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar

import pytest

from batchwork.cli._commands import CLI_HELP_PATHS

if os.name != "nt":
    import pty


class _LifecycleHandler(BaseHTTPRequestHandler):
    requests: ClassVar[list[tuple[str, str]]] = []
    statuses: ClassVar[list[str]] = []
    batch_usage: ClassVar[list[dict[str, object] | None]] = [None]
    result_documents: ClassVar[list[dict[str, object]]] = []
    result_gate: ClassVar[threading.Event | None] = None
    result_status: ClassVar[int] = 200
    snapshot_http_statuses: ClassVar[list[int]] = [200]
    snapshot_retry_after: ClassVar[str | None] = None
    break_result_stream_after_first: ClassVar[bool] = False
    batch_create_gate: ClassVar[threading.Event | None] = None
    oversized_snapshot: ClassVar[bool] = False

    def _json(self, document: object) -> None:
        encoded = json.dumps(document).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Request-ID", "req_safe")
        self.end_headers()
        self.wfile.write(encoded)

    def do_POST(self) -> None:
        self.requests.append(("POST", self.path))
        length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(length)
        if self.path == "/v1/files":
            self._json({"id": "file-input"})
        elif self.path == "/v1/batches":
            if self.batch_create_gate is not None:
                self.batch_create_gate.wait(timeout=5)
            self._json(
                {
                    "id": "batch_123",
                    "status": "validating",
                    "request_counts": {"total": 1, "completed": 0, "failed": 0},
                }
            )
        elif self.path == "/v1/batches/batch_123/cancel":
            self._json({})
        else:
            self.send_error(404)

    def do_GET(self) -> None:
        self.requests.append(("GET", self.path))
        if self.path == "/v1/batches/batch_123":
            response_status = (
                self.snapshot_http_statuses.pop(0)
                if len(self.snapshot_http_statuses) > 1
                else self.snapshot_http_statuses[0]
            )
            if response_status != 200:
                self.send_response(response_status)
                if self.snapshot_retry_after is not None:
                    self.send_header("Retry-After", self.snapshot_retry_after)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if self.oversized_snapshot:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(320 * 1024 * 1024 + 1))
                self.end_headers()
                return
            status = self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
            usage = self.batch_usage.pop(0) if len(self.batch_usage) > 1 else self.batch_usage[0]
            terminal = status in {"completed", "failed", "expired", "cancelled"}
            total = len(self.result_documents)
            self._json(
                {
                    "id": "batch_123",
                    "status": status,
                    "request_counts": {
                        "total": total,
                        "completed": total if status == "completed" else 0,
                        "failed": total if status == "failed" else 0,
                    },
                    **({"output_file_id": "file-output"} if terminal else {}),
                    **({"usage": usage} if usage is not None else {}),
                }
            )
        elif self.path == "/v1/files/file-output/content":
            if self.result_status != 200:
                self.send_response(self.result_status)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/jsonl")
            if self.break_result_stream_after_first:
                self.send_header("Content-Length", "9999")
            self.end_headers()
            for index, document in enumerate(self.result_documents):
                self.wfile.write((json.dumps(document) + "\n").encode())
                self.wfile.flush()
                if index == 0 and self.break_result_stream_after_first:
                    self.connection.shutdown(socket.SHUT_RDWR)
                    self.connection.close()
                    return
                if index == 0 and self.result_gate is not None:
                    self.result_gate.wait(timeout=2)
        else:
            self.send_error(404)

    def log_message(self, format: str, *args: object) -> None:
        return


@pytest.fixture
def lifecycle_provider() -> tuple[str, type[_LifecycleHandler]]:
    _LifecycleHandler.requests = []
    _LifecycleHandler.statuses = ["completed"]
    _LifecycleHandler.batch_usage = [None]
    _LifecycleHandler.result_documents = [
        {
            "custom_id": "request-0",
            "response": {
                "status_code": 200,
                "body": {"choices": [{"message": {"content": "hello"}}]},
            },
        }
    ]
    _LifecycleHandler.result_gate = None
    _LifecycleHandler.result_status = 200
    _LifecycleHandler.snapshot_http_statuses = [200]
    _LifecycleHandler.snapshot_retry_after = None
    _LifecycleHandler.break_result_stream_after_first = False
    _LifecycleHandler.batch_create_gate = None
    _LifecycleHandler.oversized_snapshot = False
    server = ThreadingHTTPServer(("127.0.0.1", 0), _LifecycleHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield f"http://{host}:{port}/v1", _LifecycleHandler
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def _batchwork() -> str:
    executable = Path(sysconfig.get_path("scripts")) / (
        "batchwork.exe" if os.name == "nt" else "batchwork"
    )
    assert executable.is_file()
    return str(executable)


def _environment() -> dict[str, str]:
    environment = os.environ.copy()
    environment["TEST_OPENAI_KEY"] = "secret"
    environment["NO_COLOR"] = "1"
    return environment


def _direct(base_url: str) -> list[str]:
    return [
        "openai:batch_123",
        "--base-url",
        base_url,
        "--api-key-env",
        "TEST_OPENAI_KEY",
    ]


def _run_with_tty(
    arguments: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    tty_stream: str,
) -> tuple[int, str, str]:
    try:
        master, slave = pty.openpty()
    except OSError as error:
        pytest.skip(f"pseudo-terminal unavailable: {error}")
    stdout: int | subprocess.PIPE = slave if tty_stream == "stdout" else subprocess.PIPE
    stderr: int | subprocess.PIPE = slave if tty_stream == "stderr" else subprocess.PIPE
    process = subprocess.Popen(
        arguments,
        cwd=cwd,
        env=env,
        stdout=stdout,
        stderr=stderr,
    )
    os.close(slave)
    chunks: list[bytes] = []
    while True:
        try:
            chunk = os.read(master, 4096)
        except OSError:
            break
        if not chunk:
            break
        chunks.append(chunk)
    os.close(master)
    piped_stdout = process.stdout.read() if process.stdout is not None else b""
    piped_stderr = process.stderr.read() if process.stderr is not None else b""
    returncode = process.wait(timeout=5)
    tty_output = b"".join(chunks)
    if tty_stream == "stdout":
        piped_stdout = tty_output
    else:
        piped_stderr = tty_output
    return returncode, piped_stdout.decode(), piped_stderr.decode()


@pytest.mark.skipif(os.name == "nt", reason="POSIX pseudo-terminal behavior")
@pytest.mark.parametrize("path", CLI_HELP_PATHS)
def test_every_installed_command_help_path_has_clean_pseudo_terminal_behavior(
    path: tuple[str, ...],
    tmp_path: Path,
) -> None:
    environment = _environment()
    environment["BATCHWORK_CONFIG"] = str(tmp_path / "missing.toml")
    environment["BATCHWORK_REGISTRY"] = str(tmp_path / "missing.sqlite3")

    returncode, stdout, stderr = _run_with_tty(
        [_batchwork(), *path, "--help"],
        cwd=tmp_path,
        env=environment,
        tty_stream="stdout",
    )

    assert returncode == 0, stderr
    assert stdout.startswith("Usage: batchwork")
    assert stderr == ""


@pytest.mark.skipif(os.name == "nt", reason="POSIX pseudo-terminal behavior")
def test_installed_status_defaults_to_human_output_on_interactive_stdout(
    tmp_path: Path,
    lifecycle_provider: tuple[str, type[_LifecycleHandler]],
) -> None:
    base_url, _ = lifecycle_provider

    returncode, stdout, stderr = _run_with_tty(
        [_batchwork(), "status", *_direct(base_url)],
        cwd=tmp_path,
        env=_environment(),
        tty_stream="stdout",
    )

    assert returncode == 0, stderr
    assert "Job status" in stdout
    assert "openai:batch_123" in stdout
    assert not stdout.lstrip().startswith("{")
    assert stderr == ""


@pytest.mark.skipif(os.name == "nt", reason="POSIX pseudo-terminal behavior")
def test_installed_creation_and_lifecycle_commands_use_human_terminal_output(
    tmp_path: Path,
    lifecycle_provider: tuple[str, type[_LifecycleHandler]],
) -> None:
    base_url, handler = lifecycle_provider
    source = tmp_path / "requests.jsonl"
    source.write_text('{"prompt":"hello"}\n')
    route = [
        "--model",
        "openai/gpt-test",
        "--base-url",
        base_url,
        "--api-key-env",
        "TEST_OPENAI_KEY",
    ]

    commands = [
        (
            [
                _batchwork(),
                "--registry",
                str(tmp_path / "submit.sqlite3"),
                "submit",
                "text",
                str(source),
                *route,
            ],
            "Job submitted",
        ),
        ([_batchwork(), "results", *_direct(base_url)], "Results"),
        ([_batchwork(), "cancel", *_direct(base_url)], "Job completed"),
    ]
    for arguments, expected in commands:
        returncode, stdout, stderr = _run_with_tty(
            arguments,
            cwd=tmp_path,
            env=_environment(),
            tty_stream="stdout",
        )
        assert returncode == 0, stderr
        assert expected in stdout
        assert not stdout.lstrip().startswith("{")
        assert stderr == ""

    handler.statuses = ["in_progress", "completed", "completed"]
    # The batch total can arrive on the results refresh after wait has completed.
    handler.batch_usage = [None, None, {"input_tokens": 12, "output_tokens": 0, "total_tokens": 12}]
    handler.result_documents = [
        {
            "custom_id": "request-0",
            "response": {"status_code": 200, "body": {"usage": {"total_tokens": 9}}},
        }
    ]
    returncode, stdout, stderr = _run_with_tty(
        [
            _batchwork(),
            "--registry",
            str(tmp_path / "run.sqlite3"),
            "run",
            "text",
            str(source),
            *route,
            "--poll-interval",
            ".01",
        ],
        cwd=tmp_path,
        env=_environment(),
        tty_stream="stdout",
    )
    assert returncode == 0, stderr
    assert "Job submitted" in stdout
    assert "Job completed" in stdout
    assert "Results" in stdout
    assert "12 input · 0 output · 12 total" in stdout
    assert stdout.count("Tokens") == 1
    assert stderr == ""


def test_batch_tokens_survive_refresh_and_are_listed_offline(
    tmp_path: Path,
    lifecycle_provider: tuple[str, type[_LifecycleHandler]],
) -> None:
    base_url, handler = lifecycle_provider
    handler.batch_usage = [
        {
            "input_tokens": 1200,
            "output_tokens": 30,
            "total_tokens": 1240,
            "input_tokens_details": {"cached_tokens": 500},
            "private": "never persisted",
        }
    ]
    registry = tmp_path / "registry.sqlite3"
    command = [_batchwork(), "--registry", str(registry)]

    def invoke(*args: str) -> str:
        result = subprocess.run(
            [*command, *args], cwd=tmp_path, env=_environment(), capture_output=True, text=True
        )
        assert result.returncode == 0, result.stderr
        assert result.stderr == ""
        return result.stdout

    tokens = "1,200 input · 30 output · 1,240 total"
    saved = invoke("--human", "status", *_direct(base_url), "--save", "--name", "nightly")
    assert tokens in saved and "never persisted" not in saved
    assert tokens in invoke("--human", "wait", "nightly")
    handler.batch_usage = [None]
    handler.result_documents = [
        {
            "custom_id": "request-0",
            "response": {"status_code": 200, "body": {"usage": {"total_tokens": 9}}},
        }
    ]
    assert "9 total" in invoke("--human", "results", "nightly")
    handler.requests.clear()
    assert "1,240" in invoke("--human", "list")
    assert "usage" not in json.loads(invoke("--json", "list"))["jobs"][0]
    assert handler.requests == []
    with sqlite3.connect(registry) as connection:
        assert "never persisted" not in "\n".join(connection.iterdump())


def test_partial_usage_is_marked_and_never_saved_as_a_batch_total(
    tmp_path: Path,
    lifecycle_provider: tuple[str, type[_LifecycleHandler]],
) -> None:
    base_url, handler = lifecycle_provider
    handler.result_documents.append(
        {
            "custom_id": "request-1",
            "response": {"status_code": 200, "body": {"usage": {"total_tokens": 3}}},
        }
    )
    registry = tmp_path / "registry.sqlite3"
    result = subprocess.run(
        [
            _batchwork(),
            "--registry",
            str(registry),
            "--human",
            "results",
            *_direct(base_url),
            "--save",
        ],
        cwd=tmp_path,
        env=_environment(),
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "3 total (partial)" in result.stdout
    with sqlite3.connect(registry) as connection:
        assert connection.execute("SELECT total_tokens FROM jobs").fetchone() == (None,)


@pytest.mark.parametrize("mode", ["--human", "--json", "--jsonl"])
def test_results_sum_usage_and_cache_once_in_every_mode(
    tmp_path: Path,
    lifecycle_provider: tuple[str, type[_LifecycleHandler]],
    mode: str,
) -> None:
    base_url, handler = lifecycle_provider
    handler.result_documents = [
        {
            "custom_id": str(index),
            "response": {"status_code": 200, "body": {"usage": usage}},
        }
        for index, usage in enumerate(
            [
                {"prompt_tokens": 10, "completion_tokens": 4},
                {"input_tokens": 5, "output_tokens": 2, "total_tokens": 8},
            ]
        )
    ]
    command = [_batchwork(), "--registry", str(tmp_path / "registry.sqlite3")]
    for selector in ([*_direct(base_url), "--save", "--name", "nightly"], ["nightly"]):
        result = subprocess.run(
            [*command, mode, "results", *selector],
            cwd=tmp_path,
            env=_environment(),
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        if mode == "--human":
            assert "15 input · 6 output · 22 total" in result.stdout
        elif mode == "--json":
            assert len(json.loads(result.stdout)["results"]) == 2
        else:
            assert [json.loads(line)["type"] for line in result.stdout.splitlines()] == [
                "result",
                "result",
            ]
    listing = subprocess.run(
        [*command, "--human", "list"],
        cwd=tmp_path,
        env={"COLUMNS": "55"},
        capture_output=True,
        text=True,
    )
    assert listing.returncode == 0, listing.stderr
    assert "15 input · 6 output · 22 total" in listing.stdout


@pytest.mark.skipif(os.name == "nt", reason="POSIX pseudo-terminal behavior")
def test_installed_local_commands_cover_terminal_and_redirected_stream_contracts(
    tmp_path: Path,
) -> None:
    registry = tmp_path / "registry.sqlite3"
    common = [_batchwork(), "--registry", str(registry)]
    success_commands = [
        [*common, "config", "path"],
        [*common, "config", "validate"],
        [*common, "config", "show"],
        [*common, "list"],
        [*common, "prune", "--older-than", "1d"],
        [*common, "registry", "reset", "--backup"],
        [*common, "registry", "check"],
    ]

    for arguments in success_commands:
        returncode, stdout, stderr = _run_with_tty(
            arguments,
            cwd=tmp_path,
            env=_environment(),
            tty_stream="stdout",
        )
        assert returncode == 0, stderr
        assert stdout.strip()
        assert not stdout.lstrip().startswith("{")
        assert stderr == ""

        redirected = subprocess.run(
            arguments,
            cwd=tmp_path,
            env=_environment(),
            capture_output=True,
            text=True,
            check=False,
        )
        assert redirected.returncode == 0, redirected.stderr
        assert json.loads(redirected.stdout)["schema_version"] == 1
        assert redirected.stderr == ""

    missing = [*common, "forget", "missing-job"]
    returncode, stdout, stderr = _run_with_tty(
        missing,
        cwd=tmp_path,
        env=_environment(),
        tty_stream="stdout",
    )
    assert returncode == 8
    assert stdout == ""
    assert "Error" in stderr

    redirected = subprocess.run(
        missing,
        cwd=tmp_path,
        env=_environment(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert redirected.returncode == 8
    assert redirected.stdout == ""
    assert json.loads(redirected.stderr)["type"] == "error"


@pytest.mark.skipif(os.name == "nt", reason="POSIX pseudo-terminal behavior")
def test_installed_wait_progress_uses_interactive_stderr_only(
    tmp_path: Path,
    lifecycle_provider: tuple[str, type[_LifecycleHandler]],
) -> None:
    base_url, handler = lifecycle_provider
    handler.statuses = ["in_progress", "in_progress", "completed"]

    returncode, stdout, stderr = _run_with_tty(
        [_batchwork(), "wait", *_direct(base_url), "--poll-interval", ".01"],
        cwd=tmp_path,
        env=_environment(),
        tty_stream="stderr",
    )

    assert returncode == 0, stderr
    assert json.loads(stdout)["type"] == "snapshot"
    assert "Waiting  in_progress  0/1 finished" in stderr
    assert "Waiting  completed  1/1 finished" in stderr
    assert stderr.count("Waiting  in_progress") == 1


def test_installed_results_redirected_default_is_jsonl(
    tmp_path: Path,
    lifecycle_provider: tuple[str, type[_LifecycleHandler]],
) -> None:
    base_url, _ = lifecycle_provider

    result = subprocess.run(
        [_batchwork(), "results", *_direct(base_url)],
        cwd=tmp_path,
        env=_environment(),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert [json.loads(line)["type"] for line in result.stdout.splitlines()] == ["result"]
    assert result.stderr == ""


@pytest.mark.parametrize(("terminal", "exit_code"), (("completed", 0), ("failed", 6)))
def test_installed_run_text_emits_identity_snapshot_and_terminal_results(
    tmp_path: Path,
    lifecycle_provider: tuple[str, type[_LifecycleHandler]],
    terminal: str,
    exit_code: int,
) -> None:
    base_url, handler = lifecycle_provider
    handler.statuses = ["in_progress", terminal, terminal]
    source = tmp_path / "requests.jsonl"
    source.write_text('{"prompt":"private"}\n')

    result = subprocess.run(
        [
            _batchwork(),
            "--jsonl",
            "--registry",
            str(tmp_path / "registry.sqlite3"),
            "run",
            "text",
            str(source),
            "--model",
            "openai/gpt-test",
            "--base-url",
            base_url,
            "--api-key-env",
            "TEST_OPENAI_KEY",
            "--poll-interval",
            ".01",
        ],
        cwd=tmp_path,
        env=_environment(),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == exit_code, result.stderr
    assert [json.loads(line)["type"] for line in result.stdout.splitlines()] == [
        "job",
        "snapshot",
        "result",
    ]
    if terminal == "completed":
        assert result.stderr == ""
    else:
        error = json.loads(result.stderr)["error"]
        assert error["code"] == "terminal_partial_results"
        assert error["item_successes"] == 1
        assert error["item_failures"] == 0
    assert handler.requests == [
        ("POST", "/v1/files"),
        ("POST", "/v1/batches"),
        ("GET", "/v1/batches/batch_123"),
        ("GET", "/v1/batches/batch_123"),
        ("GET", "/v1/batches/batch_123"),
        ("GET", "/v1/files/file-output/content"),
    ]


def test_installed_results_never_waits_for_nonterminal_job(
    tmp_path: Path,
    lifecycle_provider: tuple[str, type[_LifecycleHandler]],
) -> None:
    base_url, handler = lifecycle_provider
    handler.statuses = ["in_progress"]

    result = subprocess.run(
        [_batchwork(), "--json", "results", *_direct(base_url)],
        cwd=tmp_path,
        env=_environment(),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 6
    assert result.stdout == ""
    assert json.loads(result.stderr)["error"]["code"] == "results_not_ready"
    assert handler.requests == [("GET", "/v1/batches/batch_123")]


@pytest.mark.parametrize("command", ["status", "wait", "results"])
def test_lifecycle_commands_fail_closed_on_unknown_provider_status(
    command: str,
    tmp_path: Path,
    lifecycle_provider: tuple[str, type[_LifecycleHandler]],
) -> None:
    base_url, handler = lifecycle_provider
    handler.statuses = ["secret-future-status"]

    result = subprocess.run(
        [_batchwork(), "--json", command, *_direct(base_url)],
        cwd=tmp_path,
        env=_environment(),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 5
    assert result.stdout == ""
    error = json.loads(result.stderr)["error"]
    assert error["code"] == "provider_protocol_error"
    assert error["retryable"] is False
    assert error["request_id"] == "req_safe"
    assert "remote job was not modified" in error["message"].lower()
    assert "local state was not advanced" in error["message"].lower()
    assert "secret-future-status" not in result.stderr
    assert handler.requests == [("GET", "/v1/batches/batch_123")]


def test_status_observes_failed_terminal_state_with_success_exit(
    tmp_path: Path,
    lifecycle_provider: tuple[str, type[_LifecycleHandler]],
) -> None:
    base_url, handler = lifecycle_provider
    handler.statuses = ["failed"]

    result = subprocess.run(
        [_batchwork(), "--json", "status", *_direct(base_url)],
        cwd=tmp_path,
        env=_environment(),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert json.loads(result.stdout)["snapshot"]["status"] == "failed"
    assert result.stderr == ""


def test_wait_emits_failed_terminal_snapshot_then_job_state_error(
    tmp_path: Path,
    lifecycle_provider: tuple[str, type[_LifecycleHandler]],
) -> None:
    base_url, handler = lifecycle_provider
    handler.statuses = ["failed"]

    result = subprocess.run(
        [_batchwork(), "--json", "wait", *_direct(base_url)],
        cwd=tmp_path,
        env=_environment(),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 6
    assert json.loads(result.stdout)["snapshot"]["status"] == "failed"
    assert json.loads(result.stderr)["error"]["code"] == "job_failed"


def test_installed_jsonl_results_flush_each_record_as_received(
    tmp_path: Path,
    lifecycle_provider: tuple[str, type[_LifecycleHandler]],
) -> None:
    base_url, handler = lifecycle_provider
    handler.result_documents = [
        *handler.result_documents,
        {
            "custom_id": "request-1",
            "response": {"status_code": 200, "body": {"choices": []}},
        },
    ]
    handler.result_gate = threading.Event()
    process = subprocess.Popen(
        [_batchwork(), "--jsonl", "results", *_direct(base_url)],
        cwd=tmp_path,
        env=_environment(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert process.stdout is not None
    first = process.stdout.readline()
    assert json.loads(first)["result"]["custom_id"] == "request-0"
    assert process.poll() is None
    handler.result_gate.set()
    stdout, stderr = process.communicate(timeout=5)
    assert process.returncode == 0, stderr
    assert json.loads(stdout)["result"]["custom_id"] == "request-1"


def test_jsonl_result_stream_failure_preserves_complete_records_and_counts(
    tmp_path: Path,
    lifecycle_provider: tuple[str, type[_LifecycleHandler]],
) -> None:
    base_url, handler = lifecycle_provider
    handler.break_result_stream_after_first = True

    result = subprocess.run(
        [_batchwork(), "--jsonl", "results", *_direct(base_url)],
        cwd=tmp_path,
        env=_environment(),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 5
    records = [json.loads(line) for line in result.stdout.splitlines()]
    assert [record["result"]["custom_id"] for record in records] == ["request-0"]
    error = json.loads(result.stderr)["error"]
    assert error["code"] == "result_stream_failed"
    assert error["partial_output"] is True
    assert error["records_emitted"] == 1
    assert error["item_successes"] == 1
    assert error["item_failures"] == 0
    assert "canonical job identity and custom_id" in error["message"]
    assert handler.requests.count(("GET", "/v1/files/file-output/content")) == 1


def test_buffered_json_result_failure_keeps_stdout_empty(
    tmp_path: Path,
    lifecycle_provider: tuple[str, type[_LifecycleHandler]],
) -> None:
    base_url, handler = lifecycle_provider
    handler.break_result_stream_after_first = True

    result = subprocess.run(
        [_batchwork(), "--json", "results", *_direct(base_url)],
        cwd=tmp_path,
        env=_environment(),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 5
    assert result.stdout == ""
    error = json.loads(result.stderr)["error"]
    assert error["code"] == "result_stream_failed"
    assert "partial_output" not in error
    assert "records_emitted" not in error
    assert handler.requests.count(("GET", "/v1/files/file-output/content")) == 1


def test_installed_oversized_provider_response_keeps_buffered_json_empty(
    tmp_path: Path,
    lifecycle_provider: tuple[str, type[_LifecycleHandler]],
) -> None:
    base_url, handler = lifecycle_provider
    handler.oversized_snapshot = True

    result = subprocess.run(
        [_batchwork(), "--json", "results", *_direct(base_url)],
        cwd=tmp_path,
        env=_environment(),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 5
    assert result.stdout == ""
    assert json.loads(result.stderr)["error"]["code"] == "provider_protocol_error"
    assert handler.requests == [("GET", "/v1/batches/batch_123")]


@pytest.mark.skipif(os.name == "nt", reason="POSIX directory permissions")
def test_buffered_json_spool_failure_is_local_state_failure(
    tmp_path: Path,
    lifecycle_provider: tuple[str, type[_LifecycleHandler]],
) -> None:
    base_url, handler = lifecycle_provider
    blocked = tmp_path / "blocked-temp"
    blocked.mkdir(mode=0o500)
    environment = _environment()
    environment["TMPDIR"] = str(blocked)
    try:
        result = subprocess.run(
            [_batchwork(), "--json", "results", *_direct(base_url)],
            cwd=tmp_path,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
    finally:
        blocked.chmod(0o700)

    assert result.returncode == 8
    assert result.stdout == ""
    assert json.loads(result.stderr)["error"]["code"] == "output_write_failed"
    assert all(path != "/v1/batches/batch_123/cancel" for _, path in handler.requests)


def test_status_retries_approved_transient_reads_at_most_three_times(
    tmp_path: Path,
    lifecycle_provider: tuple[str, type[_LifecycleHandler]],
) -> None:
    base_url, handler = lifecycle_provider
    handler.snapshot_http_statuses = [503, 503, 503, 200]

    result = subprocess.run(
        [_batchwork(), "--json", "status", *_direct(base_url)],
        cwd=tmp_path,
        env=_environment(),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 5
    assert result.stdout == ""
    assert json.loads(result.stderr)["error"]["code"] == "provider_unavailable"
    assert handler.requests == [("GET", "/v1/batches/batch_123")] * 3


def test_status_recovers_within_safe_read_retry_budget(
    tmp_path: Path,
    lifecycle_provider: tuple[str, type[_LifecycleHandler]],
) -> None:
    base_url, handler = lifecycle_provider
    handler.snapshot_http_statuses = [503, 200]
    handler.snapshot_retry_after = "0"

    result = subprocess.run(
        [_batchwork(), "--json", "status", *_direct(base_url)],
        cwd=tmp_path,
        env=_environment(),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["snapshot"]["status"] == "completed"
    assert handler.requests == [("GET", "/v1/batches/batch_123")] * 2


def test_status_does_not_retry_nonapproved_transient_status(
    tmp_path: Path,
    lifecycle_provider: tuple[str, type[_LifecycleHandler]],
) -> None:
    base_url, handler = lifecycle_provider
    handler.snapshot_http_statuses = [425, 200]

    result = subprocess.run(
        [_batchwork(), "--json", "status", *_direct(base_url)],
        cwd=tmp_path,
        env=_environment(),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 5
    assert handler.requests == [("GET", "/v1/batches/batch_123")]


def test_wait_retry_after_cannot_extend_local_deadline(
    tmp_path: Path,
    lifecycle_provider: tuple[str, type[_LifecycleHandler]],
) -> None:
    base_url, handler = lifecycle_provider
    handler.snapshot_http_statuses = [503, 200]
    handler.snapshot_retry_after = "60"

    result = subprocess.run(
        [
            _batchwork(),
            "--json",
            "wait",
            *_direct(base_url),
            "--timeout",
            ".5s",
        ],
        cwd=tmp_path,
        env=_environment(),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 7
    error = json.loads(result.stderr)["error"]
    assert error["code"] == "wait_timeout"
    assert error["job"] == "openai:batch_123"
    assert handler.requests == [("GET", "/v1/batches/batch_123")]


def test_installed_cancel_is_noop_for_terminal_job(
    tmp_path: Path,
    lifecycle_provider: tuple[str, type[_LifecycleHandler]],
) -> None:
    base_url, handler = lifecycle_provider
    handler.statuses = ["cancelled"]

    result = subprocess.run(
        [_batchwork(), "--json", "cancel", *_direct(base_url)],
        cwd=tmp_path,
        env=_environment(),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["snapshot"]["status"] == "cancelled"
    assert handler.requests == [("GET", "/v1/batches/batch_123")]


def test_cancel_request_with_failed_refresh_reports_uncertain_remote_state(
    tmp_path: Path,
    lifecycle_provider: tuple[str, type[_LifecycleHandler]],
) -> None:
    base_url, handler = lifecycle_provider
    handler.statuses = ["in_progress"]
    handler.snapshot_http_statuses = [200, 503]

    result = subprocess.run(
        [_batchwork(), "--json", "cancel", *_direct(base_url)],
        cwd=tmp_path,
        env=_environment(),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 5
    assert result.stdout == ""
    error = json.loads(result.stderr)["error"]
    assert error["code"] == "cancellation_refresh_failed"
    assert error["cancel_requested"] is True
    assert error["recovery"]["command"][:2] == ["batchwork", "status"]
    assert handler.requests == [
        ("GET", "/v1/batches/batch_123"),
        ("POST", "/v1/batches/batch_123/cancel"),
        ("GET", "/v1/batches/batch_123"),
    ]


def test_unsuccessful_terminal_state_precedes_secondary_result_failure(
    tmp_path: Path,
    lifecycle_provider: tuple[str, type[_LifecycleHandler]],
) -> None:
    base_url, handler = lifecycle_provider
    handler.statuses = ["failed"]
    handler.result_status = 503

    result = subprocess.run(
        [_batchwork(), "--json", "results", *_direct(base_url)],
        cwd=tmp_path,
        env=_environment(),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 6
    assert result.stdout == ""
    error = json.loads(result.stderr)["error"]
    assert error["code"] == "terminal_partial_results"
    assert error["category"] == "job_state"


def test_completed_result_with_item_failure_emits_data_then_exit_six(
    tmp_path: Path,
    lifecycle_provider: tuple[str, type[_LifecycleHandler]],
) -> None:
    base_url, handler = lifecycle_provider
    handler.statuses = ["completed"]
    handler.result_documents = [
        {
            "custom_id": "request-0",
            "response": {
                "status_code": 400,
                "body": {"error": {"message": "provider item detail"}},
            },
        }
    ]

    result = subprocess.run(
        [_batchwork(), "--json", "results", *_direct(base_url)],
        cwd=tmp_path,
        env=_environment(),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 6
    assert json.loads(result.stdout)["results"][0]["status"] == "errored"
    error = json.loads(result.stderr)["error"]
    assert error["code"] == "completed_with_item_failures"
    assert error["item_successes"] == 0
    assert error["item_failures"] == 1


def test_installed_status_accepts_saved_alias_and_bare_explicit_provider(
    tmp_path: Path,
    lifecycle_provider: tuple[str, type[_LifecycleHandler]],
) -> None:
    base_url, handler = lifecycle_provider
    registry = tmp_path / "registry.sqlite3"
    saved = subprocess.run(
        [
            _batchwork(),
            "--json",
            "--registry",
            str(registry),
            "status",
            *_direct(base_url),
            "--save",
            "--name",
            "bw_team",
        ],
        cwd=tmp_path,
        env=_environment(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert saved.returncode == 0, saved.stderr
    assert json.loads(saved.stdout)["job"].startswith("bw_")

    handler.requests = []
    alias = subprocess.run(
        [
            _batchwork(),
            "--json",
            "--registry",
            str(registry),
            "status",
            "bw_team",
        ],
        cwd=tmp_path,
        env=_environment(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert alias.returncode == 0, alias.stderr
    assert handler.requests == [("GET", "/v1/batches/batch_123")]

    handler.requests = []
    bare = subprocess.run(
        [
            _batchwork(),
            "--json",
            "status",
            "batch_123",
            "--provider",
            "openai",
            "--base-url",
            base_url,
            "--api-key-env",
            "TEST_OPENAI_KEY",
        ],
        cwd=tmp_path,
        env=_environment(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert bare.returncode == 0, bare.stderr
    assert handler.requests == [("GET", "/v1/batches/batch_123")]


def test_direct_lifecycle_bypasses_corrupt_registry(
    tmp_path: Path,
    lifecycle_provider: tuple[str, type[_LifecycleHandler]],
) -> None:
    base_url, handler = lifecycle_provider
    registry = tmp_path / "registry.sqlite3"
    registry.write_bytes(b"not sqlite")

    result = subprocess.run(
        [
            _batchwork(),
            "--json",
            "--registry",
            str(registry),
            "status",
            *_direct(base_url),
        ],
        cwd=tmp_path,
        env=_environment(),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["snapshot"]["status"] == "completed"
    assert registry.read_bytes() == b"not sqlite"
    assert handler.requests == [("GET", "/v1/batches/batch_123")]


def test_direct_lifecycle_rejects_invalid_endpoint_before_network(
    tmp_path: Path,
    lifecycle_provider: tuple[str, type[_LifecycleHandler]],
) -> None:
    base_url, handler = lifecycle_provider

    result = subprocess.run(
        [_batchwork(), "--json", "status", *_direct(f"{base_url}?")],
        cwd=tmp_path,
        env=_environment(),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 3
    assert json.loads(result.stderr)["error"]["code"] == "endpoint_invalid"
    assert handler.requests == []


def test_registered_lifecycle_revalidates_endpoint_before_network(
    tmp_path: Path,
    lifecycle_provider: tuple[str, type[_LifecycleHandler]],
) -> None:
    base_url, handler = lifecycle_provider
    registry = tmp_path / "registry.sqlite3"
    saved = subprocess.run(
        [
            _batchwork(),
            "--json",
            "--registry",
            str(registry),
            "status",
            *_direct(base_url),
            "--save",
            "--name",
            "saved-job",
        ],
        cwd=tmp_path,
        env=_environment(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert saved.returncode == 0, saved.stderr
    with sqlite3.connect(registry) as connection:
        connection.execute("UPDATE jobs SET base_url = ?", (f"{base_url}?",))
    handler.requests = []

    result = subprocess.run(
        [
            _batchwork(),
            "--json",
            "--registry",
            str(registry),
            "status",
            "saved-job",
        ],
        cwd=tmp_path,
        env=_environment(),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 3
    assert json.loads(result.stderr)["error"]["code"] == "endpoint_invalid"
    assert handler.requests == []


def test_local_lifecycle_fails_closed_on_corrupt_registry(
    tmp_path: Path,
    lifecycle_provider: tuple[str, type[_LifecycleHandler]],
) -> None:
    _, handler = lifecycle_provider
    registry = tmp_path / "registry.sqlite3"
    registry.write_bytes(b"not sqlite")

    result = subprocess.run(
        [
            _batchwork(),
            "--json",
            "--registry",
            str(registry),
            "status",
            "local-name",
        ],
        cwd=tmp_path,
        env=_environment(),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 8
    assert result.stdout == ""
    assert json.loads(result.stderr)["error"]["code"] == "registry_unavailable"
    assert registry.read_bytes() == b"not sqlite"
    assert handler.requests == []


def test_adoption_alias_collision_preserves_registry_and_returns_direct_recovery(
    tmp_path: Path,
    lifecycle_provider: tuple[str, type[_LifecycleHandler]],
) -> None:
    base_url, handler = lifecycle_provider
    registry = tmp_path / "registry.sqlite3"
    saved = subprocess.run(
        [
            _batchwork(),
            "--json",
            "--registry",
            str(registry),
            "status",
            *_direct(base_url),
            "--save",
            "--name",
            "taken",
        ],
        cwd=tmp_path,
        env=_environment(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert saved.returncode == 0, saved.stderr

    environment = _environment()
    environment["OTHER_OPENAI_KEY"] = "secret"
    collision = subprocess.run(
        [
            _batchwork(),
            "--json",
            "--registry",
            str(registry),
            "status",
            "openai:batch_123",
            "--base-url",
            base_url,
            "--api-key-env",
            "OTHER_OPENAI_KEY",
            "--save",
            "--name",
            "taken",
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert collision.returncode == 8
    assert collision.stdout == ""
    error = json.loads(collision.stderr)["error"]
    assert error["code"] == "registry_unavailable"
    assert error["recovery"]["command"] == [
        "batchwork",
        "--registry",
        str(registry),
        "status",
        "openai:batch_123",
        "--no-profile",
        "--api-key-env",
        "OTHER_OPENAI_KEY",
        "--base-url",
        base_url,
        "--save",
    ]
    with sqlite3.connect(registry) as connection:
        assert connection.execute("SELECT name FROM jobs").fetchall() == [("taken",)]
    assert handler.requests == [
        ("GET", "/v1/batches/batch_123"),
        ("GET", "/v1/batches/batch_123"),
    ]


def test_local_selector_explicit_profile_is_fingerprint_checked_before_network(
    tmp_path: Path,
    lifecycle_provider: tuple[str, type[_LifecycleHandler]],
) -> None:
    base_url, handler = lifecycle_provider
    registry = tmp_path / "registry.sqlite3"
    saved = subprocess.run(
        [
            _batchwork(),
            "--registry",
            str(registry),
            "status",
            *_direct(base_url),
            "--save",
            "--name",
            "local-job",
        ],
        cwd=tmp_path,
        env=_environment(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert saved.returncode == 0, saved.stderr
    config = tmp_path / "config.toml"
    config.write_text(
        """\
schema_version = 1
[profiles.other.providers.openai]
api_key_env = "OTHER_KEY"
base_url = "https://other.example/v1"
"""
    )
    handler.requests = []

    result = subprocess.run(
        [
            _batchwork(),
            "--config",
            str(config),
            "--registry",
            str(registry),
            "--profile",
            "other",
            "status",
            "local-job",
        ],
        cwd=tmp_path,
        env=_environment(),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 3
    assert "routing fingerprint" in result.stderr
    assert "openai:batch_123" in result.stderr
    assert "--save" in result.stderr
    assert handler.requests == []


def test_matching_explicit_profile_updates_only_label_after_success(
    tmp_path: Path,
    lifecycle_provider: tuple[str, type[_LifecycleHandler]],
) -> None:
    base_url, _ = lifecycle_provider
    registry = tmp_path / "registry.sqlite3"
    saved = subprocess.run(
        [_batchwork(), "--registry", str(registry), "status", *_direct(base_url), "--save"],
        cwd=tmp_path,
        env=_environment(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert saved.returncode == 0, saved.stderr
    record_id = json.loads(saved.stdout)["job"]
    config = tmp_path / "config.toml"
    config.write_text(
        f"""\
schema_version = 1
[profiles.match.providers.openai]
api_key_env = "TEST_OPENAI_KEY"
base_url = "{base_url}"
"""
    )

    result = subprocess.run(
        [
            _batchwork(),
            "--config",
            str(config),
            "--registry",
            str(registry),
            "--profile",
            "match",
            "status",
            record_id,
        ],
        cwd=tmp_path,
        env=_environment(),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    with sqlite3.connect(registry) as connection:
        profile, fingerprint = connection.execute(
            "SELECT profile, routing_fingerprint FROM jobs WHERE record_id = ?", (record_id,)
        ).fetchone()
    assert profile == "match"
    assert fingerprint


def test_installed_run_timeout_preserves_resumable_job_without_cancelling(
    tmp_path: Path,
    lifecycle_provider: tuple[str, type[_LifecycleHandler]],
) -> None:
    base_url, handler = lifecycle_provider
    handler.statuses = ["in_progress"]
    source = tmp_path / "requests.jsonl"
    source.write_text('{"prompt":"private"}\n')
    registry = tmp_path / "registry.sqlite3"

    result = subprocess.run(
        [
            _batchwork(),
            "--jsonl",
            "--registry",
            str(registry),
            "run",
            "text",
            str(source),
            "--model",
            "openai/gpt-test",
            "--base-url",
            base_url,
            "--api-key-env",
            "TEST_OPENAI_KEY",
            "--poll-interval",
            ".01",
            "--timeout",
            ".03s",
        ],
        cwd=tmp_path,
        env=_environment(),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 7
    job = json.loads(result.stdout.splitlines()[0])["job"]
    error = json.loads(result.stderr)["error"]
    assert error["code"] == "wait_timeout"
    assert error["partial_output"] is True
    assert error["records_emitted"] == 1
    assert all(path != "/v1/batches/batch_123/cancel" for _, path in handler.requests)

    handler.requests = []
    handler.statuses = ["completed"]
    resumed = subprocess.run(
        [
            _batchwork(),
            "--json",
            "--registry",
            str(registry),
            "status",
            job["record_id"],
        ],
        cwd=tmp_path,
        env=_environment(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert resumed.returncode == 0, resumed.stderr
    assert json.loads(resumed.stdout)["snapshot"]["status"] == "completed"
    assert handler.requests == [("GET", "/v1/batches/batch_123")]


@pytest.mark.skipif(os.name == "nt", reason="POSIX signal exit contract")
@pytest.mark.parametrize(
    ("process_signal", "exit_code", "error_code"),
    ((signal.SIGINT, 130, "interrupted"), (signal.SIGTERM, 143, "terminated")),
)
def test_installed_wait_signal_preserves_remote_job(
    tmp_path: Path,
    lifecycle_provider: tuple[str, type[_LifecycleHandler]],
    process_signal: signal.Signals,
    exit_code: int,
    error_code: str,
) -> None:
    base_url, handler = lifecycle_provider
    handler.statuses = ["in_progress"]
    process = subprocess.Popen(
        [_batchwork(), "--json", "wait", *_direct(base_url)],
        cwd=tmp_path,
        env=_environment(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    deadline = time.monotonic() + 5
    while not handler.requests and time.monotonic() < deadline:
        time.sleep(0.01)
    assert handler.requests == [("GET", "/v1/batches/batch_123")]

    process.send_signal(process_signal)
    stdout, stderr = process.communicate(timeout=5)

    assert process.returncode == exit_code
    assert stdout == ""
    error = json.loads(stderr)["error"]
    assert error["code"] == error_code
    assert error["job"] == "openai:batch_123"
    assert error["item_successes"] == 0
    assert error["item_failures"] == 0
    assert error["recovery"]["command"][:3] == ["batchwork", "wait", "openai:batch_123"]
    assert all(path != "/v1/batches/batch_123/cancel" for _, path in handler.requests)


@pytest.mark.skipif(os.name == "nt", reason="POSIX signal exit contract")
@pytest.mark.parametrize(
    ("process_signal", "exit_code", "error_code"),
    ((signal.SIGINT, 130, "interrupted"), (signal.SIGTERM, 143, "terminated")),
)
def test_signal_during_submission_reports_unknown_outcome_without_retry(
    tmp_path: Path,
    lifecycle_provider: tuple[str, type[_LifecycleHandler]],
    process_signal: signal.Signals,
    exit_code: int,
    error_code: str,
) -> None:
    base_url, handler = lifecycle_provider
    handler.batch_create_gate = threading.Event()
    source = tmp_path / "requests.jsonl"
    source.write_text('{"prompt":"private"}\n')
    process = subprocess.Popen(
        [
            _batchwork(),
            "--json",
            "submit",
            "text",
            str(source),
            "--model",
            "openai/gpt-test",
            "--base-url",
            base_url,
            "--api-key-env",
            "TEST_OPENAI_KEY",
        ],
        cwd=tmp_path,
        env=_environment(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    deadline = time.monotonic() + 5
    while ("POST", "/v1/batches") not in handler.requests and time.monotonic() < deadline:
        time.sleep(0.01)
    assert ("POST", "/v1/batches") in handler.requests

    process.send_signal(process_signal)
    stdout, stderr = process.communicate(timeout=5)
    handler.batch_create_gate.set()

    assert process.returncode == exit_code
    assert stdout == ""
    error = json.loads(stderr)["error"]
    assert error["code"] == error_code
    assert error["submission_outcome"] == "unknown"
    assert error["recovery"] == {"action": "inspect_provider_account"}
    assert "Do not resubmit blindly" in error["message"]
    assert handler.requests.count(("POST", "/v1/batches")) == 1


@pytest.mark.skipif(os.name == "nt", reason="POSIX signal exit contract")
@pytest.mark.parametrize("process_signal", (signal.SIGINT, signal.SIGTERM))
def test_repeated_signal_terminates_within_bounded_time(
    tmp_path: Path,
    lifecycle_provider: tuple[str, type[_LifecycleHandler]],
    process_signal: signal.Signals,
) -> None:
    base_url, handler = lifecycle_provider
    handler.statuses = ["in_progress"]
    process = subprocess.Popen(
        [_batchwork(), "--json", "wait", *_direct(base_url)],
        cwd=tmp_path,
        env=_environment(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    deadline = time.monotonic() + 5
    while not handler.requests and time.monotonic() < deadline:
        time.sleep(0.01)
    assert handler.requests

    process.send_signal(process_signal)
    time.sleep(0.05)
    try:
        process.send_signal(process_signal)
    except ProcessLookupError:
        pass
    stdout, stderr = process.communicate(timeout=5)

    assert process.returncode == 128 + process_signal
    assert stdout == ""
    assert "Traceback" not in stderr
    assert all(path != "/v1/batches/batch_123/cancel" for _, path in handler.requests)


@pytest.mark.skipif(os.name == "nt", reason="POSIX broken-pipe contract")
def test_broken_stdout_pipe_exits_quietly_without_cancelling(
    tmp_path: Path,
    lifecycle_provider: tuple[str, type[_LifecycleHandler]],
) -> None:
    base_url, handler = lifecycle_provider
    process = subprocess.Popen(
        [_batchwork(), "--json", "status", *_direct(base_url)],
        cwd=tmp_path,
        env=_environment(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert process.stdout is not None
    process.stdout.close()
    assert process.stderr is not None
    stderr = process.stderr.read()
    process.wait(timeout=5)

    assert process.returncode == 0, stderr
    assert stderr == ""
    assert handler.requests == [("GET", "/v1/batches/batch_123")]
