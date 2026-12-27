"""Private command-line entry point."""

from __future__ import annotations

import os
import signal
import sys

from . import _signals
from ._commands import cli
from ._failures import QuietBrokenPipe


def _close_broken_stdout() -> None:
    try:
        stdout_fd = sys.stdout.fileno()
    except (AttributeError, OSError, ValueError):
        stdout_fd = None
    if stdout_fd is None:
        return
    try:
        replacement = os.open(os.devnull, os.O_WRONLY)
        os.dup2(replacement, stdout_fd)
        os.close(replacement)
    except (AttributeError, OSError, ValueError):
        pass


def main() -> None:
    """Run the Batchwork command-line interface."""
    previous_interrupt = signal.getsignal(signal.SIGINT)
    previous_termination = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGINT, _signals.request_stop)
    signal.signal(signal.SIGTERM, _signals.request_stop)
    try:
        cli()
        sys.stdout.flush()
    except (BrokenPipeError, QuietBrokenPipe):
        _close_broken_stdout()
    except SystemExit as error:
        if _signals.requested is not None:
            sys.stdout.flush()
            sys.stderr.flush()
            code = error.code if isinstance(error.code, int) else 1
            os._exit(code)
        raise
    finally:
        _signals.requested = None
        signal.signal(signal.SIGINT, previous_interrupt)
        signal.signal(signal.SIGTERM, previous_termination)
