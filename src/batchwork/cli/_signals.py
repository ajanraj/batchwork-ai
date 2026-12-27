"""Deliver process signals at a safe boundary around asynchronous provider calls."""

from __future__ import annotations

import asyncio
import os
import signal
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from ._failures import InterruptionRequested, TerminationRequested

requested: type[InterruptionRequested | TerminationRequested] | None = None
_active_task: asyncio.Task[object] | None = None


def request_stop(signum: int, _frame: object) -> None:
    global requested
    if requested is not None:
        os._exit(128 + signum)
    requested = InterruptionRequested if signum == signal.SIGINT else TerminationRequested
    task = _active_task
    if task is None:
        # Synchronous work such as reading stdin cannot wait for the event loop.
        raise requested
    # Raising inside socket setup can leave the signal trapped in a task group or callback.
    task.get_loop().call_soon_threadsafe(task.cancel)


@asynccontextmanager
async def interruptible_io() -> AsyncGenerator[None, None]:
    global _active_task
    _active_task = asyncio.current_task()
    try:
        yield
    except asyncio.CancelledError:
        if requested is None:
            raise
        raise requested from None
    finally:
        _active_task = None
