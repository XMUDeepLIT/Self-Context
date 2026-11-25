"""Utilities for exercising asynchronous proxy code with plain pytest."""

import asyncio
import contextlib
import functools
from collections.abc import Awaitable, Callable

from self_context.engine.proxy.settings import ContextSettings, use_settings


def run_async(function: Callable[..., Awaitable[None]]) -> Callable[..., None]:
    """Run an asynchronous test in its own event loop and settings scope."""

    @functools.wraps(function)
    def run(*args, **kwargs):
        async def execute():
            settings = kwargs.get("configure_settings")
            scope = settings.scope() if settings else contextlib.nullcontext()
            with scope:
                await function(*args, **kwargs)

        asyncio.run(execute())

    return run


class SettingsScope:
    """Apply typed context policies within one asynchronous test context."""

    def __init__(self):
        self._stack = None

    @contextlib.contextmanager
    def scope(self):
        """Restore every policy in the execution context that created it."""
        with contextlib.ExitStack() as stack:
            self._stack = stack
            self()
            try:
                yield
            finally:
                self._stack = None

    def __call__(self, settings: ContextSettings | None = None) -> None:
        """Activate a policy, or reset to native defaults, within this test."""
        if self._stack is None:
            raise RuntimeError("Settings changes require an active test scope")
        self._stack.enter_context(use_settings(settings or ContextSettings()))
