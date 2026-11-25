"""Take snapshot ownership from a parent process, then persist one graph edit."""

import asyncio
import os
import sys

from self_context.engine.proxy.session import SessionStore
from self_context.providers.checkpoint import SessionCheckpoint


async def update_snapshot(path: str, session_id: str) -> None:
    """Restore an existing snapshot and write it under this process's PID."""
    store = SessionStore()
    checkpoint = SessionCheckpoint(store, {}, path, 1000)
    await checkpoint.start()
    store.get(session_id).graph.edit("g", turn=1, content="new process")
    await checkpoint.stop()
    print(os.getpid())


if __name__ == "__main__":
    asyncio.run(update_snapshot(sys.argv[1], sys.argv[2]))
