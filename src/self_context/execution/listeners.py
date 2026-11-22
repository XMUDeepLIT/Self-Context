"""Reserve listener sockets for child-process handoff."""

from __future__ import annotations

import json
import os
import socket
from contextlib import AbstractContextManager

RESERVATIONS = "SELF_CONTEXT_LISTENER_FDS"
INHERITED_FD = "SELF_CONTEXT_LISTENER_FD"


class ServerSet(AbstractContextManager):
    """Own sockets through allocation and server startup."""

    def __init__(self):
        """Initialize this run's collection of reserved listener sockets."""
        self.sockets: dict[int, socket.socket] = {}

    def reserve(self, host: str, port: int = 0) -> int:
        """Bind and retain a socket before child-process startup."""
        sock = socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((host, port))
            sock.listen(2048)
            selected = sock.getsockname()[1]
            self.sockets[selected] = sock
            return selected
        except BaseException:
            sock.close()
            raise

    def environment(self, env: dict[str, str]) -> dict[str, str]:
        """Serialize owned socket descriptors for child-process handoff."""
        return dict(
            env,
            **{
                RESERVATIONS: json.dumps(
                    {port: sock.fileno() for port, sock in self.sockets.items()}
                )
            },
        )

    def __exit__(self, *exc):
        """Close only listener sockets owned by this reservation scope."""
        for sock in self.sockets.values():
            sock.close()
        self.sockets.clear()


def child_socket(
    env: dict[str, str], port: int
) -> tuple[dict[str, str], tuple[int, ...]]:
    """Inherit only this service's socket, never sibling service descriptors."""
    child = dict(env)
    child.pop(INHERITED_FD, None)
    descriptors = json.loads(child.pop(RESERVATIONS, "{}"))
    fd = descriptors.get(str(port))
    if fd is None:
        return child, ()
    child[INHERITED_FD] = str(fd)
    return child, (fd,)


def uvicorn_socket() -> dict[str, int]:
    """Uvicorn accepts an already listening socket via its fd option."""
    fd = os.environ.pop(INHERITED_FD, None)
    return {"fd": int(fd)} if fd is not None else {}
