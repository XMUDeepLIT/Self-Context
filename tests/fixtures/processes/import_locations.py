"""Report proxy import paths and lazy tokenizer state in a fresh interpreter."""

import importlib
import json
import socket
import sys


def reject_connection(*args, **kwargs):
    """Ensure import checks cannot contact an external service."""
    raise RuntimeError("Imports must not open network connections")


def import_report() -> dict:
    """Collect the resource and optional-dependency state after proxy imports."""
    socket.socket.connect = reject_connection
    modules = [
        "self_context.engine.graph",
        "self_context.engine.proxy.native",
        "self_context.engine.proxy.pipeline",
        "self_context.engine.proxy.react_client",
        "self_context.gateway",
    ]
    locations = {
        name: importlib.import_module(name).__file__ for name in modules
    }
    delivery = importlib.import_module("self_context.engine.proxy.delivery")
    return {
        "locations": locations,
        "heavy_imports": sorted(
            {"transformers", "torch", "numpy"} & sys.modules.keys()
        ),
        "tokenizer_started": delivery._TOK_STARTED,
        "tokenizer_loaded": delivery._TOK[0] is not None,
    }


if __name__ == "__main__":
    print(json.dumps(import_report()))
