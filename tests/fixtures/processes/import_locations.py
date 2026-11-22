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
        "treeflow.graph",
        "treeflow.proxy.native",
        "treeflow.proxy.pipeline",
        "treeflow.proxy.react_client",
        "treeflow.proxy.app",
    ]
    locations = {
        name: importlib.import_module(name).__file__ for name in modules
    }
    pipeline = sys.modules["treeflow.proxy.pipeline"]
    return {
        "locations": locations,
        "heavy_imports": sorted(
            {"transformers", "torch", "numpy"} & sys.modules.keys()
        ),
        "tokenizer_started": pipeline._TOK_STARTED,
        "tokenizer_loaded": pipeline._TOK[0] is not None,
    }


if __name__ == "__main__":
    print(json.dumps(import_report()))
