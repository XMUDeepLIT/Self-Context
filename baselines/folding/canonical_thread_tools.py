"""Independent tokenizer handles for canonical BCP worker threads.

Only transport/thread-safety changes: exact same full document encoding,
slicing,
normalization and decoding. Corpus/BM25/DocStore/output/budgets are untouched.
The original shared-tokenizer lock serializes ALL documents across32 threads;
adding Pod cores alone cannot remove that serialization. Every worker gets an
identical deep copy; original common tokenizer never concurrently mutated.
"""

import copy
import threading
from types import ModuleType

_local = threading.local()
_clone_lock = threading.Lock()


def install(env_bcp: ModuleType) -> None:
    """Bind canonical encode/decode helpers to independent tokenizer copies."""
    env_bcp.prewarm()
    import common

    template = common.tokenizer()

    def tokenizer():
        if not hasattr(_local, "tokenizer"):
            with _clone_lock:
                _local.tokenizer = copy.deepcopy(template)
        return _local.tokenizer

    def encode(original, text: str) -> list[int]:
        return tokenizer().encode(text, add_special_tokens=False)

    def decode(original, ids: list[int]) -> str:
        return tokenizer().decode(ids)

    env_bcp._encode = encode
    env_bcp._decode = decode
