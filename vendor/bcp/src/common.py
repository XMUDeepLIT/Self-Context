"""Reference tokenizer functions from tool-efficient-pre-big/src/common.py."""
import os
import threading

# Token budgets use Qwen3-8B, independently of the evaluated actor model.
TOKENIZER_PATH = os.environ.get("TEP_TOKENIZER", "Qwen/Qwen3-8B")
_tok = None
_tok_lock = threading.Lock()


def tokenizer():
    global _tok
    if _tok is None:
        with _tok_lock:
            if _tok is None:
                from transformers import AutoTokenizer
                _tok = AutoTokenizer.from_pretrained(TOKENIZER_PATH)
    return _tok


def ntok(text):
    if not text:
        return 0
    return len(tokenizer().encode(text, add_special_tokens=False))


def encode(text):
    return tokenizer().encode(text, add_special_tokens=False)


def decode(ids):
    return tokenizer().decode(ids)
