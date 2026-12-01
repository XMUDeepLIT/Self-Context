"""Enforce the 128K native window for SPELL BCP requests.

Every other BrowseComp-Plus arm ran while the router's Qwen3.8-27B pool was
pinned to a
131072-token window: a request with n_input + max_tokens > 131072 got SGLang's
own 400
("The input (N tokens) is longer than the model's context length (131072
tokens)." /
"Requested token count exceeds the model's maximum context length of 131072
tokens ...") and
the episode ended as context_overflow. The router is now pinned at 262144 for
Terminal-Bench
and must not be changed, so this gate re-applies exactly that rule, with the
router's own
error_body() (llmrouter/window.py, imported read-only; that import pulls in no
tokenizer).

n_input is the server's usage.prompt_tokens for the request -- the router's
pre-dispatch count
uses the same chat template and "matches the server's usage.prompt_tokens
exactly" (window.py).
So the request is forwarded, and if prompt_tokens + max_tokens > window the
reply is replaced
by the identical 400 and its usage is dropped (an overflowing call never reaches
the caller,
as with the router check). Counting up front would need transformers, whose
import from the
shared filesystem took > 20 min on the loaded host; a request that would not fit
even the
router's 262144 window gets the router's own 400, also an overflow. Cost: the
GPU time of the
one overflowing call per overflowing episode.

Every forwarded call carries the configured x-router-priority (see --priority).

    python window_gate.py --port 8496 [--window 131072] [--upstream
http://127.0.0.1:8700/v1]
"""

import argparse
import http.client
import json
import os
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from llmrouter.window import error_body, max_completion

CFG = {
    "window": 131072,
    "upstream": os.environ["SELF_CONTEXT_API_BASE"],
    "priority": "normal",
}
STATS = {
    "requests": 0,
    "forwarded": 0,
    "rejected_oversize": 0,
    "upstream_errors": 0,
}
_lock = threading.Lock()


def bump(counter: str) -> None:
    """Increment one gate statistic under the shared request-thread lock."""
    with _lock:
        STATS[counter] += 1


class Handler(BaseHTTPRequestHandler):
    """Forward native requests and reproduce window-limit errors."""

    protocol_version = "HTTP/1.1"

    def log_message(self, *args):  # quiet
        """Suppress request logging; outcomes are tracked by counters."""

    def _send(self, status: int, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    # BaseHTTPRequestHandler dispatch requires this exact method name.
    # pylint: disable-next=invalid-name
    def do_GET(self) -> None:
        """Serve gate health and counters without model requests."""
        if self.path.startswith("/health"):
            self._send(200, json.dumps({"ok": True, **CFG, **STATS}).encode())
        else:
            self._send(404, b'{"error":"not found"}')

    # BaseHTTPRequestHandler dispatch requires this exact method name.
    # pylint: disable-next=invalid-name
    def do_POST(self) -> None:
        """Enforce the window from actual upstream prompt usage."""
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n)
        bump("requests")
        try:
            body = json.loads(raw)
        except ValueError:
            self._send(400, b'{"error":"bad json"}')
            return
        u = urllib.parse.urlsplit(CFG["upstream"])
        path = u.path.rstrip("/") + "/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": self.headers.get("Authorization", "Bearer x"),
            "x-router-priority": CFG["priority"],
        }
        try:
            conn = http.client.HTTPConnection(
                u.hostname, u.port or 80, timeout=7200
            )
            conn.request("POST", path, body=raw, headers=headers)
            r = conn.getresponse()
            status, content = r.status, r.read()
            conn.close()
        # Native failure boundary must preserve results and accounting
        # for any error.
        # pylint: disable-next=broad-exception-caught
        except Exception as exc:  # noqa: BLE001 - surface as 502: the driver treats it as infra
            bump("upstream_errors")
            self._send(
                502,
                json.dumps(
                    {
                        "error": {
                            "message": f"window_gate: "
                            f"upstream "
                            f"failed: "
                            f"{type(exc).__name__}: "
                            f"{exc}",
                            "type": "upstream_error",
                        }
                    }
                ).encode(),
            )
            return
        if status == 200:
            try:
                n_in = int(
                    (json.loads(content).get("usage") or {}).get(
                        "prompt_tokens"
                    )
                    or 0
                )
            except ValueError:
                n_in = 0
            err = error_body(n_in, max_completion(body), CFG["window"])
            if err is not None:
                bump("rejected_oversize")
                print(
                    f"{time.strftime("%m-%d %H:%M:%S")} "
                    f"oversize: "
                    f"{err["message"][:150]}",
                    flush=True,
                )
                self._send(400, json.dumps(err).encode())
                return
        bump("forwarded")
        self._send(status, content)


def main() -> None:
    """Configure and serve the threaded SPELL context-window gate."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8496)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--window", type=int, default=131072)
    ap.add_argument("--upstream", default=CFG["upstream"])
    ap.add_argument("--priority", default=CFG["priority"])
    a = ap.parse_args()
    CFG.update(
        window=a.window, upstream=a.upstream.rstrip("/"), priority=a.priority
    )
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    srv.daemon_threads = True
    print(
        f"{time.strftime("%m-%d %H:%M:%S")} "
        f"window_gate "
        f"on "
        f"{a.host}:{a.port} "
        f"{CFG}",
        flush=True,
    )
    srv.serve_forever()


if __name__ == "__main__":
    main()
