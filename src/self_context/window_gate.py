"""Enforce the BCP context window before forwarding model requests."""

import argparse
import base64
import http.client
import json
import threading
import time
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .window_count import (
    count_tokens,
    error_body,
    max_completion,
    maybe_oversize,
)

CFG = {
    "timeout": 21600,
    "window": 131072,
    "upstream": None,
    "priority": "normal",
    "tokenizer": None,
}
TRACE_FULL = None
_trace_lock = threading.Lock()


def trace_full(record):
    """Best-effort full payload audit, without request or response headers."""
    if TRACE_FULL is None:
        return
    try:
        with _trace_lock, open(TRACE_FULL, "a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=True) + "\n")
    # Best-effort audit must not alter provider replies or accounting. The
    # adapter boundary must handle arbitrary SDK or I/O failures.
    # A failed counter or upstream request must become a gate outcome.
    # pylint: disable-next=broad-exception-caught
    except Exception:  # noqa: S110, BLE001
        # Audit errors must not change legacy replies or accounting.
        pass


STATS = {
    "requests": 0,
    "forwarded": 0,
    "rejected_pre": 0,
    "rejected_post": 0,
    "filled_max_tokens": 0,
    "count_failed": 0,
    "upstream_errors": 0,
    "non200": 0,
    "refilled": 0,
}
_lock = threading.Lock()


def bump(k: str) -> None:
    """Increment a gate counter under the shared statistics lock."""
    with _lock:
        STATS[k] += 1


def log(msg: str) -> None:
    """Print a timestamped window-gate diagnostic."""
    print(f"{time.strftime("%m-%d %H:%M:%S")} {msg}", flush=True)


class Handler(BaseHTTPRequestHandler):
    """Forward model requests after enforcing the native context window."""

    protocol_version = "HTTP/1.1"

    def log_message(self, *args):  # quiet
        """Suppress the HTTP server's default access-log output."""

    def _send(self, status: int, body: bytes) -> None:
        """Send a JSON response with an explicit byte length."""
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _upstream(self, method: str, path: str, raw: bytes | None):
        """Forward a request and capture the actual provider response."""
        u = urllib.parse.urlsplit(CFG["upstream"])
        headers = {
            "Content-Type": "application/json",
            "Authorization": self.headers.get("Authorization", "Bearer x"),
            "x-router-priority": CFG["priority"],
        }
        connection = (
            http.client.HTTPSConnection
            if u.scheme == "https"
            else http.client.HTTPConnection
        )
        conn = connection(
            u.hostname,
            u.port or (443 if u.scheme == "https" else 80),
            timeout=CFG["timeout"],
        )
        request_id = uuid.uuid4().hex
        target = u.path.rstrip("/") + path
        trace_full(
            {
                "event": "upstream_request",
                "id": request_id,
                "method": method,
                "path": target,
                "body": (
                    raw.decode("utf-8", errors="replace")
                    if raw is not None
                    else None
                ),
                "body_base64": (
                    base64.b64encode(raw).decode("ascii")
                    if raw is not None
                    else None
                ),
            }
        )
        try:
            conn.request(method, target, body=raw, headers=headers)
            r = conn.getresponse()
            status, content = r.status, r.read()
            trace_full(
                {
                    "event": "upstream_response",
                    "id": request_id,
                    "status": status,
                    "body": content.decode("utf-8", errors="replace"),
                    "body_base64": base64.b64encode(content).decode("ascii"),
                }
            )
        except Exception as exc:
            trace_full(
                {
                    "event": "upstream_error",
                    "id": request_id,
                    "error_type": type(exc).__name__,
                }
            )
            raise
        finally:
            conn.close()
        return status, content

    # BaseHTTPRequestHandler dispatch requires this method name.
    # pylint: disable-next=invalid-name
    def do_GET(self):
        """Serve gate status and forward supported read-only requests."""
        if self.path.startswith("/health"):
            self._send(200, json.dumps({"ok": True, **CFG, **STATS}).encode())
            return
        if self.path.rstrip("/").endswith("/models"):
            try:
                status, content = self._upstream("GET", "/models", None)
                d = json.loads(content)
                for m in d.get("data") or []:
                    if "max_model_len" in m:
                        m["max_model_len"] = CFG["window"]
                self._send(status, json.dumps(d).encode())
            # A failed counter or upstream request must become a gate outcome.
            # pylint: disable-next=broad-exception-caught
            except Exception as exc:  # noqa: BLE001
                self._send(
                    502, json.dumps({"error": f"window_gate: {exc!r}"}).encode()
                )
            return
        self._send(404, b'{"error":"not found"}')

    # BaseHTTPRequestHandler dispatch requires this method name.
    # pylint: disable-next=invalid-name
    def do_POST(self):
        """Reject oversized prompts before forwarding a model request."""
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n)
        bump("requests")
        try:
            body = json.loads(raw)
        except ValueError:
            self._send(400, b'{"error":"bad json"}')
            return
        window = CFG["window"]
        mt = max_completion(body)
        n_in = None
        filled = False
        if not mt or maybe_oversize(len(raw), body, window):
            try:
                n_in = count_tokens(CFG["tokenizer"], body)
            # A failed counter or upstream request must become a gate outcome.
            # let the server judge (post-check below)
            # pylint: disable-next=broad-exception-caught
            except Exception as exc:  # noqa: BLE001
                bump("count_failed")
                log(f"count failed: {type(exc).__name__}")
        if n_in is not None:
            err = error_body(n_in, mt, window)
            if err is not None:
                bump("rejected_pre")
                self._send(400, json.dumps(err).encode())
                return
            if not mt:
                body["max_tokens"] = (
                    window - n_in
                )  # what a 131072-window server allows
                mt = window - n_in
                raw = json.dumps(body).encode()
                filled = True
                bump("filled_max_tokens")
        try:
            status, content = self._upstream("POST", "/chat/completions", raw)
        # A failed counter or upstream request must become a gate outcome.
        # surface as 502: the proxy retries / treats as infra
        # pylint: disable-next=broad-exception-caught
        except Exception as exc:  # noqa: BLE001
            bump("upstream_errors")
            log(f"upstream failed: {type(exc).__name__}")
            self._send(
                502,
                json.dumps(
                    {
                        "error": {
                            "message": (
                                f"window_gate: upstream failed: "
                                f"{type(exc).__name__}: {exc}"
                            ),
                            "type": "upstream_error",
                        }
                    }
                ).encode(),
            )
            return
        if status == 200 and filled:
            try:
                d = json.loads(content)
                p = int((d.get("usage") or {}).get("prompt_tokens") or 0)
                comp = int((d.get("usage") or {}).get("completion_tokens") or 0)
                fin = ((d.get("choices") or [{}])[0]).get("finish_reason")
            except ValueError:
                p, comp, fin = 0, 0, None
            if p > window:
                bump("rejected_post")
                self._send(400, json.dumps(error_body(p, 0, window)).encode())
                return
            room = window - p
            if p and (comp > room or (fin == "length" and room != mt)):
                bump("refilled")
                log(
                    f"refill: counted {n_in} server {p} comp {comp} fin "
                    f"{fin} -> max_tokens {room}"
                )
                body["max_tokens"] = max(1, room)
                try:
                    status, content = self._upstream(
                        "POST", "/chat/completions", json.dumps(body).encode()
                    )
                # A failed counter or upstream request must become a gate
                # outcome.
                # pylint: disable-next=broad-exception-caught
                except Exception as exc:  # noqa: BLE001
                    bump("upstream_errors")
                    self._send(
                        502,
                        json.dumps(
                            {
                                "error": {
                                    "message": (
                                        f"window_gate: upstream failed: "
                                        f"{type(exc).__name__}: {exc}"
                                    ),
                                    "type": "upstream_error",
                                }
                            }
                        ).encode(),
                    )
                    return
            if status != 200:
                bump("non200")
            bump("forwarded")
            self._send(status, content)
            return
        if status == 200:
            try:
                p = int(
                    (json.loads(content).get("usage") or {}).get(
                        "prompt_tokens"
                    )
                    or 0
                )
            except ValueError:
                p = 0
            err = error_body(p, mt, window)
            if err is not None:
                bump("rejected_post")
                log(
                    f"post-check oversize (counted {n_in}): "
                    f"{err["message"][:150]}"
                )
                self._send(400, json.dumps(err).encode())
                return
        else:
            bump("non200")
            log(f"upstream status {status}")
        bump("forwarded")
        self._send(status, content)


def main() -> None:
    """Parse resource settings and serve the local window gate."""
    global TRACE_FULL
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--window", type=int, default=131072)
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--priority", default=CFG["priority"])
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument(
        "--trace-full",
        metavar="JSONL",
        help=(
            "append every upstream payload (including retries); sensitive "
            "task data"
        ),
    )
    ap.add_argument(
        "--timeout",
        type=float,
        default=CFG["timeout"],
        help="seconds to wait for the upstream (default: 21600)",
    )
    a = ap.parse_args()
    u = urllib.parse.urlsplit(a.upstream)
    if (
        u.scheme not in {"http", "https"}
        or not u.hostname
        or u.username is not None
        or u.password is not None
        or u.query
        or u.fragment
    ):
        ap.error(
            "--upstream must be an HTTP(S) URL without credentials, "
            "query, or fragment"
        )
    TRACE_FULL = a.trace_full
    CFG.update(
        window=a.window,
        upstream=a.upstream.rstrip("/"),
        priority=a.priority,
        tokenizer=a.tokenizer,
        timeout=a.timeout,
    )
    t0 = time.time()
    log("loading tokenizer ...")
    count_tokens(
        CFG["tokenizer"], {"messages": [{"role": "user", "content": "hi"}]}
    )
    log(f"tokenizer ready in {time.time() - t0:.0f}s")
    ThreadingHTTPServer.request_queue_size = 1024  # default listen backlog is 5
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    srv.daemon_threads = True
    log(f"window gate listening on {a.host}:{a.port}, window={a.window}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
