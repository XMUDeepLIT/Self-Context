"""Start the gateway with explicit provider and log settings."""

import argparse
import json
import os
import sys
from pathlib import Path
from urllib.parse import urlsplit

from .engine.proxy.native_history import HISTORY_SCHEMA
from .resources import resource_root
from .runtime_configuration import (
    METHOD_PROFILES,
    clean_launch_environment,
    method_profile,
)

METHOD_MODES = {
    name: METHOD_PROFILES[name].mode
    for name in (
        "self-context",
        "vanilla",
        "sla",
        "graph-only",
        "fold-only",
        "flat-xml",
    )
}


def arguments(argv=None):
    """Parse and validate gateway endpoints, limits, and listener security."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--upstream", required=True, help="Provider API base, including /v1"
    )
    parser.add_argument(
        "--model", required=True, help="Model ID exposed by the provider"
    )
    parser.add_argument(
        "--provider", choices=("openai", "anthropic"), default="openai"
    )
    parser.add_argument(
        "--method", choices=METHOD_MODES, default="self-context"
    )
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--context-window", type=int, default=262144)
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        help=(
            "Fallback output limit (required for Anthropic; optional ceiling "
            "for OpenAI)"
        ),
    )
    parser.add_argument(
        "--no-delivery-guard",
        action="store_true",
        help="Disable delivery guard so harness max_tokens forwards unchanged",
    )
    parser.add_argument(
        "--upstream-stream",
        action="store_true",
        help=(
            "Stream upstream OpenAI completions internally to avoid idle "
            "read timeouts"
        ),
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8420)
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Append to a compatible stopped run",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="No imports, requests, or file writes",
    )
    args = parser.parse_args(argv)
    parsed = urlsplit(args.upstream)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        parser.error(
            "Use an HTTP(S) API base without credentials, query, or fragment"
        )
    if parsed.path.rstrip("/").endswith(
        ("/messages", "/chat/completions", "/responses")
    ):
        parser.error("--upstream is an API base, not a completion endpoint")
    if not 1 <= args.port <= 65535 or args.context_window <= 0:
        parser.error("Port or context window is out of range")
    if args.max_output_tokens is not None and args.max_output_tokens <= 0:
        parser.error("--max-output-tokens must be positive")
    if args.provider == "anthropic" and args.max_output_tokens is None:
        parser.error("An Anthropic provider requires --max-output-tokens")
    if args.host not in {"127.0.0.1", "localhost", "::1"} and not os.getenv(
        "GATEWAY_API_KEY"
    ):
        parser.error(
            "Set GATEWAY_API_KEY before exposing the gateway beyond loopback"
        )
    return args


def environment(args, root: Path) -> dict:
    """Do not inherit experimental flags from an earlier evaluation shell."""
    kept = {
        name: os.environ[name]
        for name in (
            "SELF_CONTEXT_UPSTREAM_KEY",
            "SELF_CONTEXT_UPSTREAM_TIMEOUT",
            "SELF_CONTEXT_UPSTREAM_RETRIES",
            "SELF_CONTEXT_UPSTREAM_EXTRA",
            "SELF_CONTEXT_UPSTREAM_STREAM",
            "SELF_CONTEXT_SSE_KEEPALIVE",
            "SELF_CONTEXT_DELIVERY_GUARD",
            "SELF_CONTEXT_DELIVERY_RETRIES",
            "SELF_CONTEXT_UPSTREAM_MAX",
        )
        if name in os.environ
    }
    env = clean_launch_environment(os.environ)
    output = args.log_dir.absolute()
    env.update(
        method_profile(args.method).subprocess_environment(
            include_actor_timeouts=False
        )
    )
    env.update(kept)
    env.update(
        {
            "SELF_CONTEXT_PROVIDER": args.provider,
            "SELF_CONTEXT_UPSTREAM": "real",
            "SELF_CONTEXT_UPSTREAM_URL": args.upstream.rstrip("/"),
            "SELF_CONTEXT_UPSTREAM_MODEL": args.model,
            "SELF_CONTEXT_UPSTREAM_KEY": kept.get(
                "SELF_CONTEXT_UPSTREAM_KEY", os.getenv("MODEL_API_KEY", "EMPTY")
            ),
            "SELF_CONTEXT_MODE": METHOD_MODES[args.method],
            "SELF_CONTEXT_BUDGET": "0",
            "SELF_CONTEXT_WINDOW": str(args.context_window),
            "SELF_CONTEXT_TOKENIZER": str(args.tokenizer.absolute()),
            "SELF_CONTEXT_TRACE": str(output / "trace.jsonl"),
            "SELF_CONTEXT_TRACE_FULL": str(output / "trace.full.jsonl.gz"),
            "SELF_CONTEXT_AUDIT_DIR": str(output / "wire"),
            "SELF_CONTEXT_SESSION_FILE": str(output / "sessions.pkl"),
            "SLA_BASELINE_DIR": str(root / "benchmarks/baselines/sla"),
        }
    )
    if args.no_delivery_guard:
        env["SELF_CONTEXT_DELIVERY_GUARD"] = "0"
    if args.upstream_stream:
        env["SELF_CONTEXT_UPSTREAM_STREAM"] = "1"
    if args.max_output_tokens is not None:
        env["SELF_CONTEXT_MAX_OUTPUT_TOKENS"] = str(args.max_output_tokens)
        if args.provider == "anthropic":
            env["SELF_CONTEXT_ANTHROPIC_MAX_TOKENS"] = str(
                args.max_output_tokens
            )
    return env


def prepare_logs(args, manifest):
    """Create private run logs or validate an explicitly resumed run."""
    path = args.log_dir.absolute()
    if path.exists():
        if not args.resume:
            raise ValueError(
                "Log directory already exists; choose a new directory or "
                "--resume"
            )
        if path.is_symlink() or path.stat().st_uid != os.getuid():
            raise ValueError(
                "Resume requires an owned, non-symlink log directory"
            )
        existing = json.loads((path / "gateway.json").read_text())
        # Older gateway manifests included a descriptive core-version field.
        existing.pop("core_version", None)
        if existing != manifest:
            raise ValueError("Gateway settings differ from the recorded run")
        owner = path / "sessions.pkl.owner"
        if owner.exists():
            try:
                os.kill(int(owner.read_text().strip()), 0)
            except ProcessLookupError:
                pass
            else:
                raise ValueError("The checkpoint owner is still running")
    else:
        if args.resume:
            raise ValueError("There is no gateway run to resume")
        path.mkdir(parents=True, mode=0o700)
        with (path / "gateway.json").open("x") as stream:
            json.dump(manifest, stream, indent=2)
            stream.write("\n")


def run(argv=None):
    """Launch a gateway with explicit app-local configuration."""
    args = arguments(argv)
    root = resource_root()
    manifest = {
        "method": args.method,
        "history_schema": HISTORY_SCHEMA,
        "provider": args.provider,
        "model": args.model,
        "upstream": args.upstream.rstrip("/"),
        "tokenizer": str(args.tokenizer.absolute()),
        "context_window": args.context_window,
        "max_output_tokens": args.max_output_tokens,
    }
    if args.no_delivery_guard:
        manifest["delivery_guard"] = False
    if args.upstream_stream:
        manifest["upstream_stream"] = True
    if args.dry_run:
        print(
            json.dumps(
                {
                    **manifest,
                    "host": args.host,
                    "port": args.port,
                    "log_dir": str(args.log_dir.absolute()),
                    "dry_run": True,
                },
                indent=2,
            )
        )
        return 0
    if not (args.tokenizer / "tokenizer_config.json").is_file():
        raise ValueError("The selected local tokenizer is not prepared")
    prepare_logs(args, manifest)
    env = environment(args, root)
    # Resolve server dependencies after CLI parsing and dry-run handling.
    # pylint: disable=import-outside-toplevel
    import uvicorn

    from self_context.engine.proxy.settings import use_settings

    from .gateway import GatewayConfig, create_app
    # pylint: enable=import-outside-toplevel

    config = GatewayConfig.from_environment(env)
    with use_settings(config.context_settings):
        app = create_app(config)
        uvicorn.run(app, host=args.host, port=args.port)
    return 0


def main(argv=None):
    """Run the gateway CLI and report local configuration failures."""
    try:
        return run(argv)
    except (ValueError, OSError) as error:
        print(f"Gateway configuration error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
