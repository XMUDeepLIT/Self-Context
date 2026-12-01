"""Launch experiments with full trajectory recording."""

import json
import os
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import httpx

from .config import Site
from .engine.proxy.native_history import HISTORY_SCHEMA
from .execution.listeners import child_socket
from .experiments import MODELS, Experiment
from .network import Listener
from .runtime_configuration import clean_launch_environment, method_profile


class RunConfigurationError(ValueError):
    """A required local resource or configuration is missing."""


def proxy_environment(
    experiment: Experiment, site: Site, output: Path, port: int
) -> dict[str, str]:
    """Build method settings independently of inherited shell flags."""
    env = {
        key: value
        for key, value in clean_launch_environment(os.environ).items()
        if key
        not in {
            "SELF_CONTEXT_ANTHROPIC_MAX_TOKENS",
            "SELF_CONTEXT_ANTHROPIC_VERSION",
        }
    }
    policy = method_profile(experiment.method)
    model = MODELS[experiment.model]
    tokenizer = site.model_dir / f"{model}-FP8"
    paths = [site.root / "src", site.benchmarks_dir, site.root]
    env.update(policy.subprocess_environment())
    env.update(
        {
            "PYTHONPATH": os.pathsep.join(map(str, paths)),
            "SELF_CONTEXT_UPSTREAM": "real",
            "SELF_CONTEXT_UPSTREAM_URL": site.model_base_url,
            "SELF_CONTEXT_UPSTREAM_KEY": site.api_key,
            "SELF_CONTEXT_UPSTREAM_MODEL": model,
            "SELF_CONTEXT_TOKENIZER": str(tokenizer),
            "SELF_CONTEXT_WINDOW": str(
                131072 if experiment.benchmark == "bcp" else 262144
            ),
            "SELF_CONTEXT_BUDGET": "0",
            "SELF_CONTEXT_TRACE": str(output / "trace.jsonl"),
            "SELF_CONTEXT_TRACE_FULL": str(output / "trace.full.jsonl.gz"),
            "SELF_CONTEXT_AUDIT_DIR": str(output / "wire"),
            "SELF_CONTEXT_SESSION_FILE": str(output / "sessions.pkl"),
            "SELF_CONTEXT_MODE": policy.mode,
            "SLA_BASELINE_DIR": str(site.baselines_dir / "sla"),
            "BCP_ROOT": str(output / "bcp"),
            "BCP_BUILD": str(site.data_dir / "bcp/build"),
            "TEP_DATA_DIR": str(site.data_dir / "bcp"),
            "TEP_TOKENIZER": str(site.model_dir / "Qwen3-8B"),
            "TOKENIZERS_PARALLELISM": "false",
            "MODEL_BASE_URL": site.model_base_url,
            "MODEL_API_KEY": site.api_key,
            "MODEL_NAME": model,
            "MODEL_TOKENIZER": str(tokenizer),
            "RUN_SEED": str(experiment.seed),
            "RUN_OUTPUT_DIR": str(output),
            "SELF_CONTEXT_ROOT": str(site.root),
            "SELF_CONTEXT_PROVIDER": "openai",
            "POLICY_PROXY_PORT": str(port),
        }
    )
    return env


def unused_port() -> int:
    """Ask the local TCP stack for an unused loopback port."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@contextmanager
def start_proxy(env: dict, port: int, output: Path):
    """Own and stop only the proxy process created for this run."""
    listener = Listener(port, env.get("SELF_CONTEXT_PROXY_BIND", "127.0.0.1"))
    command = [
        sys.executable,
        "-m",
        "uvicorn",
        "self_context.gateway:create_app",
        "--factory",
        "--host",
        listener.bind_host,
        "--port",
        str(port),
        "--log-level",
        "warning",
        "--timeout-keep-alive",
        "600",
    ]
    child_env, fds = child_socket(env, port)
    if fds:
        command.extend(["--fd", str(fds[0])])
    with (output / "proxy.log").open("w") as log:
        process = subprocess.Popen(
            command,
            env=child_env,
            pass_fds=fds,
            cwd=output,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            with httpx.Client(trust_env=False, timeout=2) as client:
                for _ in range(120):
                    if process.poll() is not None:
                        raise RuntimeError("Proxy exited; inspect proxy.log")
                    try:
                        if (
                            client.get(
                                listener.probe_base_url + "/health"
                            ).status_code
                            == 200
                        ):
                            break
                    except httpx.HTTPError:
                        pass
                    time.sleep(1)
                else:
                    raise TimeoutError(
                        "Proxy did not become healthy within 120 seconds"
                    )
            yield
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def bcp_proxy_command(
    # Keep the launcher interface shared with resource-aware commands.
    # pylint: disable-next=unused-argument
    experiment: Experiment,
    # Keep the launcher interface shared with resource-aware commands.
    # pylint: disable-next=unused-argument
    site: Site,
    output: Path,
    port: int,
    limit: int = 0,
) -> list[str]:
    """Build the BCP actor command with the method's context-window limit."""
    policy = method_profile(experiment.method)
    mode = policy.mode
    command = [
        sys.executable,
        "-m",
        "self_context.engine.proxy.react_client",
        "--proxy",
        f"http://127.0.0.1:{port}/v1",
        "--model",
        f"{MODELS[experiment.model]}+{mode}",
        "--tasks",
        "tasks830.jsonl",
        "--limit",
        str(limit),
        "--out",
        str(output / "episodes.jsonl"),
        "--max-tokens",
        "1024",
    ]
    if policy.maximum_context_windows is not None:
        command += ["--max-window", str(policy.maximum_context_windows)]
    command += ["--record-dir", str(output / "client-recording")]
    return command


def stage_bcp_layout(site: Site, output: Path) -> None:
    """Link BCP_ROOT/src and BCP_ROOT/data to the local sources and data."""
    layout = output / "bcp"
    layout.mkdir()
    (layout / "src").symlink_to(
        site.vendor_dir / "bcp/src", target_is_directory=True
    )
    (layout / "data").symlink_to(
        site.data_dir / "bcp", target_is_directory=True
    )


def reserve_output(experiment: Experiment, site: Site, limit: int = 0) -> Path:
    """Refuse to overwrite or silently resume a previous launch."""
    output = site.output_dir / experiment.name
    output.mkdir(parents=True, exist_ok=False)
    manifest = experiment.to_dict()
    manifest.update(
        history_schema=HISTORY_SCHEMA,
        status="prepared",
        task_limit=limit,
        smoke=bool(limit),
        full_trajectory_requested=True,
    )
    (output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return output
