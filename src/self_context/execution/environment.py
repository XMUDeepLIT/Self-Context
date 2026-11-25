"""Build actor environments with original sampling and budgets."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from .. import runner
from ..config import Site
from ..experiments import Experiment
from ..network import Listener
from . import judge_transport, networking, security, settings


def for_run(
    experiment: Experiment,
    site: Site,
    output: Path,
    port: int,
    gate_port: int = 8421,
    judge_port: int | None = None,
) -> dict[str, str]:
    """Build the child environment with isolated actor and judge credentials."""
    env = runner.proxy_environment(experiment, site, output, port)
    env["SELF_CONTEXT_TRANSPORT_ROLE"] = "model"
    listener = networking.listener_for(experiment, port)
    env["SELF_CONTEXT_PROXY_BIND"] = listener.bind_host
    env["NATIVE_ACTOR_BASE_URL"] = (
        listener.public_api_url
        if listener.advertised_host
        else listener.local_api_url
    )
    env["GATEWAY_API_KEY"] = (
        ""
        if security.local_listener(listener)
        else os.environ.get("GATEWAY_API_KEY", "")
    )
    client_key = (
        security.actor_key(site.api_key)
        if experiment.benchmark != "bcp" and experiment.method != "clm"
        else site.api_key
    )
    actor_base = (
        listener.local_api_url
        if experiment.benchmark == "bcp"
        else site.model_base_url
    )
    folder = site.root / "baselines" / settings.method_folder(experiment.method)
    env.update(
        {
            "PYTHONPATH": os.pathsep.join([str(folder), env["PYTHONPATH"]]),
            "PYTHONDONTWRITEBYTECODE": "1",
            "SELF_CONTEXT_ENGINE": str(site.root),
            "SELF_CONTEXT_PYTHON": sys.executable,
            "SELF_CONTEXT_TASKS830_JSONL": str(
                site.data_dir / "bcp/build/tasks830.jsonl"
            ),
            "SELF_CONTEXT_QWEN_TOKENIZER_ROOT": str(site.model_dir) + os.sep,
            "SELF_CONTEXT_MODEL_URL": actor_base + "/chat/completions",
            "SELF_CONTEXT_API_BASE": actor_base,
            "OPENAI_BASE_URL": actor_base,
            "OPENAI_API_BASE": actor_base,
            "OPENAI_API_KEY": client_key,
            "FOLD_ENDPOINT": actor_base,
            "MODEL_BASE_URL": actor_base,
            "MODEL_API_KEY": site.api_key,
            "SELF_CONTEXT_UPSTREAM_URL": (
                Listener(gate_port).local_api_url
                if experiment.benchmark == "bcp"
                else site.model_base_url
            ),
            "ACM_ARCHIVE_DIR": str(output / "acm-archives"),
            "NB_METHOD": settings.method_folder(experiment.method),
            "SELF_CONTEXT_SPELL_BASELINE": str(output / "spell-runtime"),
            "SELF_CONTEXT_SPELL_JOBS": str(output / "spell-jobs"),
            "NATIVE_POLICY_PAYLOAD": str(output / "acm-payload"),
            "JUDGE_BASE_URL": site.judge_base_url or site.model_base_url,
            "JUDGE_MODEL": site.judge_model,
        }
    )
    if experiment.method == "acm" or (
        experiment.benchmark == "bcp"
        and experiment.method not in settings.PROXY_METHODS
    ):
        env["SELF_CONTEXT_MODE"] = "passthrough"
    if experiment.method == "clm":
        env["CLM_EDIT_GATE"] = "shrink"
        if os.environ.get("SELF_CONTEXT_CLM_PATH"):
            env["PYTHONPATH"] = (
                str(Path(os.environ["SELF_CONTEXT_CLM_PATH"]) / "clm")
                + os.pathsep
                + env["PYTHONPATH"]
            )
    if (
        experiment.benchmark == "tb21"
        and experiment.method not in settings.INSTALLED_METHODS
    ):
        env["OPENAI_BASE_URL"] = env["OPENAI_API_BASE"] = (
            listener.public_api_url
        )
        env["MSWEA_API_KEY"] = env["OPENAI_API_KEY"] = client_key
    if experiment.benchmark != "bcp" and experiment.method != "clm":
        env["MSWEA_API_KEY"] = client_key
    if (
        experiment.benchmark == "qwenclaw"
        and not settings.uses_installed_actor(experiment)
    ):
        home, runtime = settings.qc_actor_paths(output)
        env["NATIVE_QC_HOME"], env["NATIVE_QC_RUNTIME_ENV"] = (
            str(home),
            str(runtime),
        )
    if experiment.benchmark == "qwenclaw":
        judge_transport.configure(
            env, site, judge_transport.port_for(port, gate_port, judge_port)
        )
    return env
