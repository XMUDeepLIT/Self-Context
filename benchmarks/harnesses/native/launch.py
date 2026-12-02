"""Construct Harbor jobs for installed agents."""

from __future__ import annotations

import argparse
import copy
import json
import os
import shlex
from pathlib import Path
from urllib.parse import urlsplit

MODELS = ("Qwen3.6-27B", "Qwen3.8-27B")
AGENTS = {
    "acm": "harnesses.native.acm:AcmSmokeAgent",
    "spell": "harnesses.native.spell_agent:SpellTBAgent",
    "clm": "clm_harness.clm_agent.harness:ClmAgent",
}


def load_mini_swe_config(path: Path) -> dict:
    """Load and validate a credential-free mini-SWE-agent YAML profile."""
    # YAML and native assets are required only for native job assembly.
    # pylint: disable-next=import-outside-toplevel
    import yaml

    config = copy.deepcopy(yaml.safe_load(path.read_text()))

    def check_secrets(value):
        if isinstance(value, dict):
            for key, child in value.items():
                credential_name = str(key).lower() in {
                    "api_key",
                    "apikey",
                    "authorization",
                    "access_token",
                    "password",
                    "secret",
                    "token",
                }
                runtime_reference = (
                    isinstance(child, str)
                    and child.startswith("${")
                    and child.endswith("}")
                )
                if (
                    credential_name
                    and child not in (None, "")
                    and not runtime_reference
                ):
                    raise ValueError(
                        "Native method YAML must use runtime environment "
                        "references, not credentials"
                    )
                check_secrets(child)
        elif isinstance(value, list):
            for child in value:
                check_secrets(child)

    check_secrets(config)
    sampling = config["model"].setdefault("model_kwargs", {})
    body = sampling.setdefault("extra_body", {})
    chat = body.setdefault("chat_template_kwargs", {})
    chat.setdefault("enable_thinking", True)
    return config


# pylint: disable-next=invalid-name
_mini_config = load_mini_swe_config


def build_installed_job(
    profile_path: Path,
    *,
    policy: str,
    model: str,
    job_name: str,
    jobs_dir: Path,
    harbor_python: Path,
    actor_base_url: str,
    method_config: Path | None = None,
    policy_payload: Path | None = None,
    spell_bundle: Path | None = None,
    shim: Path | None = None,
    clm_source: Path | None = None,
) -> dict:
    """Return {job, environment, argv_prefix, evidence, artifact_contract}.

    The caller writes job JSON and appends --config PATH to argv_prefix.
    """
    # YAML and native assets are required only for native job assembly.
    # pylint: disable-next=import-outside-toplevel
    from harnesses.native.assets import digest_tree, validate_profile

    profile_path = Path(profile_path).resolve()
    profile = validate_profile(profile_path)
    if policy not in AGENTS or model not in MODELS:
        raise ValueError(
            "Installed job supports ACM/SPELL/CLM and the two supported models"
        )
    version = profile.get("harbor_version", "0.20.0")
    if (policy == "clm") != (version == "0.16.1"):
        raise ValueError(
            "CLM requires its separate 0.16.1 profile; ACM/SPELL require 0.20.0"
        )
    if profile["benchmark"] == "bcp-clm":
        raise ValueError("Use harnesses.bcp_clm.build_job for BCP CLM settings")
    url = urlsplit(actor_base_url)
    if (
        url.scheme not in ("http", "https")
        or not url.hostname
        or url.username
        or url.password
    ):
        raise ValueError("Explicit credential-free actor API base required")
    root = Path(__file__).resolve().parents[2]
    base = profile_path.parent
    assets = profile["assets"]
    harbor_root = (base / assets["harbor"]["path"]).resolve()
    python_path = [
        str(root),
        str(harbor_root if version == "0.16.1" else harbor_root / "src"),
    ]
    env = {
        "AGENTENV_TEMPLATE_MAP": str(
            (base / profile["template_map"]).resolve()
        ),
        "AGENTENV_OWNER": profile["owner"],
        "OPENAI_BASE_URL": actor_base_url,
        "OPENAI_API_BASE": actor_base_url,
        "SELF_CONTEXT_API_BASE": actor_base_url,
    }
    if policy == "clm":
        kwargs = {
            "api_base": actor_base_url,
            "max_steps": 100,
            "temperature": 0.6,
            "top_p": 0.95,
            "max_tokens": 32768,
            "enable_thinking": True,
            "flops_model_key": "27b",
            "context_budget_tokens": 32000,
            "cost_metric": "usd",
            "emit_ctx_trajectory": True,
        }
        if clm_source is not None:
            source = Path(clm_source).resolve() / "clm"
            if not (source / "clm_harness/clm_agent/harness.py").is_file():
                raise ValueError("Missing CLM actor source")
            python_path.append(str(source))
    elif policy == "spell":
        if (
            spell_bundle is None
            or not Path(spell_bundle).is_file()
            or shim is None
            or not Path(shim).is_dir()
        ):
            raise ValueError(
                "SPELL needs its bundle file and musl shim directory"
            )
        kwargs = {
            "api_base": actor_base_url,
            "depth": 100,
            "temperature": 0.6,
            "top_p": 0.95,
            "max_tokens": 32768,
            "enable_thinking": True,
            "trace": True,
            "bundle_path": str(Path(spell_bundle).resolve()),
        }
        env["SELF_CONTEXT_SHIM"] = str(Path(shim).resolve())
    else:
        if method_config is None or policy_payload is None:
            raise ValueError(
                "ACM needs its YAML and full native controller payload"
            )
        digest_tree(Path(policy_payload))
        kwargs = {"config": load_mini_swe_config(Path(method_config))}
        env.update(
            NATIVE_POLICY_PAYLOAD=str(Path(policy_payload).resolve()),
            NATIVE_MINISWE_SOURCE=str(
                (base / assets["mini_swe"]["path"]).resolve()
            ),
            HARBOR_AGENT_OFFLINE_BUNDLE=str(
                (base / assets["offline_bundle"]["path"]).resolve()
            ),
        )
    python_path.append(os.environ.get("PYTHONPATH", ""))
    env["PYTHONPATH"] = os.pathsep.join(python_path)
    job = {
        "job_name": job_name,
        "jobs_dir": str(Path(jobs_dir).resolve()),
        "n_attempts": 1,
        "n_concurrent_trials": (
            89 if profile["benchmark"] == "terminal-bench" else 100
        ),
        "retry": {"max_retries": 0},
        "datasets": [{"path": str((base / profile["tasks"]).resolve())}],
        "environment": {
            "import_path": (
                "harnesses.native.agentenv16:ClmAgentEnv"
                if policy == "clm"
                else "harnesses.native.agentenv:AgentEnvEnvironment"
            ),
            "force_build": False,
            "delete": True,
        },
        "agents": [
            {
                "import_path": AGENTS[policy],
                "model_name": "openai/" + model,
                "include_logs": [],
                "exclude_logs": [],
                "override_timeout_sec": 604800,
                "kwargs": kwargs,
            }
        ],
    }
    if profile["benchmark"] == "qwenclawbench":
        # Preserve each task's ORIGINAL official verifier. Do not select an
        # OpenClaw actor or replace the task-level grader with host inference.
        job["verifier"] = {
            "env": {
                key: "${" + key + "}"
                for key in ("JUDGE_BASE_URL", "JUDGE_API_KEY", "JUDGE_MODEL")
            }
        }
    contract = {
        "clm": [
            "agent/trajectory.json",
            "agent/usage.json",
            "agent/context_snapshots/turn-*.json",
        ],
        "spell": [
            "agent/spell-request.json",
            "agent/spell-response.json",
            "agent/spell-trace/trace.edn",
            "agent/spell-trace/*.spl",
        ],
        "acm": [
            "agent/mini-swe-agent.trajectory.json",
            "agent/trajectory.json",
        ],
    }[policy]
    return {
        "job": job,
        "environment": env,
        "argv_prefix": [
            str(Path(harbor_python).absolute()),
            "-m",
            "harbor.cli.main",
            "run",
        ],
        "evidence": {
            "profile": str(profile_path),
            "task_manifest": str((base / profile["task_manifest"]).resolve()),
            "harbor_version": version,
            "actor": AGENTS[policy],
            "native_verifier": True,
        },
        "artifact_contract": (
            contract
            + ["result.json", "verifier/reward.txt"]
            + (
                ["verifier/grading.json", "verifier/transcript.json"]
                if profile["benchmark"] == "qwenclawbench"
                else []
            )
        ),
    }


def main():
    """Build an installed-actor job from an explicit native profile."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--policy", choices=tuple(AGENTS), required=True)
    parser.add_argument("--method-config", type=Path)
    parser.add_argument("--policy-payload", type=Path)
    parser.add_argument("--spell-bundle", type=Path)
    parser.add_argument("--shim", type=Path)
    parser.add_argument("--clm-source", type=Path)
    parser.add_argument("--actor-base-url", required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--job-name", required=True)
    parser.add_argument("--jobs-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--harbor-python", type=Path, required=True)
    parser.add_argument(
        "--rounds",
        type=int,
        choices=(1,),
        default=1,
        help="one experiment = one native attempt; launch a/b/c independently",
    )
    args = vars(parser.parse_args())
    output = args.pop("output")
    args.pop("rounds")
    args["profile_path"] = args.pop("profile")
    if output.exists():
        parser.error("Use a new immutable job config path")
    plan = build_installed_job(**args)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as handle:
        json.dump(plan["job"], handle, indent=2)
        handle.write("\n")
    plan["argv"] = [*plan["argv_prefix"], "--config", str(output.resolve())]
    plan["shell"] = (
        "env "
        + " ".join(
            shlex.quote(k + "=" + v) for k, v in plan["environment"].items()
        )
        + " "
        + shlex.join(plan["argv"])
    )
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
