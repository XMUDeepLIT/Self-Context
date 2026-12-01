# pylint: disable=invalid-name  # Required Python entry-point filename.
# pylint: enable=invalid-name
"""Native QwenClawBench CLI with dependency-free help."""

import argparse
import os
import runpy
import sys
from pathlib import Path


def main():
    """Dispatch the native QwenClawBench actor command."""
    parser = argparse.ArgumentParser(
        description=(
            "Official QwenClawBench CLI over AgentENV or explicit host Docker."
        ),
        epilog=(
            "Following --, pass official arguments: --model PROVIDER/MODEL "
            "--judge MODEL --concurrency 100 --runs 1 --output-dir PATH "
            "--log-file PATH"
        ),
    )
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument(
        "--model", choices=("Qwen3.6-27B", "Qwen3.8-27B"), required=True
    )
    parser.add_argument(
        "--policy",
        required=True,
        help="policy bridge identity (all policies use this native transport)",
    )
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--provider", required=True)
    parser.add_argument(
        "--base-url",
        required=True,
        help="explicit external policy bridge OpenAI-compatible endpoint",
    )
    parser.add_argument("--openclaw-home", type=Path, required=True)
    parser.add_argument(
        "--runtime-env",
        type=Path,
        required=True,
        help="private runtime credentials file, not bundled or staged",
    )
    parser.add_argument(
        "--exact-context-delegate",
        action="store_true",
        help=(
            "SelfCompact/MEM1 bridge owns exact 131072-token admission and "
            "shared 100-call cap"
        ),
    )
    parser.add_argument(
        "--patch-receipts", type=Path, help="new run's patch receipt directory"
    )
    parser.add_argument("native_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.policy.lower() in {"acm", "spell", "clm"}:
        parser.error(
            "ACM/SPELL/CLM require their actual Harbor-installed actors; "
            "use harnesses.native.launch"
        )
    # Parse CLI arguments before loading native benchmark adapters.
    # pylint: disable-next=import-outside-toplevel
    from harnesses.native.assets import (
        validate_connection,
        validate_profile,
        validate_template_map,
    )

    backend = os.environ.get("NATIVE_BACKEND", "agentenv")
    if backend == "agentenv":
        validate_connection(os.environ)
    profile = validate_profile(args.profile)
    if profile["benchmark"] != "qwenclawbench" or (
        backend == "agentenv"
        and profile["owner"] != os.environ["AGENTENV_OWNER"]
    ):
        parser.error("QwenClawBench profile with matching owner required")
    if not args.openclaw_home.is_dir() or {
        p.name for p in args.openclaw_home.iterdir()
    } != {"openclaw.json"}:
        parser.error(
            "OpenClaw home must contain only its minimal openclaw.json "
            "configuration"
        )
    # Parse CLI arguments before loading native benchmark adapters.
    # pylint: disable-next=import-outside-toplevel
    from harnesses.native.assets import digest_tree

    digest_tree(args.openclaw_home)
    if args.runtime_env.stat().st_mode & 0o077:
        parser.error("Runtime env file must have mode 0600 or stricter")
    templates = validate_template_map(
        args.profile.resolve().parent / profile["template_map"]
    )
    if backend == "agentenv" and len(set(templates.values())) != 1:
        parser.error(
            "QC official native runner requires one shared verified "
            "OpenClaw template"
        )
    # Parse CLI arguments before loading native benchmark adapters.
    # pylint: disable-next=import-outside-toplevel
    from harnesses.qwenclawbench.settings import QwenClawSettings

    delegate = args.policy in ("selfcompact", "mem1")
    if delegate and (
        not args.exact_context_delegate or args.patch_receipts is None
    ):
        parser.error(
            "SelfCompact/MEM1 require --exact-context-delegate and "
            "--patch-receipts"
        )
    settings = QwenClawSettings(
        model=args.model,
        provider=args.provider,
        policy=args.policy,
        run_name=args.run_name,
        base_url=args.base_url,
        openclaw_home=args.openclaw_home.resolve(),
        runtime_environment=args.runtime_env.resolve(),
        template=next(iter(templates.values())),
        owner=profile["owner"],
        backend=backend,
        docker_image=os.environ.get("QWENCLAW_DOCKER_IMAGE", ""),
        docker_network=os.environ.get("QWENCLAW_DOCKER_NETWORK", "default"),
        exact_context_delegate="131072" if delegate else "",
        patch_receipts=args.patch_receipts.resolve() if delegate else None,
    )
    if backend == "docker":
        # Resolve launch-only adapters after dependency-free CLI help.
        # pylint: disable-next=import-outside-toplevel
        from harnesses.qwenclawbench.docker_transport import (
            validate_profile_image,
        )

        validate_profile_image(args.profile, profile, settings.docker_image)
    native = (
        args.native_args[1:]
        if args.native_args[:1] == ["--"]
        else args.native_args
    )
    if any(
        value == "--cleanup"
        or value.startswith(("--docker-image", "--dataset"))
        for value in native
    ):
        parser.error(
            "Docker options and dataset overrides are not supported by "
            "the native entry point"
        )
    if "--runs" in native:
        index = native.index("--runs")
        if index + 1 >= len(native) or native[index + 1] != "1":
            parser.error(
                "One experiment must use --runs 1; launch a/b/c separately"
            )
    if any(value.startswith("--runs=") for value in native):
        parser.error("Use --runs 1, not a multi-attempt experiment")
    expected_model = args.provider + "/" + args.model
    if "--model" in native:
        i = native.index("--model")
        if i + 1 >= len(native) or native[i + 1] != expected_model:
            parser.error(
                "Official model argument must match the wrapper provider/model"
            )
    else:
        native = ["--model", expected_model, *native]
    if any(value.startswith("--model=") for value in native):
        parser.error("Use --model VALUE, not --model=VALUE")
    if "--judge" not in native:
        parser.error("Explicit official --judge MODEL is required")
    dataset = (
        args.profile.resolve().parent / profile["assets"]["qc_dataset"]["path"]
    )
    sys.argv = ["qwenclawbench", "--dataset", str(dataset.resolve()), *native]
    runpy.run_module(
        "harnesses.qwenclawbench.runner",
        run_name="__main__",
        init_globals={"NATIVE_SETTINGS": settings},
    )


if __name__ == "__main__":
    main()
