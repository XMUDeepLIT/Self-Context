"""Fail-closed inspection of CPU-only native Docker containers."""


def verify_container(config: dict, *, cpu: int | None = None) -> None:
    """Reject unexpected runtimes, devices, privilege or missing CPU limits."""
    host = config["HostConfig"]
    if (
        host.get("Runtime") != "runc"
        or host.get("Privileged")
        or host.get("Devices")
        or host.get("DeviceRequests")
        or host.get("DeviceCgroupRules")
    ):
        raise RuntimeError(
            "Native Docker requires unprivileged runc without devices"
        )
    if cpu is not None and host.get("NanoCpus") != cpu * 1_000_000_000:
        raise RuntimeError("Native Docker did not retain the task CPU limit")
    environment = config["Config"].get("Env") or []
    if "NVIDIA_VISIBLE_DEVICES=void" not in environment:
        raise RuntimeError(
            "Native Docker must explicitly disable NVIDIA devices"
        )
