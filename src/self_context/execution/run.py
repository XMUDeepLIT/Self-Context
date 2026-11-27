"""Execute staged runs through grading and recording."""

from __future__ import annotations

import os
from pathlib import Path

from .. import runner
from ..config import Site
from ..experiments import Experiment
from ..network import Listener
from . import (
    environment,
    judge_transport,
    listeners,
    metadata,
    networking,
    planning,
    preflight,
    processes,
    recording,
    settings,
    staging,
)
from .model import RunPlan, RunResult


def launch(
    experiment: Experiment, site: Site, limit: int = 0, dry_run: bool = False
) -> RunPlan | RunResult:
    """Prepare, execute, and grade one experiment using run-owned resources."""
    if dry_run:
        return planning.plan_launch(experiment, site, limit)
    with listeners.ServerSet() as servers:
        return _launch(experiment, site, limit, servers)


def _launch(
    experiment: Experiment, site: Site, limit: int, servers: listeners.ServerSet
) -> RunResult:
    """Execute a validated run and clean up only its owned processes."""
    host = networking.bind_host_for(experiment)
    port = servers.reserve(host, int(os.environ.get("POLICY_PROXY_PORT") or 0))
    gate_port = (
        (
            int(os.environ["BCP_GATE_PORT"])
            if os.environ.get("BCP_GATE_PORT")
            else runner.unused_port()
        )
        if experiment.benchmark == "bcp"
        else 8421
    )
    if experiment.benchmark == "bcp" and gate_port == port:
        raise runner.RunConfigurationError(
            "Gate and proxy require distinct local ports"
        )
    judge_port = (
        servers.reserve(networking.sandbox_bind_host())
        if experiment.benchmark == "qwenclaw"
        else None
    )
    plan = planning.plan_launch(
        experiment, site, limit, port, gate_port, judge_port
    )
    preflight.check(plan, experiment, site)
    env = environment.for_run(
        experiment, site, Path(plan["output"]), port, gate_port, judge_port
    )
    ids = settings.canonical_ids(experiment, site, limit)
    output = runner.reserve_output(experiment, site, limit)
    record = metadata.RunRecord.open(site, plan, output)
    manifest = record.data
    try:
        record.save("prepared")
        staging.prepare(experiment, site, plan, env, output, manifest)
        record.save("running")
        processes.execute(
            plan["commands"],
            servers.environment(env),
            output,
            Listener(port, plan["listener"]["bind_host"]),
            Listener(gate_port),
        )
        record.save("grading")
        # Load grading dependencies only after actor execution completes.
        # pylint: disable-next=import-outside-toplevel
        from ..grading import extract_native_grades, grade_bcp

        if experiment.benchmark == "bcp":
            episodes = output / (
                "episodes.jsonl"
                if experiment.method in settings.PROXY_METHODS | {"acm"}
                else "actor/episodes.jsonl"
            )
            grade_bcp(output, episodes, site, plan["selected_tasks"])
        else:
            extract_native_grades(
                output,
                output / "native",
                experiment.benchmark,
                plan["selected_tasks"],
                policy=settings.method_folder(experiment.method)
                if settings.uses_installed_actor(experiment)
                else None,
                expected_ids=ids,
                require_trajectories=False,
            )
        if experiment.benchmark == "qwenclaw":
            manifest["judge_usage"] = judge_transport.publish_usage(output)
        record.save("validating-recording")
        try:
            evidence = recording.validate(experiment, output)
        except (ValueError, OSError):
            manifest["full_trajectory_validation"] = {
                "requested": True,
                "validated": False,
            }
            raise
        manifest["full_trajectory_validation"] = evidence
        terminal_status = (
            "incomplete-recording"
            if evidence.get("coverage_limitations")
            else "completed"
        )
        record.save(terminal_status)
    except BaseException:
        if experiment.benchmark == "qwenclaw":
            try:
                manifest["judge_usage"] = judge_transport.publish_usage(output)
            except (OSError, ValueError) as error:
                manifest["judge_usage_recording_error"] = type(error).__name__
        record.save("failed")
        raise
    return {
        "status": terminal_status,
        "output": str(output),
        "grades": str(output / "grades.json"),
    }
