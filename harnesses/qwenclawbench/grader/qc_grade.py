"""Harbor verifier for a QwenClawBench task: official grading, run inside the task container.

  1. convert the agent's logs (/logs/agent) to an OpenClaw transcript (to_openclaw.py);
  2. snapshot the workspace (copy, like the official harness grades a docker-cp'd snapshot);
  3. call the OFFICIAL lib_grading.grade_task (automated grade() + LLM judge, penalized hybrid
     scoring) -- unmodified copies of the harness's scripts/lib_*.py live next to this file;
  4. write reward.txt (= official score), grading.json, transcript.json, workspace.tar.gz.
A judge that never answers raises -> no reward file -> harbor marks the trial as an error (a gap).
"""
import json
import os
import shutil
import sys
import tarfile
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.modules.setdefault("yaml", types.ModuleType("yaml"))  # lib_tasks imports yaml; only Task is used

import lib_grading  # noqa: E402  (official, unmodified)
from lib_tasks import Task  # noqa: E402
import to_openclaw  # noqa: E402


def main():
    task_json, workspace, agent_dir, out = (Path(a) for a in sys.argv[1:5])
    out.mkdir(parents=True, exist_ok=True)
    spec = json.loads(task_json.read_text(encoding="utf-8"))
    task = Task(**spec)

    kind, transcript = to_openclaw.convert(agent_dir, task.prompt)
    (out / "transcript.json").write_text(json.dumps(transcript, indent=1, ensure_ascii=False), encoding="utf-8")

    snap = Path("/tmp/qwenclawbench_grade") / task.task_id
    if snap.exists():
        shutil.rmtree(snap)
    shutil.copytree(workspace, snap, symlinks=True)
    try:
        with tarfile.open(out / "workspace.tar.gz", "w:gz") as t:
            t.add(str(snap), arcname="workspace")
    except Exception as e:  # audit copy only
        print("workspace tar failed:", e, file=sys.stderr)

    n_asst = sum(1 for e in transcript if e.get("message", {}).get("role") == "assistant")
    execution_result = {"transcript": transcript, "workspace": str(snap),
                        "status": "success" if n_asst else "error"}
    judge = os.environ["JUDGE_MODEL"]
    t0 = time.time()
    g = lib_grading.grade_task(task=task, execution_result=execution_result, skill_dir=HERE,
                               judge_model=judge, verbose=True)
    res = g.to_dict()
    res.update({"transcript_source": kind, "transcript_events": len(transcript),
                "assistant_messages": n_asst, "judge_model": judge, "grading_seconds": round(time.time() - t0, 1)})
    (out / "grading.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "reward.txt").write_text(f"{float(g.score):.6f}\n")
    print(json.dumps({k: res[k] for k in ("task_id", "score", "score_simple", "grading_type",
                                          "transcript_source", "transcript_events")}))


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
