# Results and aggregation

**English** | [简体中文](zh/results.md)

For the manuscript's benchmark scores, full tables and gains over Vanilla
Harness, see [paper-reported results](paper-results.md). This guide explains
how to aggregate fresh runs and interpret their completion and accounting.

## Repetitions

Run each model, benchmark, and method with seeds 0, 1, and 2. A seed identifies a
repetition and is sent as a sampling seed where the client supports it. BCP's
ordinary actor uses greedy generation. Records include the repetition identifier
and actual request parameters.

## Scores

| Benchmark | Score |
| --- | --- |
| BrowseComp-Plus | Independent answer judging with Qwen3.8-27B; gold remains hidden from the actor |
| Terminal-Bench | Executable verifier's binary reward |
| QwenClawBench | Native partial credit in [0, 1] |

Keep QwenClaw partial credit rather than thresholding it. Failed tasks contribute
zero; missing verifier records are missing data, not zero scores. Actor and judge
usage are separate. Unknown usage is `null`, with observed partial totals reported
separately.

Completion has three independent dimensions:

- **Grade completion:** every selected task has a valid verifier result.
- **Actor exit:** whether the actor process finished normally.
- **Recording completion:** whether the required trajectory artifacts are complete.

A valid verifier grade survives a later abnormal actor exit or budget stop.
Infrastructure failures have a separate status from task failures.

## Aggregate runs

The command reads `run.json` and `grades.json` from each run directory.
`grades.json` is a list of records with task ID, score, and a grade-source label.
Generated records also include source artifact paths and hashes. A minimal
QwenClaw record is:

```json
[{"task_id": "example-id", "score": 0.5, "grade_source": "native verifier"}]
```

```sh
self-context aggregate outputs/qwen38/bcp/self-context/seed-0 \
  outputs/qwen38/bcp/self-context/seed-1 \
  outputs/qwen38/bcp/self-context/seed-2
```

The aggregate reports every supplied repetition, its mean, and sample standard
deviation. It rejects duplicate tasks, invalid scores, missing grade sources,
incomplete task cohorts, and smoke runs. Supply full benchmark runs only.
