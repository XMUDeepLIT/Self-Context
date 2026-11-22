"""Grade BrowseComp predictions with an OpenAI-compatible judge."""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import glob
import hashlib
import json
import logging
import os
import re

import httpx
from openai import OpenAI

# Protocol text retains its original spelling and line breaks.
# pylint: disable=line-too-long
GRADER = """Judge whether the following [response] to [question] is correct or not based on the
precise and unambiguous [correct_answer] below.

[question]: {question}

[response]: {response}

[correct_answer]: {correct_answer}

Your judgement must be in the format and criteria specified below:

extracted_final_answer: The final exact answer extracted from the [response]. Put the extracted
answer as 'None' if there is no exact, final answer to extract from the response.

reasoning: Explain why the extracted_final_answer is correct or incorrect based on
[correct_answer], focusing only on if there are meaningful differences between [correct_answer]
and the extracted_final_answer. Do not comment on any background to the problem, do not attempt to
solve the problem, do not argue for any answer different than [correct_answer], focus only on
whether the answers match.

correct: Answer 'yes' if extracted_final_answer matches the [correct_answer] given above, or is
within a small margin of error for numerical problems. Answer 'no' otherwise, i.e. if there is any
inconsistency, ambiguity, non-equivalency, or if the extracted answer is incorrect.
"""
# pylint: enable=line-too-long


_LOGGER = logging.getLogger(__name__)


class Judge:
    """BrowseComp answer grader with a persistent per-answer cache."""

    def __init__(self, base_url: str, model: str, cache_dir: str) -> None:
        # Keep judge requests independent of host proxy settings.
        """Configure the grading endpoint and restore cached judgments."""
        self.client = OpenAI(
            base_url=base_url,
            api_key="EMPTY",
            timeout=300.0,
            http_client=httpx.Client(trust_env=False, timeout=300.0),
        )
        self.model = model
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        self.prompt_tokens = self.completion_tokens = 0

    def grade(
        self, question: str, response: object, gold: str
    ) -> tuple[float, str]:
        """Grade an answer against the task gold and cache the judgment."""
        if response is None or not str(response).strip():
            return 0.0, "empty response"
        key = hashlib.sha1(
            "\x00".join(
                [self.model, question, str(response), str(gold)]
            ).encode()
        ).hexdigest()
        path = os.path.join(self.cache_dir, key + ".json")
        if os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as cached:
                    d = json.load(cached)
                return d["correct"], d["raw"]
            except (OSError, KeyError, TypeError, ValueError):
                _LOGGER.debug(
                    "Cached judgment could not be read", exc_info=True
                )
        msg = GRADER.format(
            question=question,
            response=str(response)[:4000],
            correct_answer=gold,
        )
        try:
            r = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": msg}],
                temperature=0.0,
                max_tokens=400,
                seed=0,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
        except Exception as exc:
            # Propagate judge failures instead of assigning a score.
            raise RuntimeError(
                f"judge call failed ({type(exc).__name__}: "
                f"{exc}). Refusing to score "
                f"0 silently."
            ) from exc
        self.prompt_tokens += r.usage.prompt_tokens
        self.completion_tokens += r.usage.completion_tokens
        raw = r.choices[0].message.content or ""
        m = re.search(r"correct\s*:\s*(yes|no)", raw, re.IGNORECASE)
        val = 1.0 if (m and m.group(1).lower() == "yes") else 0.0
        try:
            tmp = f"{path}.{os.getpid()}"
            with open(tmp, "w", encoding="utf-8") as cached:
                json.dump(
                    {"correct": val, "raw": raw[-600:]},
                    cached,
                    ensure_ascii=False,
                )
            os.replace(tmp, path)
        except (OSError, TypeError, ValueError):
            _LOGGER.debug("Judgment cache could not be written", exc_info=True)
        return val, raw


def main() -> None:
    """Grade completed BrowseComp episodes from a JSONL input file."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_bcp")
    ap.add_argument("--base-url", default="http://127.0.0.1:8413/v1")
    ap.add_argument("--model", default="qwen36-35b-a3b")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    judge = Judge(
        args.base_url, args.model, os.path.join(args.results, "judgecache")
    )
    rows = []
    for path in sorted(glob.glob(os.path.join(args.results, "*.jsonl"))):
        with open(path, encoding="utf-8") as result_file:
            result_lines = result_file.readlines()
        for line in result_lines:
            try:
                r = json.loads(line)
            except (TypeError, ValueError):
                continue
            # Only episode rows are gradable; a proxy trace or any other JSONL
            # that
            # happens to share the directory is skipped rather than crashing the
            # run.
            if all(
                k in r for k in ("arm", "task_id", "question", "gold_answer")
            ):
                rows.append(r)
    if not rows:
        print(f"no results in {args.results}/")
        return
    print(f"grading {len(rows)} episodes with {args.model} ...")

    def work(r):
        score, _ = judge.grade(
            r["question"], r["pred_answer"], r["gold_answer"]
        )
        return r["arm"], r["task_id"], score

    scores: dict[tuple[str, int], float] = {}
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for arm, tid, score in ex.map(work, rows):
            scores[(arm, tid)] = score

    out = os.path.join(args.results, "scores.json")
    with open(out, "w", encoding="utf-8") as scores_file:
        json.dump(
            {f"{a}|{t}": s for (a, t), s in scores.items()},
            scores_file,
            indent=1,
        )
    print(
        f"wrote {out}   judge tokens: {judge.prompt_tokens} in / "
        f"{judge.completion_tokens} out"
    )

    by_arm: dict[str, list[float]] = {}
    for (arm, _), s in scores.items():
        by_arm.setdefault(arm, []).append(s)
    for arm in sorted(by_arm):
        v = by_arm[arm]
        print(f"  {arm:10} n={len(v):3}  accuracy {sum(v) / len(v):.1%}")


if __name__ == "__main__":
    main()
