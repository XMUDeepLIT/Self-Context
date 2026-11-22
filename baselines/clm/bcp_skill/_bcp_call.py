"""Expose the canonical BCP service as sandbox command-line tools."""

import json
import os
import sys
import urllib.request

URL = os.environ["BCP_SEARCH_URL"]


def call(tool: str) -> None:
    """Submit JSON arguments or record the native final answer artifact."""
    raw_arguments = " ".join(sys.argv[1:]).strip() or "{}"
    try:
        arguments = json.loads(raw_arguments)
    except ValueError:
        print(
            f"{tool} error: argument must be one JSON object, "
            f"e.g. {tool} '{{...}}'"
        )
        sys.exit(2)
    if tool == "finish":
        answer = str(arguments.get("answer") or "").strip()
        os.makedirs("/app", exist_ok=True)
        with open("/app/answer.txt", "w", encoding="utf-8") as answer_file:
            answer_file.write(answer + "\n")
        print(f"Recorded answer: {answer}")
        return
    request = urllib.request.Request(
        f"{URL}/{tool}",
        data=json.dumps(arguments).encode(),
        headers={"Content-Type": "application/json"},
    )
    print(urllib.request.urlopen(request, timeout=300).read().decode())
