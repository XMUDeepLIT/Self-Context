#!/usr/bin/env python3
"""Run BCP Context-Folding with thread-local tokenizer handles."""

import asyncio
import hashlib
import json
from pathlib import Path

import run_bcp_v7_pod as pod
from canonical_thread_tools import install


async def main() -> None:
    """Install thread-local tokenizers and launch the CPU Pod driver."""
    args = pod.runner.base.parse_args()
    install(pod.runner.base.env_bcp)
    paths = [
        Path(__file__),
        Path(__file__).with_name("canonical_thread_tools.py"),
        Path(pod.__file__),
    ]
    receipt = args.out.with_name(args.out.name + ".thread_transport.json")
    with receipt.open("x") as f:
        json.dump(
            {
                "source_hashes": {
                    str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in paths
                }
            },
            f,
            indent=2,
        )
    await pod.main()


if __name__ == "__main__":
    asyncio.run(main())
