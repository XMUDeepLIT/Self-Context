"""CPU-only synthetic actor for the opt-in actual Harbor Trial test."""

import json

from harbor.agents.base import BaseAgent


class SyntheticActor(BaseAgent):

    @staticmethod
    def name():
        return "synthetic-docker-contract"

    def version(self):
        return "1"

    async def setup(self, environment):
        pass

    async def run(self, instruction, environment, context):
        result = await environment.exec(
            'test ! -e /tests/test.sh && test -z "$JUDGE_API_KEY" '
            "&& test -f /workspace/input.txt && printf final > /workspace/answer.txt "
            "&& cat /workspace/answer.txt",
            cwd="/",
            user="root",
        )
        if result.return_code:
            raise RuntimeError("Actor/verifier separation failed")
        history = [
            {"role": "user", "content": instruction},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "last",
                        "type": "function",
                        "function": {"name": "bash", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "last", "content": result.stdout},
            {"role": "assistant", "content": "done"},
        ]
        (self.logs_dir / "trajectory.json").write_text(json.dumps(history))
        (self.logs_dir / "mini-swe-agent.trajectory.json").write_text(
            json.dumps({"messages": history})
        )
