"""Verified chunked upload repair used by native AgentENV trials."""

import asyncio
import base64
import hashlib
import shlex
import tarfile
import tempfile
import time
import uuid
from pathlib import Path


class VerifiedUploads:
    """Verify uploaded task bytes before native execution can start."""

    async def upload_file(self, source_path, target_path):
        """Upload one local file and verify the actual remote content digest."""
        source = Path(source_path)
        # Read before awaiting upload so each chunk owns its exact source bytes.
        with source.open("rb") as handle:  # noqa: ASYNC230
            expected_sha = hashlib.file_digest(handle, "sha256").hexdigest()
        # Bootstrap in the command namespace, not the file API namespace. Envd
        # validates cwd before running mkdir; the task cwd may not exist yet.
        target = shlex.quote(str(target_path))
        parent = shlex.quote(str(Path(target_path).parent))
        result = await self.exec(f"mkdir -p {parent}", user="root", cwd="/")
        if result.return_code:
            raise RuntimeError("could not create upload parent directory")
        if source.stat().st_size <= 1024 * 1024:
            for _ in range(8):
                await super().upload_file(source_path, target_path)
                result = await self.exec(
                    (
                        f'test -f {target} && test "$(wc -c < {target})" -eq '
                        f'{source.stat().st_size} && test "$(sha256sum '
                        f"{target} | cut -d ' ' -f1)\" = {expected_sha}"
                    ),
                    user="root",
                    cwd="/",
                )
                if result.return_code == 0:
                    return
            raise RuntimeError(
                "small file upload did not verify: " + str(target_path)
            )
        # AgentENV's file API can acknowledge a large upload without creating
        # it.
        # Chunk and verify before exposing the completed file to the agent.
        chunks = f"/tmp/acm-upload-{uuid.uuid4().hex}"
        result = await self.exec(
            f"mkdir -p {shlex.quote(chunks)}", user="root", cwd="/"
        )
        if result.return_code:
            raise RuntimeError("could not create upload staging directory")
        size = source.stat().st_size
        started = time.monotonic()
        self.logger.info(
            "AgentENV verified upload starting: %s bytes to %s",
            size,
            target_path,
        )
        chunk_size = 64 * 1024
        count = (size + chunk_size - 1) // chunk_size
        missing = list(range(count))
        # Read before awaiting upload so each chunk owns its exact source bytes.
        with source.open("rb") as f:  # noqa: ASYNC230
            for _ in range(8):
                semaphore = asyncio.Semaphore(8)

                async def put_chunk(
                    i: int, semaphore: asyncio.Semaphore = semaphore
                ) -> None:
                    """Upload one chunk under this retry's concurrency limit."""
                    async with semaphore:
                        # No await between seek/read: only eight chunks are held
                        # in memory. Bound I/O concurrency, not model/test
                        # budgets.
                        f.seek(i * chunk_size)
                        data = f.read(chunk_size)
                        encoded = base64.b64encode(data).decode("ascii")
                        remote = shlex.quote(f"{chunks}/{i:08d}")
                        # Keep decoding and assembly in the same exec namespace;
                        # SDK files.write acknowledgments need not be visible
                        # here.
                        result = await self.exec(
                            (
                                f"mkdir -p {shlex.quote(chunks)} && printf "
                                f"'%s' '{encoded}' | base64 -d > {remote}"
                            ),
                            user="root",
                            cwd="/",
                            timeout_sec=60,
                        )
                        if result.return_code:
                            raise RuntimeError(
                                "could not write upload chunk: "
                                + str(result.stderr)
                            )

                await asyncio.gather(*(put_chunk(i) for i in missing))
                check = await self.exec(
                    (
                        f'for f in {shlex.quote(chunks)}/*; do [ -f "$f" ] && '
                        f'stat -c "%n %s" "$f"; done'
                    ),
                    user="root",
                    cwd="/",
                    timeout_sec=60,
                )
                found = {}
                for line in (check.stdout or "").splitlines():
                    try:
                        name, length = line.rsplit(" ", 1)
                        found[int(Path(name).name)] = int(length)
                    except ValueError:
                        continue
                missing = [
                    i
                    for i in range(count)
                    if found.get(i) != min(chunk_size, size - i * chunk_size)
                ]
                if not missing:
                    break
            if missing:
                raise RuntimeError(
                    f"AgentENV chunk uploads missing: {len(missing)}"
                )
        cmd = (
            f"mkdir -p {parent} && cat {shlex.quote(chunks)}/* > {target} && "
            f'test "$(wc -c < {target})" -eq {size} && test "$(sha256sum '
            f"{target} | cut -d ' ' -f1)\" = {expected_sha} && rm -rf "
            f"{shlex.quote(chunks)}"
        )
        result = await self.exec(cmd, user="root", cwd="/", timeout_sec=120)
        if result.return_code:
            raise RuntimeError(
                "large file upload did not verify: " + str(result.stderr)
            )
        self.logger.info(
            "AgentENV verified upload finished: %s bytes in %.1fs",
            size,
            time.monotonic() - started,
        )

    async def upload_dir(self, source_dir, target_dir):
        # Batch file writes can also be silently incomplete; transfer one
        # verified tarball.
        """Upload a directory and verify the actual remote file inventory."""
        with tempfile.TemporaryDirectory(prefix="native-agentenv-") as tmp:
            archive = Path(tmp) / "payload.tar.gz"
            with tarfile.open(archive, "w:gz") as tar:
                tar.add(source_dir, arcname=".")
            remote = "/tmp/acm-dir-" + uuid.uuid4().hex + ".tar.gz"
            command = (
                f"mkdir -p {shlex.quote(str(target_dir))} && tar -xzf "
                f"{shlex.quote(remote)} -C {shlex.quote(str(target_dir))} && "
                f"rm -f {shlex.quote(remote)}"
            )
            for _ in range(4):
                await self.upload_file(archive, remote)
                result = await self.exec(
                    command, user="root", cwd="/", timeout_sec=120
                )
                if result.return_code == 0:
                    return
            raise RuntimeError("directory upload failed: " + str(result.stderr))
