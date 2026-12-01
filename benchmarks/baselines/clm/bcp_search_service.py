"""Host-side BrowseComp-Plus search service for the CLM sandbox.

The CLM harness runs the model in a Harbor docker sandbox with a single
bash tool,
so the corpus tools must be shell commands. They call this service, which
wraps the exact tool implementations the Self-Context evaluation uses
(self_context.engine.env_bcp): same retriever (BCP_RETRIEVER=bm25|dense),
same snippet length, top-k cap, document window and page cap. Every arm in
the comparison therefore sees byte-identical tool output for the same call.
BCP_RETRIEVER=bm25 PYTHONPATH=../tree-flow/src python bcp_search_service.py
--port 8490
"""

import argparse

from fastapi import FastAPI, Request
from fastapi.responses import PlainTextResponse

from self_context.engine import env_bcp

app = FastAPI()
_ENV = None


def _env() -> env_bcp.BCPEnv:
    global _ENV
    if _ENV is None:
        _ENV = env_bcp.BCPEnv({"task_id": "clm", "question": "", "answer": ""})
    return _ENV


@app.post("/search")
async def search(req: Request) -> PlainTextResponse:
    """Return canonical corpus search output without changing snippet limits."""
    args = await req.json()
    # Native adapter binds the canonical private tool contract unchanged.
    # pylint: disable-next=protected-access
    return PlainTextResponse(_env()._search(args))


@app.post("/get_document")
async def get_document(req: Request) -> PlainTextResponse:
    """Read a document through the canonical page-window implementation."""
    args = await req.json()
    # Native adapter binds the canonical private tool contract unchanged.
    # pylint: disable-next=protected-access
    return PlainTextResponse(_env()._get_document(args))


@app.on_event("startup")
def _load() -> None:
    # Each worker process loads the index itself (BM25 search is CPU-bound
    # Python: one
    # process serialises every sandbox's call -- 500 concurrent trials timed out
    # at 120 s).
    env_bcp.prewarm()


@app.get("/health")
async def health() -> PlainTextResponse:
    """Report the configured retriever without issuing a corpus query."""
    return PlainTextResponse(f"ok retriever={env_bcp.RETRIEVER}")


if __name__ == "__main__":
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8490)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    if a.workers > 1:
        uvicorn.run(
            "bcp_search_service:app",
            host="0.0.0.0",
            port=a.port,
            log_level="warning",
            workers=a.workers,
        )
    else:
        uvicorn.run(app, host="0.0.0.0", port=a.port, log_level="warning")
