"""The `POST /ask` service the reviewer runs.

Contract (references/OP-05/freshness_contract.md):
- `POST /ask` on the port in `$PORT`. Input `{id, question, role, as_of}`, output `{id, status, answer,
  citations: [{doc_id, section, quote}]}`.
- `GET /healthz` returns HTTP 200 only once the index is ready.
- The corpus is read from `CORPUS_DIR` when the service starts. For the freshness run they stop the service,
  swap that directory and start it again; a stale index must never answer from removed text. (Passage and
  embedding caches are keyed by the exact passage text, so changed passages are re-embedded.)
- `role` comes from the trusted runner. Nothing inside the question text can change it.

The plumbing is done: `build_state()` loads the corpus, builds the shipping retriever (that's the slow part:
embeddings) and the model client once at startup; `create_app()` wires the routes and runs your functions.
FastAPI runs plain `def` routes in a thread pool, so 12 concurrent requests share one State.

Done when `uv run pytest tests/test_service.py` passes, then:
  PORT=8000 uv run policybook serve
  curl -s localhost:8000/healthz
  curl -s localhost:8000/ask -H 'content-type: application/json' \\
       -d '{"id":"t1","question":"What is the minimum net worth of a credit rating agency?","role":"public","as_of":"2026-01-01"}'
"""

from __future__ import annotations

import json
import os
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Callable

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from policybook import config
from policybook.data import Corpus, load_corpus
from policybook.llm import LLMClient
from policybook.pipeline import answer_one, require_access_check
from policybook.retrieval import REGISTRY
from policybook.retrieval.base import Retriever
from policybook.schemas import Citation, Question, Role, Status


class AskRequest(BaseModel):
    id: str
    question: str
    role: Role  # anything other than public / ops / legal is rejected with HTTP 422 before ask() runs
    as_of: date | None = None


class AskResponse(BaseModel):
    id: str
    status: Status
    answer: str
    citations: list[Citation]


@dataclass
class State:
    corpus: Corpus
    retriever: Retriever
    llm: Any  # LLMClient, or a fake in tests
    k: int
    # time to load the corpus and build the index, reported separately from answer time
    index_seconds: float
    ready: bool = False
    # SERVICE_TRACE_PATH: one JSON line per request (tokens, cost, latency)
    trace_path: Path | None = None
    _trace_lock: threading.Lock = field(default_factory=threading.Lock)


def build_state() -> State:
    """Everything slow happens here, once. Reads CORPUS_DIR and the LLM_* settings from the environment."""
    config.load_dotenv()  # .env fills in anything the environment doesn't set (real env vars win)
    t0 = time.perf_counter()
    corpus = load_corpus()
    retriever = REGISTRY[config.SHIPPING_RETRIEVER](corpus)
    require_access_check(retriever)  # never serve without the role check
    index_seconds = time.perf_counter() - t0
    model = os.environ.get("LLM_MODEL")
    if not model:
        raise RuntimeError("LLM_MODEL is not set")
    # A live service shouldn't hold a request for minutes on a dead upstream: shorter timeout and fewer retries
    # than the batch evals use (which wait out rate limits). Both overridable.
    llm = LLMClient(model=model, reasoning_effort=os.environ.get("LLM_REASONING_EFFORT") or None,
                    temperature=float(os.environ["LLM_TEMPERATURE"]) if os.environ.get("LLM_TEMPERATURE") else None,
                    timeout_s=float(os.environ.get("SERVICE_LLM_TIMEOUT_S") or 20),
                    max_attempts=int(os.environ.get("SERVICE_LLM_MAX_ATTEMPTS") or 3))
    trace = os.environ.get("SERVICE_TRACE_PATH")
    return State(corpus=corpus, retriever=retriever, llm=llm, k=config.SHIPPING_K,
                 index_seconds=round(index_seconds, 2), trace_path=Path(trace) if trace else None)


# ---------------------------------------------------------------------------------------------------------
# Yours to write
# ---------------------------------------------------------------------------------------------------------


def healthz(state: State | None) -> tuple[int, dict]:
    """(HTTP status, body). 200 only when the index is ready; 503 before that (including state=None).

    Put something useful in the body too, e.g. how many passages are indexed and `index_seconds`: the
    contract asks for indexing time to be reported separately from answer time.
    """
    if state is None or not state.ready:
        return 503, {"status": "index not ready"}
    return 200, {"status": "ok", "passages": len(state.corpus.passages), "index_seconds": state.index_seconds}


def ask(req: AskRequest, state: State) -> tuple[AskResponse, dict]:
    """Answer one request. Returns (response, trace); the trace is written to SERVICE_TRACE_PATH if set.

    Hints:
    - `answer_one(question, corpus, retriever, llm, k)` already does retrieve -> access check -> prompt ->
      model -> parse, and returns (answer_row, trace). You need a `Question` from the request first.
    - `answer_row` has extra keys the contract doesn't ask for (role, note, cost_usd, latency_ms).
      `AskResponse` keeps exactly the four fields the reviewer reads.
    - When the model call fails, `answer_row["status"]` is "error", which isn't a valid status. Decide what
      the caller should see. Turning it into a refusal would hide an outage behind a "no such rule" (or "not
      permitted") claim; the tests expect HTTP 502 so the runner records a failure. Raise
      `fastapi.HTTPException`.
    """
    question = Question(id=req.id, question=req.question,
                        role=req.role, as_of=req.as_of)
    answer_row, trace = answer_one(
        question, state.corpus, state.retriever, state.llm, state.k)
    if answer_row["status"] == "error":
        _write_trace(state, trace)  # failed requests stay in the trace file, so the load test counts them
        raise HTTPException(status_code=502, detail="model call failed")
    response = AskResponse(id=answer_row["id"], status=answer_row["status"],
                           answer=answer_row["answer"], citations=answer_row["citations"])
    return response, trace


# ---------------------------------------------------------------------------------------------------------
# Wiring (done)
# ---------------------------------------------------------------------------------------------------------


def _write_trace(state: State, trace: dict) -> None:
    if state.trace_path is None:
        return
    with state._trace_lock:
        state.trace_path.parent.mkdir(parents=True, exist_ok=True)
        with state.trace_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(trace, ensure_ascii=False) + "\n")


def create_app(state_factory: Callable[[], State] = build_state) -> FastAPI:
    holder: dict[str, State | None] = {"state": None}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state = state_factory()
        state.ready = True
        holder["state"] = state
        yield
        close = getattr(state.llm, "close", None)
        if close:
            close()

    app = FastAPI(title="policybook", lifespan=lifespan)

    @app.get("/healthz")
    def _healthz():
        code, body = healthz(holder["state"])
        return JSONResponse(status_code=code, content=body)

    @app.post("/ask", response_model=AskResponse)
    def _ask(req: AskRequest):
        state = holder["state"]
        if state is None or not state.ready:
            raise HTTPException(status_code=503, detail="index not ready")
        response, trace = ask(req, state)
        _write_trace(state, trace)
        return response

    return app


def serve() -> None:
    import uvicorn

    uvicorn.run(create_app(), host="0.0.0.0", port=int(
        os.environ.get("PORT", "8000")), log_level="info")
