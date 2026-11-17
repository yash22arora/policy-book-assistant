"""Send questions to a running service at a fixed concurrency and measure what the reviewer measures.

    PORT=8000 SERVICE_TRACE_PATH=results/raw/<run>/service_trace.jsonl uv run policybook serve   # terminal 1
    uv run policybook load-test --split heldout --concurrency 12 --url http://localhost:8000      # terminal 2

Writes results/raw/loadtest-<split>-<timestamp>/: answers.jsonl (exactly what the service returned, in the
grader's format), requests.jsonl (per-request latency and HTTP status) and summary.json (p50/p95 latency,
errors, wall time). Tokens and cost per question come from the service's own trace file, if it was started
with SERVICE_TRACE_PATH pointing into the same folder.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import httpx

from policybook import config
from policybook.data import load_questions, read_jsonl, write_jsonl


def _pct(values: list[float], p: float) -> float | None:
    if not values:
        return None
    v = sorted(values)
    return round(v[min(len(v) - 1, int(round(p * (len(v) - 1))))], 1)


def run(questions, url: str, concurrency: int, timeout_s: float = 120.0):
    client = httpx.Client(base_url=url, timeout=timeout_s)
    for _ in range(60):  # wait for the index
        try:
            if client.get("/healthz").status_code == 200:
                break
        except httpx.TransportError:
            pass
        time.sleep(1)
    else:
        raise RuntimeError(f"{url}/healthz never returned 200")

    def ask(q):
        body = {"id": q.id, "question": q.question, "role": q.role, "as_of": str(q.as_of) if q.as_of else None}
        t0 = time.perf_counter()
        try:
            r = client.post("/ask", json=body)
            status, answer = r.status_code, (r.json() if r.status_code == 200 else None)
        except httpx.HTTPError as e:
            status, answer = f"transport: {type(e).__name__}", None
        return {"id": q.id, "http_status": status, "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}, answer

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(ask, questions))
    wall = time.perf_counter() - started
    client.close()
    return results, wall


def cmd_load_test(args: argparse.Namespace) -> int:
    path = Path(args.questions) if args.questions else (
        config.dev_questions_path() if args.split == "dev" else config.heldout_questions_path())
    questions = load_questions(path)
    if args.limit:
        questions = questions[: args.limit]
    run_dir = Path(args.out) if args.out else config.RAW_DIR / (
        f"loadtest-{args.split}-c{args.concurrency}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}")
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(questions)} questions -> {args.url} at concurrency {args.concurrency}")

    results, wall = run(questions, args.url, args.concurrency)
    requests = [r for r, _ in results]
    answers = [a for _, a in results if a is not None]
    write_jsonl(run_dir / "requests.jsonl", requests)
    write_jsonl(run_dir / "answers.jsonl", answers)  # failed requests are absent: the grader counts them missing

    ok = [r["latency_ms"] for r in requests if r["http_status"] == 200]
    summary = {
        "questions_file": str(path), "url": args.url, "concurrency": args.concurrency, "n": len(requests),
        "ok": len(ok), "errors": len(requests) - len(ok),
        "latency_ms": {"p50": _pct([r["latency_ms"] for r in requests], 0.5),
                       "p95": _pct([r["latency_ms"] for r in requests], 0.95),
                       "max": _pct([r["latency_ms"] for r in requests], 1.0)},
        "wall_seconds": round(wall, 1),
    }
    trace = run_dir / "service_trace.jsonl"
    if trace.exists():  # the service wrote it (SERVICE_TRACE_PATH): add measured tokens and cost
        rows = [t for t in read_jsonl(trace) if t["id"] in {r["id"] for r in requests}]
        n = max(len(requests), 1)
        summary["tokens"] = {"input_per_q": round(sum(t.get("input_tokens") or 0 for t in rows) / n, 1),
                             "output_per_q": round(sum(t.get("output_tokens") or 0 for t in rows) / n, 1),
                             "model_calls": sum(1 for t in rows if t.get("input_tokens"))}
        summary["cost_usd"] = round(sum(t.get("cost_usd") or 0 for t in rows), 6)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"saved {run_dir}")
    return 0 if summary["errors"] == 0 else 1


def add_command(sub) -> None:
    p = sub.add_parser("load-test", help="send questions to a running service at a fixed concurrency")
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--split", choices=["dev", "heldout"], default="heldout")
    p.add_argument("--questions", default="", help="question file instead of a split")
    p.add_argument("--concurrency", type=int, default=12)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out", default="", help="run folder (default results/raw/loadtest-...)")
    p.set_defaults(func=cmd_load_test)
