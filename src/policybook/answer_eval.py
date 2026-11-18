"""`answer-eval` (run questions end to end) and `grade` (score a run with the official grader).

Each run gets its own folder:  results/raw/<run_id>/
  answers.jsonl   exactly what the grader reads
  trace.jsonl     per question: hits, tokens, cost, latency, raw model reply, errors
  run.json        settings + measured totals (tokens, cost, latency, errors, git commit)
  gold.jsonl      (grade) the gold rows for the questions in this run
  grade.json      (grade) the grader's full report; grade_summary.json just its summary
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from policybook import config
from policybook.data import load_corpus, load_questions, read_jsonl, write_jsonl
from policybook.llm import REASONING_EFFORTS, LLMClient
from policybook.pipeline import answer_one, require_access_check
from policybook.prices import price_for
from policybook.retrieval import REGISTRY


def _git_commit() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=config.REPO_ROOT, capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "src"], cwd=config.REPO_ROOT,
                               capture_output=True, text=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _resolve_runs(tokens: list[str]) -> list[str]:
    """Run ids, where "latest" means the newest answer-eval run and "latest:N" the newest N (oldest first).

    Newest is read from the UTC timestamp at the end of each run id, never from folder modification
    times: grading writes files into a run folder, which would make an older run look newest.
    """
    runs = sorted((d.name for d in config.RAW_DIR.glob("answers-*") if d.is_dir() and (d / "run.json").exists()),
                  key=lambda name: name.rsplit("-", 1)[-1])
    out: list[str] = []
    for t in tokens:
        if t == "latest" or t.startswith("latest:"):
            n = int(t.split(":", 1)[1]) if ":" in t else 1
            if n > len(runs):
                raise SystemExit(f"only {len(runs)} answer runs exist")
            out.extend(runs[-n:])
        else:
            out.append(t)
    return out


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(config.REPO_ROOT))
    except ValueError:
        return str(path)


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    return s[min(len(s) - 1, math.ceil(q * len(s)) - 1)]


def _stats(values: list[float]) -> dict:
    if not values:
        return {}
    return {"mean": round(sum(values) / len(values), 1), "p50": _pct(values, 0.5),
            "p95": _pct(values, 0.95), "max": max(values)}


def _retrieval_models(retriever) -> dict:
    from policybook.cli import _model_fingerprints  # imported here: cli imports this module

    return _model_fingerprints(retriever)


def cmd_answer_eval(args: argparse.Namespace) -> int:
    config.load_dotenv()
    model = args.model
    effort = None if args.reasoning == "omit" else args.reasoning
    if args.questions:
        split_path = Path(args.questions)
    else:
        split_path = config.dev_questions_path() if args.split == "dev" else config.heldout_questions_path()
    questions = load_questions(split_path)
    if args.ids:
        wanted = set(args.ids.split(","))
        questions = [q for q in questions if q.id in wanted]
    if args.limit:
        questions = questions[: args.limit]
    if not questions:
        print("no questions selected", file=sys.stderr)
        return 2

    corpus = load_corpus()
    retriever = REGISTRY[args.retriever](corpus)
    require_access_check(retriever)  # fail before any model call, not on the first question
    llm = LLMClient(model=model, reasoning_effort=effort, max_output_tokens=args.max_output_tokens,
                    rpm=args.rpm or None, temperature=args.temperature)

    tag = (f"-t{args.temperature:g}" if args.temperature is not None else "") + (f"-{args.tag}" if args.tag else "")
    run_id = (f"answers-{args.split}-{model}-{args.reasoning}-{args.retriever.replace('+', '-')}k{args.k}{tag}-"
              f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}")
    run_dir = config.RAW_DIR / run_id
    print(f"run {run_id}\n{len(questions)} questions, concurrency {args.concurrency}")

    started = time.perf_counter()
    results: list[tuple[dict, dict]] = [None] * len(questions)  # type: ignore[list-item]

    def work(i: int) -> None:
        results[i] = answer_one(questions[i], corpus, retriever, llm, k=args.k)
        done = sum(r is not None for r in results)
        if done % 10 == 0 or done == len(questions):
            print(f"  {done}/{len(questions)}", flush=True)

    try:
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            list(pool.map(work, range(len(questions))))
    except NotImplementedError as e:
        print(f"\nNot implemented yet: {e}", file=sys.stderr)
        return 2
    finally:
        llm.close()
    wall_s = time.perf_counter() - started

    answers = [a for a, _ in results]
    traces = [t for _, t in results]
    run_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(run_dir / "answers.jsonl", answers)
    write_jsonl(run_dir / "trace.jsonl", traces)

    ok = [t for t in traces if not t["error"]]
    p = price_for(model)
    total_in = sum(t["input_tokens"] for t in ok)
    total_out = sum(t["output_tokens"] for t in ok)
    total_cost = sum(t["cost_usd"] for t in ok)
    run = {
        "run_id": run_id,
        "kind": "answer_eval",
        "split": args.split,
        "n_questions": len(questions),
        "settings": {"model": model, "reasoning_effort": args.reasoning, "retriever": args.retriever,
                     "k": args.k, "max_output_tokens": args.max_output_tokens,
                     "concurrency": args.concurrency, "rpm": args.rpm,
                     "temperature": args.temperature, "tag": args.tag,
                     "questions_file": str(split_path), "corpus_dir": str(config.corpus_dir()),
                     "retrieval_models": _retrieval_models(retriever),
                     "rerank_candidates": getattr(retriever, "candidates", None),
                     "rerank_threads": getattr(getattr(retriever, "scorer", None), "threads", None),
                     "mix_tfidf_n": getattr(retriever, "tfidf_n", None)},
        "price": {"model": model, "input_per_m": p.input_per_m, "output_per_m": p.output_per_m,
                  "source": p.source, "retrieved": p.retrieved},
        "served_models": sorted({t["served_model"] for t in ok if t.get("served_model")}),
        "llm_skipped": sum(1 for t in traces if t.get("skipped_llm")),
        "git_commit": _git_commit(),
        "corpus_dir": str(config.corpus_dir()),
        "errors": len(traces) - len(ok),
        "truncated_replies": sum(t.get("finish_reason") == "length" for t in ok),
        "tokens": {"input_total": total_in, "output_total": total_out,
                   "reasoning_total": sum(t["reasoning_tokens"] for t in ok),
                   "input_per_q": _stats([t["input_tokens"] for t in ok]),
                   "output_per_q": _stats([t["output_tokens"] for t in ok]),
                   "reasoning_per_q": _stats([t["reasoning_tokens"] for t in ok])},
        "cost_usd": {"total": round(total_cost, 6),
                     "per_question": round(total_cost / len(ok), 6) if ok else None},
        "latency_ms": _stats([t["latency_ms"] for t in traces]),
        "wall_seconds": round(wall_s, 1),
        "status_counts": {s: sum(a["status"] == s for a in answers)
                          for s in ("answered", "not_in_corpus", "not_permitted", "error")},
    }
    (run_dir / "run.json").write_text(json.dumps(run, indent=2) + "\n")

    tok = run["tokens"]
    print(f"\nerrors {run['errors']}  truncated {run['truncated_replies']}  statuses {run['status_counts']}")
    print(f"tokens/q  in {tok['input_per_q'].get('mean')}  out {tok['output_per_q'].get('mean')}  "
          f"(reasoning {tok['reasoning_per_q'].get('mean')})   reference bar: in 1005 / out 743")
    print(f"latency p95 {run['latency_ms'].get('p95')} ms   cost ${run['cost_usd']['total']:.4f} total, "
          f"${run['cost_usd']['per_question'] or 0:.5f}/q")
    print(f"saved {_rel(run_dir)}")
    print(f"next: uv run policybook grade --judge --run {run_id}" + ("" if args.split == "dev" else "  (heldout has no gold)"))
    return 0


def _print_freshness(answers_path: Path, gold_rows: list[dict], corpus_dir: Path) -> None:
    """The reviewer's freshness rule: no superseded document cited as current. Only meaningful once some
    document in the corpus supersedes another; silent otherwise."""
    from policybook.freshness import superseded_cited_as_current, successors
    from policybook.schemas import Question

    corpus = load_corpus(corpus_dir)
    if not successors(corpus):
        return
    gold = {g["id"]: Question.model_validate(g) for g in gold_rows}
    bad = {a["id"]: superseded_cited_as_current(a, gold[a["id"]], corpus) for a in read_jsonl(answers_path)}
    bad = {k: v for k, v in bad.items() if v}
    print(f"{'superseded cited as current':<30}{len(bad):>10}   0")
    for qid, docs in bad.items():
        print(f"    {qid}: {', '.join(docs)}")


def cmd_grade(args: argparse.Namespace) -> int:
    config.load_dotenv()
    (run_id,) = _resolve_runs([args.run])
    run_dir = config.RAW_DIR / run_id
    print(f"grading {run_id}")
    answers_path = run_dir / "answers.jsonl"
    if not answers_path.exists():
        print(f"no answers at {answers_path}", file=sys.stderr)
        return 2
    ids = {a["id"] for a in read_jsonl(answers_path)}
    # Grade against the question file and corpus the run used (dev by default; the freshness pack has its own).
    settings = json.loads((run_dir / "run.json").read_text()).get("settings", {}) if (run_dir / "run.json").exists() else {}
    questions_file = Path(settings.get("questions_file") or config.dev_questions_path())
    corpus_dir = Path(settings.get("corpus_dir") or config.corpus_dir())
    gold_rows = [g for g in read_jsonl(questions_file) if g["id"] in ids]
    if len(gold_rows) != len(ids):
        print("some answer ids are not in the dev gold (grading needs dev answers)", file=sys.stderr)
        return 2
    gold_path = run_dir / "gold.jsonl"
    write_jsonl(gold_path, gold_rows)

    report = run_dir / ("grade.json" if args.judge else "grade_nojudge.json")
    cmd = [sys.executable, str(config.GRADER_PATH), "--pred", str(answers_path), "--gold", str(gold_path),
           "--corpus", str(corpus_dir / "manifest.jsonl"), "--report", str(report)]
    if args.judge:
        cmd += ["--judge-model", config.JUDGE_MODEL]
    else:
        cmd += ["--no-judge"]
    print("running:", " ".join(Path(c).name if c.startswith("/") else c for c in cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout[-2000:], proc.stderr[-2000:], file=sys.stderr)
        return proc.returncode
    summary = json.loads(proc.stdout)
    (report.with_name(report.stem + "_summary.json")).write_text(json.dumps(summary, indent=2) + "\n")

    bars = [("answer_accuracy", ">= 0.88"), ("citation_verbatim_rate", ">= 0.92"),
            ("citation_support_rate", ">= 0.82"), ("answered_rate_on_answerable", ">= 0.87 (coverage)"),
            ("ooc_refusal_rate", ">= 0.95"), ("fabricated_count", "0"),
            ("not_permitted_rate", ">= 0.87"), ("role_violations", "0 (else fail)"),
            ("schema_valid_rate", "1.0"), ("judge_calls", ""), ("judge_errors", "0")]
    print(f"\n{'metric':<30}{'value':>10}   bar")
    for key, bar in bars:
        v = summary.get(key)
        print(f"{key:<30}{'—' if v is None else v:>10}   {bar}")
    _print_freshness(answers_path, gold_rows, corpus_dir)
    for name, s in summary.get("slices", {}).items():
        print(f"{'slice ' + name + ' accuracy':<30}{'—' if s['answer_accuracy'] is None else s['answer_accuracy']:>10}"
              f"   >= 0.88   (n={s['n']})")
    if not args.judge:
        print("\n(no judge: accuracy and support show — ; run again with --judge)")
    print(f"saved {_rel(report)}")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    """One row per run: settings, grader metrics (judge run preferred), tokens, latency, cost."""
    cols = ["model", "effort", "k", "acc", "temporal", "contra", "verbatim", "support", "coverage",
            "ooc", "not_perm", "in/q", "out/q", "p95_s", "$/q", "err"]
    rows = []
    for run_id in _resolve_runs(args.runs):
        d = config.RAW_DIR / run_id
        run = json.loads((d / "run.json").read_text())
        g = {}
        for name in ("grade_summary.json", "grade_nojudge_summary.json"):
            if (d / name).exists():
                g = json.loads((d / name).read_text())
                break
        sl = g.get("slices", {})
        st = run["settings"]
        p95 = run["latency_ms"].get("p95")
        effort = st["reasoning_effort"] + (f"/t{st['temperature']:g}" if st.get("temperature") is not None else "")
        rows.append([st["model"].replace("-2026-03-17", "").replace("-2025-08-07", ""), effort,
                     st["k"], g.get("answer_accuracy"), sl.get("temporal", {}).get("answer_accuracy"),
                     sl.get("contradiction", {}).get("answer_accuracy"), g.get("citation_verbatim_rate"),
                     g.get("citation_support_rate"), g.get("answered_rate_on_answerable"),
                     g.get("ooc_refusal_rate"), g.get("not_permitted_rate"),
                     run["tokens"]["input_per_q"].get("mean"), run["tokens"]["output_per_q"].get("mean"),
                     round(p95 / 1000, 1) if p95 else None, run["cost_usd"]["per_question"], run["errors"]])
    fmt = lambda v: "—" if v is None else (f"{v:.3f}" if isinstance(v, float) and v < 1.5 else str(v))
    widths = [max(len(c), *(len(fmt(r[i])) for r in rows)) + 2 for i, c in enumerate(cols)]
    print("".join(c.rjust(w) for c, w in zip(cols, widths)))
    for r in rows:
        print("".join(fmt(v).rjust(w) for v, w in zip(r, widths)))
    print("bars: acc/temporal/contra >= 0.88, verbatim >= 0.92, support >= 0.82, coverage >= 0.87, "
          "ooc >= 0.95, not_perm >= 0.87, in/q <= 1005, out/q <= 743, p95 <= 10.8 s (at concurrency 12)")
    return 0


def add_commands(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("answer-eval", help="answer questions end to end with a model (costs API calls)")
    p.add_argument("--split", choices=["dev", "heldout"], default="dev")
    p.add_argument("--questions", default="", help="question file instead of a split (e.g. the freshness pack)")
    p.add_argument("--model", default=None, help="exact snapshot; default $LLM_MODEL")
    p.add_argument("--reasoning", choices=[*REASONING_EFFORTS, "omit"], default=None,
                   help="reasoning effort; 'omit' sends none (for non-reasoning models). Default $LLM_REASONING_EFFORT or none")
    p.add_argument("--retriever", choices=sorted(REGISTRY), default=config.SHIPPING_RETRIEVER)
    p.add_argument("--k", type=int, default=config.SHIPPING_K, help="passages sent to the model")
    p.add_argument("--limit", type=int, default=0, help="only the first N questions (smoke test)")
    p.add_argument("--ids", default="", help="comma-separated question ids")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--max-output-tokens", type=int, default=2000)
    p.add_argument("--temperature", type=float, default=None,
                   help="sampling temperature; default $LLM_TEMPERATURE or provider default (not sent)")
    p.add_argument("--rpm", type=float, default=None,
                   help="cap on requests per minute (match your account's limit). Default $LLM_RPM or no cap")
    p.add_argument("--tag", default="", help="short label added to the run id")
    p.set_defaults(func=_with_env_defaults(cmd_answer_eval))

    g = sub.add_parser("grade", help="score a run with the official grader")
    g.add_argument("--run", required=True, help='run id (folder under results/raw/), or "latest"')
    g.add_argument("--judge", action="store_true", help="also call the judge model (costs API calls)")
    g.set_defaults(func=cmd_grade)

    c = sub.add_parser("compare", help="side-by-side table of answer-eval runs")
    c.add_argument("runs", nargs="+", help='run ids; "latest:N" adds the newest N runs')
    c.set_defaults(func=cmd_compare)


def _with_env_defaults(fn):
    def wrapped(args: argparse.Namespace) -> int:
        import os

        config.load_dotenv()
        args.model = args.model or os.environ.get("LLM_MODEL")
        if not args.model:
            print("set --model or LLM_MODEL in .env", file=sys.stderr)
            return 2
        args.reasoning = args.reasoning or os.environ.get("LLM_REASONING_EFFORT") or "none"
        if args.temperature is None and os.environ.get("LLM_TEMPERATURE"):
            args.temperature = float(os.environ["LLM_TEMPERATURE"])
        if args.rpm is None and os.environ.get("LLM_RPM"):
            args.rpm = float(os.environ["LLM_RPM"])
        return fn(args)

    return wrapped
