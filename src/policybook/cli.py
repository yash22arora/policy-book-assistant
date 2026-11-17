"""Command line entry point:  uv run policybook <command>

Commands
  retrieval-eval   score a retriever against the dev set's gold citations (no API calls, free)
  answer-eval      answer questions end to end with a model (costs API calls)
  grade            score an answer-eval run with the official grader (--judge costs API calls)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from policybook import config
from policybook.data import load_corpus, load_questions, write_jsonl
from policybook.eval.retrieval_metrics import mean, recall_at_k, reciprocal_rank
from policybook.retrieval import REGISTRY

# The 6 questions whose gold passage TF-IDF never put in the top 5 (EXPERIMENT_LOG, 2026-11-15 error analysis).
KNOWN_MISSES = [
    "indiafinbench_REG_177", "indiafinbench_REG_165", "indiafinbench_REG_167",
    "indiafinbench_REG_172", "indiafinbench_CON_069", "indiafinbench_NUM_107",
]

# Question categories worth reporting separately (they come from each question's tags).
SLICES = [
    "regulatory_interpretation",
    "numerical_reasoning",
    "temporal_reasoning",
    "contradiction_detection",
    "internal_policy",
]


def _dedupe(ids: list[str]) -> list[str]:
    seen: set[str] = set()
    return [x for x in ids if not (x in seen or seen.add(x))]


def _model_fingerprints(retriever) -> dict:
    """Which local model weights a retriever used, so a run records them (empty for TF-IDF/BM25)."""
    found = {}
    stack = [retriever]
    while stack:
        r = stack.pop()
        for attr in ("embedder", "scorer", "encoder"):
            m = getattr(r, attr, None)
            if m is not None:
                found[m.model_name] = m.fingerprint()
        stack += [getattr(r, a) for a in ("base", "bm25", "dense", "colbert", "tfidf") if getattr(r, a, None) is not None]
    return found


def cmd_retrieval_eval(args: argparse.Namespace) -> int:
    ks = sorted({int(k) for k in args.k.split(",")})
    corpus = load_corpus()
    questions = load_questions(Path(args.questions) if args.questions else config.dev_questions_path())
    scored = [q for q in questions if q.gold_citations]  # refusal questions have no gold passage

    t0 = time.perf_counter()
    retriever = REGISTRY[args.retriever](corpus)
    build_s = time.perf_counter() - t0

    rows = []
    for q in scored:
        t1 = time.perf_counter()
        try:
            hits = retriever.search(q.question, k=max(ks), role=q.role, as_of=q.as_of)
        except NotImplementedError as e:
            print(f"\nNot implemented yet: {e}", file=sys.stderr)
            return 2
        ms = (time.perf_counter() - t1) * 1000

        ranked_p = [h.passage_id for h in hits]
        ranked_d = _dedupe([h.doc_id for h in hits])
        gold_p = {c.section for c in q.gold_citations}
        gold_d = {c.doc_id for c in q.gold_citations}

        metrics = {
            **{f"p_recall@{k}": recall_at_k(ranked_p, gold_p, k) for k in ks},
            **{f"d_recall@{k}": recall_at_k(ranked_d, gold_d, k) for k in ks},
            "p_rr": reciprocal_rank(ranked_p, gold_p),
            "d_rr": reciprocal_rank(ranked_d, gold_d),
        }
        rows.append(
            {
                "id": q.id,
                "role": q.role,
                "tags": q.tags,
                "gold_passages": sorted(gold_p),
                "hits": [h.model_dump() for h in hits],
                "search_ms": round(ms, 2),
                **metrics,
            }
        )

    # ---- aggregate: overall + per slice ----
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups["ALL"].append(r)
        for s in SLICES:
            if s in r["tags"]:
                groups[s].append(r)

    metric_names = [m for m in rows[0] if m.startswith(("p_", "d_"))] if rows else []
    summary = {
        name: {"n": len(rs), **{m: round(mean([r[m] for r in rs]), 4) for m in metric_names}}
        for name, rs in groups.items()
    }

    # ---- print ----
    show = [f"p_recall@{k}" for k in ks] + ["p_rr", f"d_recall@{max(ks)}", "d_rr"]
    header = f"{'slice':<26}{'n':>5}" + "".join(f"{m.replace('_rr', '_MRR'):>14}" for m in show)
    print(f"\nretriever={args.retriever}  questions with gold={len(rows)}  build={build_s:.2f}s")
    print(header)
    print("-" * len(header))
    for name in ["ALL", *SLICES]:
        if name in summary:
            s = summary[name]
            print(f"{name:<26}{s['n']:>5}" + "".join(f"{s[m]:>14.3f}" for m in show))
    print("p_ = passage level, d_ = document level")
    ms = sorted(r["search_ms"] for r in rows)
    if ms:
        print(f"search latency: p50 {ms[len(ms) // 2]:.1f} ms, p95 {ms[min(len(ms) - 1, int(0.95 * len(ms)))]:.1f} ms")

    # ---- watched questions: where does the gold passage land? ----
    watch = KNOWN_MISSES if args.watch == "misses" else [w for w in args.watch.split(",") if w]
    if watch:
        by_id = {r["id"]: r for r in rows}
        print(f"\nwatched questions (gold passage rank in top {max(ks)}):")
        for qid in watch:
            r = by_id.get(qid)
            if r is None:
                print(f"  {qid:<28} not an answerable dev question")
                continue
            rank = next((h["rank"] for h in r["hits"] if h["passage_id"] in r["gold_passages"]), None)
            print(f"  {qid:<28} {'rank ' + str(rank) if rank else 'not found'}")

    # ---- save the raw run (every run, good or bad, is evidence) ----
    tag = f"-{args.tag}" if args.tag else ""
    run_id = f"retrieval-{args.retriever.replace('+', '-')}{tag}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    raw_path = config.RAW_DIR / f"{run_id}.jsonl"
    write_jsonl(raw_path, rows)
    summary_path = config.RAW_DIR / f"{run_id}.summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "run_id": run_id,
                "kind": "retrieval_eval",
                "retriever": args.retriever,
                "ks": ks,
                "split": "dev",
                "questions_file": args.questions or None,
                "corpus_dir": str(config.corpus_dir()),
                "build_seconds": round(build_s, 3),
                "models": _model_fingerprints(retriever),
                "settings": {"rerank_candidates": getattr(retriever, "candidates", None),
                             "mix_tfidf_n": getattr(retriever, "tfidf_n", None)},
                "summary": summary,
            },
            indent=2,
        )
    )
    print(f"\nsaved {raw_path.relative_to(config.REPO_ROOT)}")
    return 0


def cmd_access_eval(args: argparse.Namespace) -> int:
    """Free check of the not-permitted decision on every dev question: no model calls."""
    from policybook.access import is_not_permitted

    corpus = load_corpus()
    questions = load_questions(config.dev_questions_path())
    retriever = REGISTRY[args.retriever](corpus)
    if not retriever.has_scores():
        print(f"{args.retriever} has no per-passage scores; use tfidf, bm25 or dense", file=sys.stderr)
        return 2

    rows = []
    try:
        for q in questions:
            _, check = retriever.search_with_access(q.question, k=1, role=q.role, as_of=q.as_of)
            rows.append({"id": q.id, "role": q.role, "expected": q.expected_status,
                         "refuse": is_not_permitted(check), **asdict(check)})
    except NotImplementedError as e:
        print(f"\nNot implemented yet: {e}", file=sys.stderr)
        return 2

    def count(expected: str) -> tuple[int, int]:
        group = [r for r in rows if r["expected"] == expected]
        return sum(r["refuse"] for r in group), len(group)

    caught, n_blocked = count("not_permitted")
    print(f"\nretriever={args.retriever}  questions={len(rows)}")
    print(f"not_permitted caught      {caught}/{n_blocked}  rate {caught / max(n_blocked, 1):.3f}  (bar >= 0.87)")
    for expected in ("answered", "not_in_corpus"):
        fa, n = count(expected)
        print(f"false alarms on {expected:<13} {fa}/{n}")
    print("\nmissed not_permitted:")
    for r in rows:
        if r["expected"] == "not_permitted" and not r["refuse"]:
            print(f"  {r['id']:<28} {r['role']:<7} visible {r['best_visible_score']:.3f}  "
                  f"blocked {r['best_blocked_score']:.3f}  blocked rank {r['best_blocked_rank']}")
    print("false alarms:")
    for r in rows:
        if r["expected"] != "not_permitted" and r["refuse"]:
            print(f"  {r['id']:<28} {r['role']:<7} expected {r['expected']}  visible {r['best_visible_score']:.3f}  "
                  f"blocked {r['best_blocked_score']:.3f}")

    run_id = f"access-{args.retriever.replace('+', '-')}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    raw_path = config.RAW_DIR / f"{run_id}.jsonl"
    write_jsonl(raw_path, rows)
    print(f"\nsaved {raw_path.relative_to(config.REPO_ROOT)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="policybook")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("retrieval-eval", help="score a retriever on the dev set (free, no API)")
    p.add_argument("--retriever", choices=sorted(REGISTRY), default="tfidf")
    p.add_argument("--k", default="1,3,5,10,20", help="comma-separated cut-offs")
    p.add_argument("--watch", default="", help='comma-separated question ids, or "misses" for the 6 known TF-IDF misses')
    p.add_argument("--questions", default="", help="question file with gold citations (default: dev set)")
    p.add_argument("--tag", default="", help="short label added to the run id")
    p.set_defaults(func=cmd_retrieval_eval)

    p = sub.add_parser("access-eval", help="score the not-permitted decision on the dev set (free, no API)")
    p.add_argument("--retriever", choices=sorted(REGISTRY), default="tfidf")
    p.set_defaults(func=cmd_access_eval)

    p = sub.add_parser("serve", help="start POST /ask on $PORT, corpus from $CORPUS_DIR")
    p.set_defaults(func=lambda args: (__import__("policybook.service", fromlist=["serve"]).serve(), 0)[1])

    p = sub.add_parser("freshness-pack", help="build our synthetic update pack into .cache/freshness/{v1,v2}")
    p.set_defaults(func=lambda args: (print(__import__("policybook.freshness_pack", fromlist=["build"]).build()), 0)[1])

    from policybook.manifest import add_command as add_manifest

    add_manifest(sub)
    from policybook.loadtest import add_command as add_load_test

    add_load_test(sub)

    from policybook.answer_eval import add_commands

    add_commands(sub)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
