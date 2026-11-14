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
from datetime import datetime, timezone

from policybook import config
from policybook.data import load_corpus, load_questions, write_jsonl
from policybook.eval.retrieval_metrics import mean, recall_at_k, reciprocal_rank
from policybook.retrieval import REGISTRY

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


def cmd_retrieval_eval(args: argparse.Namespace) -> int:
    ks = sorted({int(k) for k in args.k.split(",")})
    corpus = load_corpus()
    questions = load_questions(config.dev_questions_path())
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

    # ---- save the raw run (every run, good or bad, is evidence) ----
    run_id = f"retrieval-{args.retriever}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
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
                "corpus_dir": str(config.corpus_dir()),
                "build_seconds": round(build_s, 3),
                "summary": summary,
            },
            indent=2,
        )
    )
    print(f"\nsaved {raw_path.relative_to(config.REPO_ROOT)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="policybook")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("retrieval-eval", help="score a retriever on the dev set (free, no API)")
    p.add_argument("--retriever", choices=sorted(REGISTRY), default="tfidf")
    p.add_argument("--k", default="1,3,5,10,20", help="comma-separated cut-offs")
    p.set_defaults(func=cmd_retrieval_eval)

    from policybook.answer_eval import add_commands

    add_commands(sub)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
