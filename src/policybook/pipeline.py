"""One question in, one graded answer out: retrieve -> prompt -> model -> parse.

Also records a trace per question (hits, tokens, cost, latency, raw reply) so every answer can be
explained later, which is what the reviewer's technical conversation asks for.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any, Callable

from policybook import generate
from policybook.access import is_not_permitted
from policybook.freshness import excluded_docs
from policybook.data import Corpus
from policybook.llm import LLMClient, LLMError
from policybook.retrieval.base import Retriever
from policybook.schemas import Question


@dataclass
class Generator:
    """The three generation hooks. answer_one uses policybook.generate unless given others."""

    build_messages: Callable
    answer_schema: Callable
    parse_reply: Callable

    @classmethod
    def default(cls) -> "Generator":
        # Looked up at call time, so edits to generate.py (and test fakes) are always picked up.
        return cls(generate.build_messages, generate.answer_schema, generate.parse_reply)


class NoAccessCheck(RuntimeError):
    """The retriever can't tell whether a question needs documents above the requester's role."""


def require_access_check(retriever: Retriever) -> None:
    """Refuse to answer with a retriever that has no per-passage scores (hybrid, the cross-encoder rerankers).

    Without scores there is no access check: a role-blocked question would reach the model with only the
    visible passages and come back as "not in corpus" or as a guess, never as "not permitted". Ranking-only
    work (retrieval-eval) still runs them; answering doesn't.
    """
    if not retriever.has_scores():
        raise NoAccessCheck(f"retriever '{retriever.name}' has no access check, so it can't answer questions; "
                            "use one with per-passage scores (tfidf, bm25, dense, tfidf+dense, colbert, tfidf+colbert)")


def answer_one(
    question: Question,
    corpus: Corpus,
    retriever: Retriever,
    llm: LLMClient,
    k: int,
    gen: Generator | None = None,
) -> tuple[dict, dict]:
    """Return (answer_row, trace_row). answer_row is exactly what the grader reads."""
    gen = gen or Generator.default()
    t0 = time.perf_counter()
    excluded = excluded_docs(question, corpus)  # versions not in force for this question (freshness)
    require_access_check(retriever)
    hits, access = retriever.search_with_access(question.question, k=k, role=question.role,
                                                as_of=question.as_of, exclude_docs=excluded)
    passages = [corpus.by_id[h.passage_id] for h in hits]

    trace: dict[str, Any] = {
        "id": question.id,
        "role": question.role,
        "as_of": str(question.as_of) if question.as_of else None,
        "hits": [h.model_dump() for h in hits],  # visible passages only
        "access": asdict(access),  # numbers only, never blocked ids or text
        "excluded_docs": len(excluded),  # a count: the ids could include documents above the role
        "error": None,
    }

    if is_not_permitted(access):
        # Refuse without calling the model: nothing to send it, and no tokens or latency spent.
        pred = generate.refuse_not_permitted(question)
        pred.cost_usd = 0.0
        pred.latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        trace.update({"served_model": None, "input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0,
                      "cost_usd": 0.0, "llm_latency_ms": 0.0, "latency_ms": pred.latency_ms, "attempts": 0,
                      "finish_reason": None, "raw_reply": None, "skipped_llm": "not_permitted"})
        return pred.model_dump(mode="json"), trace
    try:
        built = gen.build_messages(question, passages, corpus)
        # build_messages returns (messages, label_map); a plain message list means labels = passage ids.
        messages, label_map = built if isinstance(built, tuple) else (built, {p.passage_id: p for p in passages})
        trace["labels"] = {label: p.passage_id for label, p in label_map.items()}
        result = llm.complete(messages, response_schema=gen.answer_schema(list(label_map)))
    except LLMError as e:
        # A failed call is recorded as a failure, never disguised as a refusal: the status below is
        # invalid on purpose, so the grader counts it against us.
        trace["error"] = f"llm: {e}"
        row = {"id": question.id, "role": question.role, "status": "error", "answer": "", "citations": []}
        trace["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return row, trace

    pred = gen.parse_reply(result.content, question, label_map, corpus)
    pred.cost_usd = round(result.cost_usd, 6)
    pred.latency_ms = round((time.perf_counter() - t0) * 1000, 1)

    trace.update(
        {
            "served_model": result.model,
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "reasoning_tokens": result.reasoning_tokens,
            "cost_usd": pred.cost_usd,
            "llm_latency_ms": round(result.latency_ms, 1),
            "latency_ms": pred.latency_ms,
            "attempts": result.attempts,
            "finish_reason": result.finish_reason,
            "raw_reply": result.content,
        }
    )
    return pred.model_dump(mode="json"), trace
