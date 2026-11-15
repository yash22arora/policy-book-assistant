"""Reranking wrapper: any retriever finds candidates, a cross-encoder reorders them.  >>> YOURS (step 4) <<<

Why: all 9 TF-IDF misses had the right document but the wrong section on top. A cross-encoder reads
the query and each passage together, so it can tell sibling sections apart where similarity can't.
It's too slow for the whole corpus, so it only re-scores the base retriever's top `candidates`.

The model plumbing is done (policybook.retrieval.models.CrossEncoder.score(query, texts) -> floats).

Hints:
- base.search(query, self.candidates, role, as_of) gives visible candidates (role filter already done).
- Score their texts, sort by score (high first), keep k, and re-number ranks 1..k.
- Measure latency: retrieval-eval prints search ms. The p95 bar is 10.8 s end to end, so a few hundred
  ms is fine, seconds is not.

Done when `uv run pytest tests/test_dense_hybrid_rerank.py -k rerank` passes, then:
  uv run policybook retrieval-eval --retriever hybrid+rerank --watch misses
"""

from __future__ import annotations

from datetime import date

from policybook.data import Corpus
from policybook.retrieval.base import Retriever
from policybook.retrieval.models import CrossEncoder
from policybook.schemas import Hit


class RerankRetriever(Retriever):
    def __init__(self, corpus: Corpus, base: Retriever, scorer: CrossEncoder | None = None, candidates: int = 20) -> None:
        super().__init__(corpus)
        self.base = base
        self.scorer = scorer or CrossEncoder()
        self.candidates = candidates
        self.name = f"{base.name}+rerank"

    def search(self, query: str, k: int, role: str, as_of: date | None = None) -> list[Hit]:
        raise NotImplementedError("RerankRetriever.search")
