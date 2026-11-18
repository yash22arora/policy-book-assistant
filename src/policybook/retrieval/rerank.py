"""Reranking wrapper: any retriever finds candidates, a cross-encoder reorders them.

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

import os
from datetime import date

from policybook.data import Corpus
from policybook.retrieval.base import Retriever
from policybook.retrieval.models import CrossEncoder
from policybook.schemas import Hit


class RerankRetriever(Retriever):
    def __init__(self, corpus: Corpus, base: Retriever, scorer: CrossEncoder | None = None,
                 candidates: int | None = None) -> None:
        super().__init__(corpus)
        self.base = base
        self.scorer = scorer or CrossEncoder()
        # How many of the base retriever's hits the cross-encoder re-scores. Latency grows with it.
        self.candidates = candidates or int(os.environ.get("RERANK_CANDIDATES") or 20)
        self.name = f"{base.name}+rerank"

    def search(self, query: str, k: int, role: str, as_of: date | None = None,
               exclude_docs: set[str] | None = None) -> list[Hit]:
        # Get candidate hits from the base retriever
        candidate_hits = (self.base.search(query, self.candidates, role, as_of, exclude_docs=exclude_docs)
                          if exclude_docs else self.base.search(query, self.candidates, role, as_of))

        # Score the candidates using the cross-encoder
        candidate_texts = [
            self.corpus.by_id[hit.passage_id].text for hit in candidate_hits]
        scores = self.scorer.score(query, candidate_texts)

        # Sort candidates by score (high first) and keep top k
        sorted_indices = sorted(range(len(scores)), key=lambda i: -scores[i])
        top_hits = [candidate_hits[i] for i in sorted_indices[:k]]

        # Update ranks and scores
        for rank, hit in enumerate(top_hits, start=1):
            hit.rank = rank
            hit.score = float(scores[sorted_indices[rank - 1]])

        return top_hits

    def search_with_access(self, query: str, k: int, role: str, as_of: date | None = None,
                           exclude_docs: set[str] | None = None):
        """The cross-encoder only reorders visible candidates, so the access check is the base retriever's."""
        _, access = self.base.search_with_access(query, k=1, role=role, as_of=as_of, exclude_docs=exclude_docs)
        return self.search(query, k, role, as_of, exclude_docs), access

    def has_scores(self) -> bool:  # true when the base can run the access check (tfidf, bm25), false for hybrid
        return self.base.has_scores()
