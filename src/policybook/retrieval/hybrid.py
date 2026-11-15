"""Hybrid retriever: BM25 + dense, merged with Reciprocal Rank Fusion.  >>> YOURS TO WRITE (step 3) <<<

Why: BM25 nails exact terms ("Regulation 16(a)", "CRA"), dense gets meaning. Their scores live on
different scales (BM25 ~ 0-30, cosine ~ 0-1), so instead of adding scores, RRF adds ranks:

    rrf(d) = sum over each ranking that contains d of  1 / (k + rank(d))      k = 60 by default

A passage both methods rank highly beats one that only one method likes. No tuning needed.

Hints:
- `reciprocal_rank_fusion` is a pure function on lists of ids: easy to test, easy to reason about.
- In search(), pull a deeper list from each side (say 50) so fusion has something to work with,
  then cut to k. Both sides already apply the role filter, so fused results are visible ones.
- Return Hits with the RRF score as `score` and ranks 1..k.

Done when `uv run pytest tests/test_dense_hybrid_rerank.py -k "rrf or hybrid"` passes, then:
  uv run policybook retrieval-eval --retriever hybrid --watch misses
"""

from __future__ import annotations

from datetime import date

from policybook.data import Corpus
from policybook.retrieval.base import Retriever
from policybook.retrieval.bm25 import Bm25Retriever
from policybook.retrieval.dense import DenseRetriever
from policybook.retrieval.models import Embedder
from policybook.schemas import Hit


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Fuse ranked id lists (best first) into one list of (id, score), best first.

    Eg: [["a", "b"], ["b", "c"]] -> b: 1/62 + 1/61, a: 1/61, c: 1/62  ->  [("b", ...), ("a", ...), ("c", ...)]
    Break ties deterministically (e.g. by id) so runs are repeatable.
    """
    raise NotImplementedError("reciprocal_rank_fusion")


class HybridRetriever(Retriever):
    name = "hybrid"

    def __init__(self, corpus: Corpus, embedder: Embedder | None = None, depth: int = 50, rrf_k: int = 60) -> None:
        super().__init__(corpus)
        self.bm25 = Bm25Retriever(corpus)
        self.dense = DenseRetriever(corpus, embedder=embedder)
        self.depth, self.rrf_k = depth, rrf_k

    def search(self, query: str, k: int, role: str, as_of: date | None = None) -> list[Hit]:
        raise NotImplementedError("HybridRetriever.search")
