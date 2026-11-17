"""Dense (embedding) retriever.

Why: keyword search can't connect "destroyed" with "preserved for a minimum period" (`NUM_107`).
An embedding model maps text to vectors where similar meanings sit close together.

The model plumbing is done (policybook.retrieval.models.Embedder): passage vectors are computed once
and cached on disk, and every vector is L2-normalised, so cosine similarity is just a dot product.

Hints:
- `self.passage_vectors` has shape (n_passages, dim); `self.embedder.encode_query(q)` has shape (dim,).
- One matrix-vector product gives every passage's similarity at once. No loop needed.

Done when `uv run pytest tests/test_dense_hybrid_rerank.py -k "embedder or cosine or dense_respects"` passes, then:
  uv run policybook retrieval-eval --retriever dense --watch misses
"""

from __future__ import annotations

from datetime import date

import numpy as np

from policybook.data import Corpus
from policybook.retrieval.base import Retriever
from policybook.retrieval.models import Embedder
from policybook.schemas import Hit


class DenseRetriever(Retriever):
    name = "dense"

    def __init__(self, corpus: Corpus, embedder: Embedder | None = None) -> None:
        super().__init__(corpus)
        self.embedder = embedder or Embedder()
        self.passage_vectors = self.embedder.encode_passages(
            [p.text for p in corpus.passages])

    def scores(self, query: str) -> np.ndarray:
        """Cosine similarity of every passage to the query (index i = corpus.passages[i])."""
        query_vector = self.embedder.encode_query(query)
        return self.passage_vectors @ self.embedder.encode_query(query)

    def search(self, query: str, k: int, role: str, as_of: date | None = None,
               exclude_docs: set[str] | None = None) -> list[Hit]:
        return self.top_k(self.scores(query), k, role, exclude_docs)
