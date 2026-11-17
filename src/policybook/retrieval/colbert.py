"""ColBERT ("late interaction") retrieval and reranking, run locally on CPU.

Why: cross-encoders (m3) tell sibling sections apart but cost ~1.7 s of CPU per question; embedders are
fast but squash a passage into one vector and lose exact details. ColBERT keeps one small vector per
token. Passage token vectors are computed once and cached; at question time only the question is
encoded, then each question token is matched to its best passage token (MaxSim) and those maxima are
summed. Word-level precision at roughly the cost of an embedding lookup.

The corpus is small (391 passages, ~100 tokens each, ~40k token vectors), so scoring every passage is one
matrix multiply. No index (PLAID is for millions of passages).

Model: COLBERT_MODEL in .env, default answerdotai/answerai-colbert-small-v1 (33M params, 0.13 GB).
"""

from __future__ import annotations

import hashlib
import os
from datetime import date
from typing import Protocol, Sequence

import numpy as np

from policybook.data import Corpus
from policybook.retrieval.base import Retriever
from policybook.retrieval.models import CACHE_DIR, MODELS_DIR, _model_dir_fingerprint
from policybook.schemas import Hit

DEFAULT_COLBERT_MODEL = "answerdotai/answerai-colbert-small-v1"


class LateInteractionBackend(Protocol):
    def passage_embed(self, texts: Sequence[str]): ...  # yields (n_tokens, dim) per text
    def query_embed(self, text: str): ...  # yields one (n_tokens, dim)


class ColbertEncoder:
    """Token vectors for passages (cached on disk) and for queries."""

    def __init__(self, model_name: str | None = None, backend: LateInteractionBackend | None = None,
                 cache_dir=CACHE_DIR) -> None:
        self.model_name = model_name or os.environ.get("COLBERT_MODEL") or DEFAULT_COLBERT_MODEL
        if backend is None:
            from fastembed import LateInteractionTextEmbedding  # lazy: heavy, and tests use fakes

            backend = LateInteractionTextEmbedding(self.model_name, cache_dir=str(MODELS_DIR))
        self.backend = backend
        self.cache_dir = cache_dir

    def encode_passages(self, texts: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        """All passages' token vectors stacked into one (n_tokens_total, dim) matrix, plus where each
        passage starts in it. Reused from disk when the model and the exact texts match."""
        key = hashlib.sha256(("\n\x00".join(texts) + self.model_name).encode()).hexdigest()[:16]
        path = (self.cache_dir / f"colbert-{self.model_name.replace('/', '__')}-{key}.npz") if self.cache_dir else None
        if path and path.exists():
            z = np.load(path)
            return z["tokens"], z["starts"]
        per_passage = [np.asarray(m, dtype=np.float32) for m in self.backend.passage_embed(list(texts))]
        starts = np.cumsum([0] + [len(m) for m in per_passage[:-1]]).astype(np.int64)
        tokens = np.concatenate(per_passage, axis=0)
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, tokens=tokens, starts=starts)
        return tokens, starts

    def encode_query(self, text: str) -> np.ndarray:
        return np.asarray(next(iter(self.backend.query_embed(text))), dtype=np.float32)

    def fingerprint(self) -> str | None:
        return _model_dir_fingerprint(self.backend)


class ColbertRetriever(Retriever):
    """Full-corpus ColBERT: scores every passage, so it can also drive the not-permitted check."""

    name = "colbert"

    def __init__(self, corpus: Corpus, encoder: ColbertEncoder | None = None) -> None:
        super().__init__(corpus)
        self.encoder = encoder or ColbertEncoder()
        self.tokens, self.starts = self.encoder.encode_passages([p.text for p in corpus.passages])

    def scores(self, query: str) -> np.ndarray:
        """MaxSim: for each passage, sum over query tokens of the best-matching passage token."""
        q = self.encoder.encode_query(query)  # (n_query_tokens, dim)
        sim = q @ self.tokens.T  # (n_query_tokens, n_tokens_total)
        best_per_passage = np.maximum.reduceat(sim, self.starts, axis=1)  # (n_query_tokens, n_passages)
        return best_per_passage.sum(axis=0)

    def search(self, query: str, k: int, role: str, as_of: date | None = None,
               exclude_docs: set[str] | None = None) -> list[Hit]:
        return self.top_k(self.scores(query), k, role, exclude_docs)


class ColbertRerankRetriever(Retriever):
    """A base retriever finds candidates; ColBERT reorders them. Scores outside the candidates are
    ignored, so the access check (which needs every passage's score) uses the base retriever's."""

    def __init__(self, corpus: Corpus, base: Retriever, colbert: ColbertRetriever | None = None,
                 candidates: int = 20) -> None:
        super().__init__(corpus)
        self.base = base
        self.colbert = colbert or ColbertRetriever(corpus)
        self.encoder = self.colbert.encoder  # so run summaries record the model
        self.candidates = candidates
        self.name = f"{base.name}+colbert"
        self._index = {p.passage_id: i for i, p in enumerate(corpus.passages)}

    def search(self, query: str, k: int, role: str, as_of: date | None = None,
               exclude_docs: set[str] | None = None) -> list[Hit]:
        cands = self.base.search(query, k=self.candidates, role=role, as_of=as_of, exclude_docs=exclude_docs)
        s = self.colbert.scores(query)
        ordered = sorted(cands, key=lambda h: -s[self._index[h.passage_id]])  # stable: ties keep base order
        return [Hit(passage_id=h.passage_id, doc_id=h.doc_id, score=float(s[self._index[h.passage_id]]), rank=r)
                for r, h in enumerate(ordered[:k], start=1)]

    def search_with_access(self, query: str, k: int, role: str, as_of: date | None = None,
                           exclude_docs: set[str] | None = None):
        _, access = self.base.search_with_access(query, k=1, role=role, as_of=as_of, exclude_docs=exclude_docs)
        return self.search(query, k, role, as_of, exclude_docs), access

    def has_scores(self) -> bool:  # the pipeline may call search_with_access (via the base retriever)
        return self.base.has_scores()
