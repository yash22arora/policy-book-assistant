"""TF-IDF's best few, then the embedder's best ones TF-IDF didn't already pick.

Why: TF-IDF wins on questions that echo the documents' wording (dev recall@5 0.924) but collapses when a
question is reworded (0.350 on the paraphrase stress set). The snowflake embedder is the other way round
(0.882 / 0.700). Score fusion (RRF) failed because it rewards agreement; here nothing is fused. The top
`tfidf_n` slots are TF-IDF's, the rest go to the embedder, duplicates skipped, and if the embedder runs
out TF-IDF fills the gap. Simulated from saved runs: 3 + 2 gave 0.933 dev / 0.575 reworded.

`tfidf_n` comes from MIX_TFIDF_N in .env, defaulting to what ships (config.SHIPPING_MIX_TFIDF_N = 5). The not-permitted check stays on TF-IDF's scores.
"""

from __future__ import annotations

import os
from datetime import date

from policybook import config
from policybook.data import Corpus
from policybook.retrieval.base import Retriever
from policybook.retrieval.dense import DenseRetriever
from policybook.retrieval.models import Embedder
from policybook.retrieval.tfidf import TfidfRetriever
from policybook.schemas import Hit


class TfidfDenseRetriever(Retriever):
    name = "tfidf+dense"

    def __init__(self, corpus: Corpus, embedder: Embedder | None = None, tfidf_n: int | None = None) -> None:
        super().__init__(corpus)
        self.tfidf = TfidfRetriever(corpus)
        self.dense = DenseRetriever(corpus, embedder=embedder)
        self.tfidf_n = tfidf_n if tfidf_n is not None else int(os.environ.get("MIX_TFIDF_N") or config.SHIPPING_MIX_TFIDF_N)

    def _mix(self, tfidf_hits: list[Hit], query: str, k: int, role: str, as_of: date | None,
             exclude_docs: set[str] | None = None) -> list[Hit]:
        picked: list[Hit] = list(tfidf_hits[: self.tfidf_n])
        seen = {h.passage_id for h in picked}
        # Ask the embedder for enough hits that duplicates can't leave slots empty.
        for h in self.dense.search(query, k=k + self.tfidf_n, role=role, as_of=as_of, exclude_docs=exclude_docs) + tfidf_hits:
            if len(picked) >= k:
                break
            if h.passage_id not in seen:
                picked.append(h)
                seen.add(h.passage_id)
        return [h.model_copy(update={"rank": r}) for r, h in enumerate(picked[:k], start=1)]

    def search(self, query: str, k: int, role: str, as_of: date | None = None,
               exclude_docs: set[str] | None = None) -> list[Hit]:
        tfidf_hits = self.tfidf.search(query, k=k, role=role, as_of=as_of, exclude_docs=exclude_docs)
        return self._mix(tfidf_hits, query, k, role, as_of, exclude_docs)

    def has_scores(self) -> bool:  # the access check runs on TF-IDF's per-passage scores
        return True

    def search_with_access(self, query: str, k: int, role: str, as_of: date | None = None,
                           exclude_docs: set[str] | None = None):
        tfidf_hits, access = self.tfidf.search_with_access(query, k=k, role=role, as_of=as_of,
                                                           exclude_docs=exclude_docs)
        return self._mix(tfidf_hits, query, k, role, as_of, exclude_docs), access
