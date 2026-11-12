"""TF-IDF baseline retriever.  >>> YOURS TO WRITE <<<

Goal: rank every passage by TF-IDF cosine similarity to the query and return the top k as Hits.

Hints (try without them first):
- scikit-learn: `from sklearn.feature_extraction.text import TfidfVectorizer`
- Fit the vectorizer ONCE in __init__ on all passage texts; keep the passage matrix.
- In search(): transform the query with the same vectorizer, score it against every passage.
  TfidfVectorizer L2-normalises rows by default, so a dot product IS the cosine similarity
  (`sklearn.metrics.pairwise.linear_kernel` does it on sparse matrices).
- `numpy.argsort` gives indices in ascending order; you want the highest scores first.
- Build Hit(passage_id=..., doc_id=..., score=float(...), rank=1, 2, 3...).
- Role: decide whether a passage the requester can't see should be skipped here.
  `policybook.schemas.can_see(role, doc_role)` and `self.corpus.doc_of(passage_id).role` help.
  Ignore `as_of` for now; dates come in Week B.

Done when: `uv run pytest tests/test_tfidf.py` passes and
`uv run policybook retrieval-eval --retriever tfidf` prints a table.
"""

from __future__ import annotations

from datetime import date

from policybook.data import Corpus
from policybook.retrieval.base import Retriever
from policybook.schemas import Hit


class TfidfRetriever(Retriever):
    name = "tfidf"

    def __init__(self, corpus: Corpus) -> None:
        super().__init__(corpus)
        # TODO: build the vectorizer and the passage matrix here.

    def search(self, query: str, k: int, role: str, as_of: date | None = None) -> list[Hit]:
        # TODO: score the query against every passage and return the top k as Hits.
        raise NotImplementedError("TfidfRetriever.search — see the hints at the top of retrieval/tfidf.py")
