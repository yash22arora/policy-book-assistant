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
from policybook.schemas import Hit, can_see
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class TfidfRetriever(Retriever):
    name = "tfidf"
    vectorizer: TfidfVectorizer

    def __init__(self, corpus: Corpus) -> None:
        super().__init__(corpus)
        self.vectorizer = TfidfVectorizer()
        self.passage_vectors = self.vectorizer.fit_transform(
            [p.text for p in corpus.passages])

    def search(self, query: str, k: int, role: str, as_of: date | None = None) -> list[Hit]:
        query_vector = self.vectorizer.transform([query])
        scores = cosine_similarity(
            query_vector, self.passage_vectors).flatten()
        ranked_indices = scores.argsort()[::-1]  # descending order

        # loop over ranked indices, if can_see is true, add to hits till we have k hits

        hits = []
        for idx in ranked_indices:
            passage = self.corpus.passages[idx]
            doc_meta = self.corpus.doc_of(passage.passage_id)
            if can_see(role, doc_meta.role):
                hits.append(Hit(
                    passage_id=passage.passage_id,
                    doc_id=passage.doc_id,
                    score=float(scores[idx]),
                    rank=len(hits) + 1
                ))
            if len(hits) >= k:
                break

        return hits
