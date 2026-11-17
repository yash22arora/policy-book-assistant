"""The interface every retriever implements, so they are interchangeable in evals and the service."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import date

import numpy as np

from policybook.access import AccessCheck, check_access
from policybook.data import Corpus
from policybook.schemas import Hit, can_see


class Retriever(ABC):
    name: str = "base"

    def __init__(self, corpus: Corpus) -> None:
        self.corpus = corpus

    @abstractmethod
    def search(self, query: str, k: int, role: str, as_of: date | None = None) -> list[Hit]:
        """Return up to k hits, best first, with rank starting at 1.

        `role` and `as_of` are passed in so a retriever *can* filter by visibility and date.
        Whether filtering happens here, after retrieval, or both is a design decision:
        record it in DECISIONS.md.
        """

    def scores(self, query: str) -> np.ndarray:
        """Score of every passage for `query`, index i = corpus.passages[i], with NO role filter.

        Score-based retrievers (TF-IDF, BM25, dense) implement this. Composite ones (hybrid, rerank) don't,
        so they can't produce an access check.
        """
        raise NotImplementedError(f"{self.name} has no per-passage scores")

    def has_scores(self) -> bool:
        return type(self).scores is not Retriever.scores

    def search_with_access(self, query: str, k: int, role: str, as_of: date | None = None,
                           exclude_docs: set[str] | None = None) -> tuple[list[Hit], AccessCheck]:
        """Visible hits for the prompt, plus what retrieval saw beyond the requester's role.

        One scoring pass feeds both, so the access check judges exactly what the hits came from.
        Passages of `exclude_docs` (not in force for this question) are pushed below everything else, so
        they can neither be retrieved nor make a question look role-blocked.
        """
        scores = self.scores(query)
        if exclude_docs:
            scores = scores.copy()
            mask = np.array([p.doc_id in exclude_docs for p in self.corpus.passages])
            scores[mask] = scores.min() - 1.0
        return self.top_k(scores, k, role, exclude_docs), check_access(scores, self.corpus, role)

    def top_k(self, scores: np.ndarray, k: int, role: str, exclude_docs: set[str] | None = None) -> list[Hit]:
        """
        Shared by every score-based retriever: `scores[i]` is the score of `self.corpus.passages[i]`.
        Return the k best passages the requester may see, best first, as Hits with rank 1..k.

        This is the loop you already wrote in TfidfRetriever.search. Move it here, then make
        TfidfRetriever.search call `self.top_k(scores, k, role)` so the role rule lives in one place.
        """
        if k <= 0:
            return []

        ranked_indices = np.argsort(-scores, kind='stable')  # descending order

        # loop over ranked indices, if can_see is true, add to hits till we have k hits
        hits = []
        for idx in ranked_indices:
            passage = self.corpus.passages[idx]
            doc_meta = self.corpus.doc_of(passage.passage_id)
            if exclude_docs and passage.doc_id in exclude_docs:  # not in force for this question
                continue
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
