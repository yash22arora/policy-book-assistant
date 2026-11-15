"""The interface every retriever implements, so they are interchangeable in evals and the service."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import date

import numpy as np

from policybook.data import Corpus
from policybook.schemas import Hit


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

    def top_k(self, scores: np.ndarray, k: int, role: str) -> list[Hit]:
        """>>> YOURS TO WRITE (step 0) <<<

        Shared by every score-based retriever: `scores[i]` is the score of `self.corpus.passages[i]`.
        Return the k best passages the requester may see, best first, as Hits with rank 1..k.

        This is the loop you already wrote in TfidfRetriever.search. Move it here, then make
        TfidfRetriever.search call `self.top_k(scores, k, role)` so the role rule lives in one place.
        """
        raise NotImplementedError("Retriever.top_k — move your TF-IDF role-filter loop here")
