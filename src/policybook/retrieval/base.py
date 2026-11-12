"""The interface every retriever implements, so they are interchangeable in evals and the service."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import date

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
