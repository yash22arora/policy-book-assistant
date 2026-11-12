"""Retrievers. Register new ones in REGISTRY so the CLI can find them by name."""

from __future__ import annotations

from policybook.retrieval.base import Retriever
from policybook.retrieval.tfidf import TfidfRetriever

REGISTRY: dict[str, type[Retriever]] = {
    "tfidf": TfidfRetriever,
    # "bm25": Bm25Retriever,      # Week B
    # "dense": DenseRetriever,    # Week B
    # "hybrid": HybridRetriever,  # Week B
}

__all__ = ["REGISTRY", "Retriever"]
