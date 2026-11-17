"""Retrievers, by name. The CLI and the pipeline build them through REGISTRY."""

from __future__ import annotations

from typing import Callable

from policybook.data import Corpus
from policybook.retrieval.base import Retriever
from policybook.retrieval.bm25 import Bm25Retriever
from policybook.retrieval.colbert import ColbertRerankRetriever, ColbertRetriever
from policybook.retrieval.dense import DenseRetriever
from policybook.retrieval.hybrid import HybridRetriever
from policybook.retrieval.mixed import TfidfDenseRetriever
from policybook.retrieval.rerank import RerankRetriever
from policybook.retrieval.tfidf import TfidfRetriever

REGISTRY: dict[str, Callable[[Corpus], Retriever]] = {
    "tfidf": TfidfRetriever,
    "bm25": Bm25Retriever,
    "dense": DenseRetriever,
    "hybrid": HybridRetriever,
    "tfidf+rerank": lambda c: RerankRetriever(c, TfidfRetriever(c)),
    "bm25+rerank": lambda c: RerankRetriever(c, Bm25Retriever(c)),
    "hybrid+rerank": lambda c: RerankRetriever(c, HybridRetriever(c)),
    "tfidf+dense": TfidfDenseRetriever,
    "colbert": ColbertRetriever,
    "tfidf+colbert": lambda c: ColbertRerankRetriever(c, TfidfRetriever(c)),
}

__all__ = ["REGISTRY", "Retriever"]
