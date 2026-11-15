"""Step 0: Retriever.top_k, the shared role-filter + ranking loop."""

import numpy as np

from conftest import make_corpus
from policybook.retrieval.tfidf import TfidfRetriever


def test_top_k_orders_filters_and_ranks():
    c = make_corpus(["alpha", "bravo", "charlie", "delta"], roles=["public", "legal", "public", "public"])
    r = TfidfRetriever(c)
    hits = r.top_k(np.array([0.1, 0.9, 0.5, 0.3]), k=2, role="public")
    assert [h.passage_id for h in hits] == ["DOC2#s1", "DOC3#s1"]  # DOC1 is legal: skipped
    assert [h.rank for h in hits] == [1, 2]
    assert hits[0].score == 0.5


def test_top_k_returns_fewer_when_not_enough_visible():
    c = make_corpus(["alpha", "bravo"], roles=["legal", "public"])
    hits = TfidfRetriever(c).top_k(np.array([0.9, 0.1]), k=5, role="public")
    assert [h.passage_id for h in hits] == ["DOC1#s1"]
