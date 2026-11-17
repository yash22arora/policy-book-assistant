"""ColBERT plumbing with a fake token-vector backend (no model download)."""

import re

import numpy as np

from conftest import make_corpus
from policybook.retrieval.colbert import ColbertEncoder, ColbertRerankRetriever, ColbertRetriever
from policybook.retrieval.tfidf import TfidfRetriever

TEXTS = [
    "Records shall be preserved for a minimum period of five years.",
    "The adviser shall maintain records of client agreements.",
    "Fees are payable annually to the Board.",
    "The escrow amount is twenty five percent of the consideration.",
]


class FakeLateInteraction:
    """One one-hot-ish vector per word, so MaxSim counts words shared with the query."""

    def _tokens(self, text):
        words = re.findall(r"[a-z0-9]+", text.lower())
        m = np.zeros((max(len(words), 1), 64), dtype=np.float32)
        for i, w in enumerate(words):
            m[i, sum(map(ord, w)) % 64] = 1.0
        return m

    def passage_embed(self, texts):
        return [self._tokens(t) for t in texts]

    def query_embed(self, text):
        return [self._tokens(text)]


def _retriever(corpus, tmp_path):
    return ColbertRetriever(corpus, ColbertEncoder("fake", backend=FakeLateInteraction(), cache_dir=tmp_path))


def test_maxsim_scores_every_passage_and_ranks_the_match_first(tmp_path):
    c = make_corpus(TEXTS)
    r = _retriever(c, tmp_path)
    s = r.scores("how long must records be preserved")
    assert s.shape == (4,) and int(np.argmax(s)) == 0


def test_passage_vectors_are_cached(tmp_path):
    c = make_corpus(TEXTS)
    _retriever(c, tmp_path)
    assert len(list(tmp_path.iterdir())) == 1
    r = ColbertRetriever(c, ColbertEncoder("fake", backend=None or FakeLateInteraction(), cache_dir=tmp_path))
    assert r.tokens.shape[0] == sum(len(t.split()) for t in TEXTS)


def test_colbert_respects_roles(tmp_path):
    c = make_corpus(TEXTS, roles=["legal", "public", "public", "public"])
    hits = _retriever(c, tmp_path).search("records preserved five years", k=4, role="public")
    assert "DOC0#s1" not in [h.passage_id for h in hits]


def test_rerank_only_reorders_the_base_candidates(tmp_path):
    c = make_corpus(TEXTS)
    rr = ColbertRerankRetriever(c, TfidfRetriever(c), colbert=_retriever(c, tmp_path), candidates=2)
    hits = rr.search("records preserved", k=5, role="public")
    base = {h.passage_id for h in TfidfRetriever(c).search("records preserved", k=2, role="public")}
    assert {h.passage_id for h in hits} == base and [h.rank for h in hits] == [1, 2]


def test_rerank_keeps_the_base_access_check(tmp_path):
    c = make_corpus(TEXTS, roles=["legal", "public", "public", "public"])
    rr = ColbertRerankRetriever(c, TfidfRetriever(c), colbert=_retriever(c, tmp_path))
    assert rr.has_scores()
    _, access = rr.search_with_access("records preserved minimum five years", k=2, role="public")
    assert access.best_blocked_rank == 1
