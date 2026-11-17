"""TF-IDF top n, then the embedder fills the rest. Fake embedder, no model download."""

from conftest import FakeEmbedBackend, make_corpus
from policybook.retrieval.mixed import TfidfDenseRetriever
from policybook.retrieval.models import Embedder
from policybook.retrieval.tfidf import TfidfRetriever

TEXTS = [
    "Records shall be preserved for a minimum period of five years.",
    "The adviser shall maintain records of client agreements.",
    "Fees are payable annually to the Board.",
    "The escrow amount is twenty five percent of the consideration.",
    "A merchant banker must be appointed before the public announcement.",
]


def _mixed(c, tmp_path, n):
    return TfidfDenseRetriever(c, embedder=Embedder("fake", backend=FakeEmbedBackend(), cache_dir=tmp_path), tfidf_n=n)


def test_first_slots_are_tfidf_then_no_duplicates(tmp_path):
    c = make_corpus(TEXTS)
    q = "how long must records be preserved"
    hits = _mixed(c, tmp_path, 2).search(q, k=4, role="public")
    tfidf = [h.passage_id for h in TfidfRetriever(c).search(q, k=4, role="public")]
    ids = [h.passage_id for h in hits]
    assert ids[:2] == tfidf[:2] and len(set(ids)) == len(ids) == 4
    assert [h.rank for h in hits] == [1, 2, 3, 4]


def test_n_equal_to_k_is_plain_tfidf(tmp_path):
    c = make_corpus(TEXTS)
    q = "escrow amount for the offer"
    mixed = [h.passage_id for h in _mixed(c, tmp_path, 3).search(q, k=3, role="public")]
    assert mixed == [h.passage_id for h in TfidfRetriever(c).search(q, k=3, role="public")]


def test_blocked_passages_never_come_back(tmp_path):
    c = make_corpus(TEXTS, roles=["legal", "public", "public", "public", "public"])
    hits = _mixed(c, tmp_path, 1).search("records preserved five years", k=5, role="public")
    assert "DOC0#s1" not in [h.passage_id for h in hits]


def test_access_check_comes_from_tfidf(tmp_path):
    c = make_corpus(TEXTS, roles=["legal", "public", "public", "public", "public"])
    _, access = _mixed(c, tmp_path, 2).search_with_access("records preserved minimum five years", k=3, role="public")
    assert access.best_blocked_rank == 1
