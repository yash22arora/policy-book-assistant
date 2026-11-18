"""Steps 2-4: dense, RRF/hybrid, rerank. Fake models here; the real ones run on your machine."""

import numpy as np
import pytest

from conftest import FakeEmbedBackend, FakeRerankBackend, make_corpus
from policybook.retrieval.dense import DenseRetriever
from policybook.retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion
from policybook.retrieval.models import CrossEncoder, Embedder
from policybook.retrieval.rerank import RerankRetriever
from policybook.retrieval.tfidf import TfidfRetriever

TEXTS = ["records preserved for five years", "board grants registration", "fees payable annually",
         "records may be destroyed after the period"]


@pytest.fixture
def embedder(tmp_path):
    return Embedder("fake", backend=FakeEmbedBackend(), cache_dir=tmp_path)


# ---------- plumbing (passes already) ----------

def test_embedder_normalises_and_caches(tmp_path):
    e = Embedder("fake", backend=FakeEmbedBackend(), cache_dir=tmp_path)
    v = e.encode_passages(TEXTS)
    assert v.shape == (4, 64) and np.allclose(np.linalg.norm(v, axis=1), 1)
    assert len(list(tmp_path.iterdir())) == 1
    # second call comes from the cache
    assert np.allclose(e.encode_passages(TEXTS), v)


# ---------- step 2: dense ----------

def test_dense_scores_are_cosine_and_rank_the_match_first(embedder):
    c = make_corpus(TEXTS)
    r = DenseRetriever(c, embedder=embedder)
    s = r.scores("fees payable annually")
    assert s.shape == (4,) and s.max() <= 1.0001
    assert int(np.argmax(s)) == 2
    assert r.search("fees payable annually", k=2, role="public")[
        0].passage_id == "DOC2#s1"


def test_dense_respects_roles(embedder):
    c = make_corpus(TEXTS, roles=["public", "public", "legal", "public"])
    hits = DenseRetriever(c, embedder=embedder).search(
        "fees payable annually", k=4, role="public")
    assert "DOC2#s1" not in [h.passage_id for h in hits]


# ---------- step 3: RRF and hybrid ----------

def test_rrf_example_from_the_docstring():
    fused = reciprocal_rank_fusion([["a", "b"], ["b", "c"]], rrf_k=60)
    assert [x for x, _ in fused] == ["b", "a", "c"]
    assert dict(fused)["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert dict(fused)["c"] == pytest.approx(1 / 62)


def test_rrf_ties_are_deterministic():
    assert reciprocal_rank_fusion(
        [["x"], ["y"]]) == reciprocal_rank_fusion([["x"], ["y"]])


def test_hybrid_returns_ranked_visible_hits(embedder):
    c = make_corpus(TEXTS, roles=["public", "legal", "public", "public"])
    hits = HybridRetriever(c, embedder=embedder).search(
        "records preserved five years", k=3, role="public")
    assert [h.rank for h in hits] == [1, 2, 3]
    assert hits[0].passage_id == "DOC0#s1"
    assert "DOC1#s1" not in [h.passage_id for h in hits]


def test_hybrid_returns_at_most_k_hits(embedder):
    c = make_corpus(TEXTS)
    assert len(HybridRetriever(c, embedder=embedder).search(
        "records preserved five years", k=2, role="public")) == 2


def test_rrf_does_not_truncate():
    ids = [f"p{i:03d}" for i in range(100)]
    assert len(reciprocal_rank_fusion([ids], rrf_k=60)) == 100


# ---------- step 4: rerank ----------

def test_rerank_reorders_candidates_by_scorer():
    c = make_corpus(TEXTS)
    base = TfidfRetriever(c)
    scorer = CrossEncoder("fake", backend=FakeRerankBackend())
    r = RerankRetriever(c, base, scorer=scorer, candidates=4)
    hits = r.search(
        "when may records be destroyed after the period", k=2, role="public")
    assert hits[0].passage_id == "DOC3#s1"
    assert [h.rank for h in hits] == [1, 2]
    assert r.name == "tfidf+rerank"


def test_rerank_only_sees_visible_candidates():
    c = make_corpus(TEXTS, roles=["public", "public", "public", "legal"])
    r = RerankRetriever(c, TfidfRetriever(c), scorer=CrossEncoder(
        "fake", backend=FakeRerankBackend()), candidates=4)
    hits = r.search(
        "when may records be destroyed after the period", k=4, role="public")
    assert "DOC3#s1" not in [h.passage_id for h in hits]


# ---------- real models: run on your machine (skipped if they can't download) ----------

def _real_or_skip(cls):
    try:
        return cls()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"real model unavailable here: {type(e).__name__}")


@pytest.mark.slow
def test_real_embedder_links_destroy_and_preserve(tmp_path):
    e = _real_or_skip(Embedder)
    e.cache_dir = tmp_path
    v = e.encode_passages(["Records shall be preserved for a minimum period of five years.",
                           "The board may grant a certificate of registration."])
    q = e.encode_query("When can the records be destroyed?")
    assert float(v[0] @ q) > float(v[1] @ q)


@pytest.mark.slow
def test_real_cross_encoder_prefers_the_answering_passage():
    ce = _real_or_skip(CrossEncoder)
    s = ce.score("When can the records be destroyed?",
                 ["Records shall be preserved for a minimum period of five years.",
                  "The board may grant a certificate of registration."])
    assert s[0] > s[1]


def test_cross_encoder_scores_one_call_at_a_time():
    import threading
    import time

    from policybook.retrieval.models import CrossEncoder

    state = {"now": 0, "max": 0}
    guard = threading.Lock()

    class SlowBackend:
        def rerank(self, query, documents):
            with guard:
                state["now"] += 1
                state["max"] = max(state["max"], state["now"])
            time.sleep(0.01)
            with guard:
                state["now"] -= 1
            return [0.0] * len(documents)

    ce = CrossEncoder("fake", backend=SlowBackend())
    threads = [threading.Thread(target=ce.score, args=("q", ["a", "b"])) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert state["max"] == 1



# ---------- no access check, no answers ----------

def test_retrievers_without_an_access_check_cannot_answer(embedder):
    from datetime import date

    from policybook.pipeline import NoAccessCheck, answer_one, require_access_check
    from policybook.retrieval.tfidf import TfidfRetriever
    from policybook.schemas import Question

    c = make_corpus(TEXTS, roles=["public", "legal", "public", "public"])
    q = Question(id="q1", question="records preserved five years", role="public", as_of=date(2026, 1, 1))
    hybrid = HybridRetriever(c, embedder=embedder)
    for composite in (hybrid, RerankRetriever(c, hybrid, scorer=CrossEncoder("fake", backend=FakeRerankBackend()))):
        with pytest.raises(NoAccessCheck):
            answer_one(q, c, composite, llm=None, k=2)  # fails before the model is ever called
    require_access_check(TfidfRetriever(c))  # score-based ones pass


def test_rerank_takes_the_access_check_from_its_base():
    c = make_corpus(TEXTS, roles=["public", "legal", "public", "public"])
    r = RerankRetriever(c, TfidfRetriever(c), scorer=CrossEncoder("fake", backend=FakeRerankBackend()), candidates=4)
    assert r.has_scores()
    hits, access = r.search_with_access("board grants registration", k=2, role="public")
    assert "DOC1#s1" not in [h.passage_id for h in hits]
    assert access.best_blocked_rank == 1  # the legal passage is the best match, so the check sees it
