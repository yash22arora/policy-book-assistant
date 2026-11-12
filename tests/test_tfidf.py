"""These fail until you implement retrieval/tfidf.py."""

from policybook.retrieval.tfidf import TfidfRetriever
from policybook.schemas import can_see


def test_finds_a_passage_from_its_own_words(corpus):
    r = TfidfRetriever(corpus)
    target = next(p for p in corpus.passages if corpus.docs[p.doc_id].role == "public")
    query = " ".join(target.text.split()[:40])
    hits = r.search(query, k=5, role="legal")
    assert hits, "no hits returned"
    assert hits[0].passage_id == target.passage_id


def test_hits_are_ranked_and_sized(corpus):
    hits = TfidfRetriever(corpus).search("anchor investor portion mutual funds", k=7, role="legal")
    assert len(hits) == 7
    assert [h.rank for h in hits] == list(range(1, 8))
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_public_requester_never_gets_restricted_passages(corpus):
    # Only meaningful once you decide to filter inside the retriever.
    # If you filter later in the pipeline instead, delete this test and write that one.
    hits = TfidfRetriever(corpus).search("identity verification before moving money", k=20, role="public")
    assert all(can_see("public", corpus.docs[h.doc_id].role) for h in hits)
