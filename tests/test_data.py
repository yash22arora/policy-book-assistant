"""Plumbing checks: the corpus and questions load the way we expect."""

from policybook import config
from policybook.data import load_questions
from policybook.schemas import can_see


def test_corpus_counts(corpus):
    assert len(corpus.docs) == 34
    assert len(corpus.passages) == 391


def test_every_gold_citation_points_at_a_real_passage(corpus):
    for q in load_questions(config.dev_questions_path()):
        for c in q.gold_citations:
            assert c.section in corpus.by_id, (q.id, c.section)
            assert corpus.by_id[c.section].doc_id == c.doc_id, (q.id, c.section)


def test_role_ordering():
    assert can_see("legal", "public")
    assert can_see("ops", "ops")
    assert not can_see("public", "ops")
    assert not can_see("ops", "legal")
