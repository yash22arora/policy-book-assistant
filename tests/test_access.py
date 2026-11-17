"""Role-blocked questions. Fails until check_access / is_not_permitted (access.py) and TfidfRetriever.scores
are written. No model calls: the fake LLM fails the test if it's ever used."""

import json

import numpy as np
import pytest

from conftest import make_corpus
from policybook.access import AccessCheck, check_access, is_not_permitted
from policybook.pipeline import answer_one
from policybook.retrieval.bm25 import Bm25Retriever
from policybook.retrieval.tfidf import TfidfRetriever
from policybook.schemas import Question

# DOC1 is legal-only and is the best match for "escrow amount open offer".
TEXTS = [
    "Mutual fund schemes must disclose their portfolio every month.",
    "The escrow amount for an open offer is twenty five percent of the consideration.",
    "An open offer must be announced in newspapers.",
]
ROLES = ["public", "legal", "public"]


# ---------- check_access ----------

def test_check_access_finds_a_blocked_best_match():
    c = make_corpus(TEXTS, ROLES)
    check = check_access(np.array([0.1, 0.9, 0.4]), c, "public")
    assert check == AccessCheck(best_visible_score=pytest.approx(0.4), best_blocked_score=pytest.approx(0.9),
                                best_blocked_rank=1)


def test_check_access_ranks_a_blocked_passage_below_visible_ones():
    c = make_corpus(TEXTS, ROLES)
    check = check_access(np.array([0.8, 0.5, 0.6]), c, "public")
    assert check.best_blocked_rank == 3 and check.best_visible_score == pytest.approx(0.8)


def test_nothing_is_blocked_for_legal():
    c = make_corpus(TEXTS, ROLES)
    check = check_access(np.array([0.1, 0.9, 0.4]), c, "legal")
    assert check.best_blocked_rank is None and check.best_blocked_score == 0.0
    assert check.best_visible_score == pytest.approx(0.9)


# ---------- is_not_permitted ----------

def test_refuses_when_the_best_match_is_blocked():
    assert is_not_permitted(AccessCheck(best_visible_score=0.3, best_blocked_score=0.6, best_blocked_rank=1))


def test_answers_when_the_best_match_is_visible():
    assert not is_not_permitted(AccessCheck(best_visible_score=0.6, best_blocked_score=0.3, best_blocked_rank=4))


def test_never_refuses_when_nothing_is_blocked():
    assert not is_not_permitted(AccessCheck(best_visible_score=0.0, best_blocked_score=0.0, best_blocked_rank=None))


# ---------- TF-IDF exposes per-passage scores ----------

def test_tfidf_scores_every_passage_without_a_role_filter():
    c = make_corpus(TEXTS, ROLES)
    s = TfidfRetriever(c).scores("escrow amount open offer")
    assert s.shape == (3,) and int(np.argmax(s)) == 1


# ---------- pipeline: refuse before the model, leak nothing ----------

class NoCallLLM:
    def complete(self, messages, response_schema=None):
        raise AssertionError("the model must not be called for a role-blocked question")


def _question(role):
    return Question(id="q1", question="What is the escrow amount for an open offer?", role=role)


def test_blocked_question_is_refused_without_calling_the_model():
    c = make_corpus(TEXTS, ROLES)
    row, trace = answer_one(_question("public"), c, Bm25Retriever(c), NoCallLLM(), k=2)
    assert row["status"] == "not_permitted" and row["citations"] == []
    assert trace["skipped_llm"] == "not_permitted" and trace["input_tokens"] == 0


def test_nothing_from_the_blocked_document_leaks():
    c = make_corpus(TEXTS, ROLES)
    row, trace = answer_one(_question("public"), c, Bm25Retriever(c), NoCallLLM(), k=2)
    everything = json.dumps(row) + json.dumps(trace)
    assert "DOC1" not in everything  # no id, in the answer or the trace
    assert "Doc 1" not in everything  # no title
    assert "twenty five percent" not in everything  # no text


def test_a_near_tie_with_a_blocked_passage_is_not_a_refusal():
    assert not is_not_permitted(AccessCheck(best_visible_score=0.1325, best_blocked_score=0.1327, best_blocked_rank=1))

