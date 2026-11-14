"""parse_reply rules, checked offline with real passages and hand-written model replies."""

import json

import pytest

from policybook.generate import REFUSAL_TEXT, parse_reply
from policybook.schemas import Question


@pytest.fixture
def setup(corpus):
    passages = corpus.passages[:3]
    q = Question(id="t1", question="test question", role="legal")
    return q, passages, corpus


def reply(status="answered", answer="An answer.", citations=()):
    return json.dumps({"status": status, "answer": answer,
                       "citations": [{"passage_id": p, "quote": q} for p, q in citations]})


def first_words(passage, n=8):
    return " ".join(passage.text.split()[:n])


def test_invalid_json_refuses_with_a_note(setup):
    q, ps, c = setup
    pred = parse_reply("not json {", q, ps, c)
    assert pred.status == "not_in_corpus" and pred.citations == []
    assert pred.answer == REFUSAL_TEXT["not_in_corpus"]  # user-facing text, not an error message
    assert pred.note and "invalid reply" in pred.note


def test_valid_answer_keeps_its_citation(setup):
    q, ps, c = setup
    pred = parse_reply(reply(citations=[(ps[0].passage_id, first_words(ps[0]))]), q, ps, c)
    assert pred.status == "answered"
    assert pred.citations[0].section == ps[0].passage_id
    assert pred.citations[0].doc_id == ps[0].doc_id
    assert pred.note is None


def test_quote_matching_ignores_case_and_spacing_like_the_grader(setup):
    q, ps, c = setup
    messy = "  " + first_words(ps[0]).upper().replace(" ", "   ")
    pred = parse_reply(reply(citations=[(ps[0].passage_id, messy)]), q, ps, c)
    assert pred.status == "answered" and len(pred.citations) == 1


def test_one_bad_citation_is_dropped_not_the_whole_answer(setup):
    q, ps, c = setup
    pred = parse_reply(reply(citations=[(ps[0].passage_id, first_words(ps[0])),
                                        (ps[1].passage_id, "words that are not in this passage at all"),
                                        ("MADE_UP#s1", "anything")]), q, ps, c)
    assert pred.status == "answered" and len(pred.citations) == 1
    assert "quote not found" in pred.note and "not one of the passages given" in pred.note


def test_answer_with_no_valid_citation_is_refused(setup):
    q, ps, c = setup
    pred = parse_reply(reply(citations=[(ps[1].passage_id, "not in the passage")]), q, ps, c)
    assert pred.status == "not_in_corpus" and pred.citations == []
    assert "no valid citation" in pred.note


def test_answer_with_no_citations_at_all_is_refused(setup):
    q, ps, c = setup
    pred = parse_reply(reply(citations=[]), q, ps, c)
    assert pred.status == "not_in_corpus"


def test_refusal_never_carries_citations(setup):
    q, ps, c = setup
    pred = parse_reply(reply(status="not_in_corpus", answer="Not covered.",
                             citations=[(ps[0].passage_id, first_words(ps[0]))]), q, ps, c)
    assert pred.status == "not_in_corpus" and pred.citations == []
    assert pred.answer == "Not covered."
    assert "stripped 1 citation" in pred.note


def test_refusal_with_empty_text_gets_a_default_sentence(setup):
    q, ps, c = setup
    pred = parse_reply(reply(status="not_in_corpus", answer=""), q, ps, c)
    assert pred.answer == REFUSAL_TEXT["not_in_corpus"]


def test_duplicate_citations_are_collapsed(setup):
    q, ps, c = setup
    cite = (ps[0].passage_id, first_words(ps[0]))
    pred = parse_reply(reply(citations=[cite, cite]), q, ps, c)
    assert len(pred.citations) == 1
