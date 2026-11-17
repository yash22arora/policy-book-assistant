"""parse_reply rules, checked offline with real passages and hand-written model replies."""

import json

import pytest

from policybook.generate import REFUSAL_TEXT, answer_schema, build_messages, parse_reply
from policybook.schemas import Question


class Labelled(list):
    """Passages plus the label map build_messages produced for them, so tests read naturally."""


@pytest.fixture
def setup(corpus):
    q = Question(id="t1", question="test question", role="legal")
    ps = Labelled(corpus.passages[:3])
    _, label_map = build_messages(q, list(ps), corpus)
    ps.label_of = {p.passage_id: label for label, p in label_map.items()}
    return q, ps, corpus, label_map


def reply(status="answered", answer="An answer.", citations=()):
    return json.dumps({"status": status, "answer": answer,
                       "citations": [{"label": lab, "quote": q} for lab, q in citations]})


def first_words(passage, n=8):
    return " ".join(passage.text.split()[:n])


def test_invalid_json_refuses_with_a_note(setup):
    q, ps, c, lm = setup
    pred = parse_reply("not json {", q, lm, c)
    assert pred.status == "not_in_corpus" and pred.citations == []
    assert pred.answer == REFUSAL_TEXT["not_in_corpus"]  # user-facing text, not an error message
    assert pred.note and "invalid reply" in pred.note


def test_valid_answer_keeps_its_citation(setup):
    q, ps, c, lm = setup
    pred = parse_reply(reply(citations=[(ps.label_of[ps[0].passage_id], first_words(ps[0]))]), q, lm, c)
    assert pred.status == "answered"
    assert pred.citations[0].section == ps[0].passage_id
    assert pred.citations[0].doc_id == ps[0].doc_id
    assert pred.note is None


def test_quote_matching_ignores_case_and_spacing_like_the_grader(setup):
    q, ps, c, lm = setup
    messy = "  " + first_words(ps[0]).upper().replace(" ", "   ")
    pred = parse_reply(reply(citations=[(ps.label_of[ps[0].passage_id], messy)]), q, lm, c)
    assert pred.status == "answered" and len(pred.citations) == 1


def test_one_bad_citation_is_dropped_not_the_whole_answer(setup):
    q, ps, c, lm = setup
    pred = parse_reply(reply(citations=[(ps.label_of[ps[0].passage_id], first_words(ps[0])),
                                        (ps.label_of[ps[1].passage_id], "words that are not in this passage at all"),
                                        ("P9", "anything")]), q, lm, c)
    assert pred.status == "answered" and len(pred.citations) == 1
    assert "quote not found" in pred.note and "not one of the passages given" in pred.note


def test_answer_with_no_valid_citation_is_refused(setup):
    q, ps, c, lm = setup
    pred = parse_reply(reply(citations=[(ps.label_of[ps[1].passage_id], "not in the passage")]), q, lm, c)
    assert pred.status == "not_in_corpus" and pred.citations == []
    assert "no valid citation" in pred.note


def test_answer_with_no_citations_at_all_is_refused(setup):
    q, ps, c, lm = setup
    pred = parse_reply(reply(citations=[]), q, lm, c)
    assert pred.status == "not_in_corpus"


def test_refusal_never_carries_citations(setup):
    q, ps, c, lm = setup
    pred = parse_reply(reply(status="not_in_corpus", answer="Not covered.",
                             citations=[(ps.label_of[ps[0].passage_id], first_words(ps[0]))]), q, lm, c)
    assert pred.status == "not_in_corpus" and pred.citations == []
    assert pred.answer == "Not covered."
    assert "stripped 1 citation" in pred.note


def test_refusal_with_empty_text_gets_a_default_sentence(setup):
    q, ps, c, lm = setup
    pred = parse_reply(reply(status="not_in_corpus", answer=""), q, lm, c)
    assert pred.answer == REFUSAL_TEXT["not_in_corpus"]


def test_duplicate_citations_are_collapsed(setup):
    q, ps, c, lm = setup
    cite = (ps.label_of[ps[0].passage_id], first_words(ps[0]))
    pred = parse_reply(reply(citations=[cite, cite]), q, lm, c)
    assert len(pred.citations) == 1


# ---------- build_messages: grouping and labels ----------


def test_labels_are_sequential_and_map_back_to_every_passage(corpus):
    q = Question(id="t2", question="anything", role="legal")
    # two passages from one document, then one from another, in rank order
    doc_a = corpus.passages[0].doc_id
    same = [p for p in corpus.passages if p.doc_id == doc_a][:2]
    other = next(p for p in corpus.passages if p.doc_id != doc_a)
    ps = [same[0], other, same[1]]
    messages, label_map = build_messages(q, ps, corpus)
    assert list(label_map) == ["P1", "P2", "P3"]
    assert sorted(p.passage_id for p in label_map.values()) == sorted(p.passage_id for p in ps)
    user = messages[1]["content"]
    for label, p in label_map.items():
        assert f"[{label}] {p.text}" in user  # the label shown is the label mapped
    assert user.count(corpus.docs[doc_a].title) == 1  # header printed once per document
    # passages of one document are listed together, under its header
    assert label_map["P1"].doc_id == label_map["P2"].doc_id == doc_a
    assert "#s" not in user  # long passage ids are no longer in the prompt


def test_schema_restricts_labels_to_those_shown():
    schema = answer_schema(["P1", "P2"])
    item = schema["properties"]["citations"]["items"]
    assert item["properties"]["label"]["enum"] == ["P1", "P2"]
    assert item["required"] == ["label", "quote"] and item["additionalProperties"] is False


def test_label_variants_are_accepted(setup):
    q, ps, c, lm = setup
    quote = first_words(ps[0])
    for variant in ["[P1]", "p1", "P01", "Passage 1", "1"]:
        pred = parse_reply(reply(citations=[(variant, quote)]), q, lm, c)
        assert pred.status == "answered", variant


def test_question_date_is_shown_only_when_the_question_depends_on_it():
    from policybook.generate import date_matters

    assert date_matters("What is the limit currently in force?")
    assert date_matters("What was the rule as of 1 April 2024?")
    assert not date_matters("What is the latest calendar date for exercise?")
    assert not date_matters("What applied at the time of application?")
    assert not date_matters("What was the rule before the 2019 amendment?")
    assert not date_matters("Is the notice known to the board?")  # "now" only as a whole word
