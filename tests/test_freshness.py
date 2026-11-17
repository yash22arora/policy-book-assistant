"""Versions in force. Fails until excluded_docs() in freshness.py is written."""

from datetime import date

import numpy as np

from conftest import FakeEmbedBackend
from policybook.data import Corpus
from policybook.freshness import excluded_docs, superseded_cited_as_current
from policybook.retrieval.dense import DenseRetriever
from policybook.retrieval.models import Embedder
from policybook.retrieval.tfidf import TfidfRetriever
from policybook.schemas import DocMeta, Passage, Question


def _corpus(docs):
    """docs: (doc_id, effective_date, role, supersedes, text)."""
    metas, passages = {}, []
    for doc_id, eff, role, sup, text in docs:
        metas[doc_id] = DocMeta(doc_id=doc_id, title=doc_id, source_url="x", effective_date=eff, supersedes=sup,
                                role=role, text_path=f"text/{doc_id}.txt", sha256="0" * 64)
        passages.append(Passage(passage_id=f"{doc_id}#s1", doc_id=doc_id, text=text))
    return Corpus(docs=metas, passages=passages, by_id={p.passage_id: p for p in passages})


OLD = ("HOURS_V1", date(2026, 2, 1), "ops", [], "Collections calls may be made between 08:00 and 19:00.")
NEW = ("HOURS_V2", date(2026, 11, 1), "ops", ["HOURS_V1"], "Collections calls may be made between 09:00 and 18:00.")
OTHER = ("FEES", date(2026, 1, 1), "ops", [], "Fee waivers are limited to two in twelve months.")


def _q(text, as_of=date(2026, 12, 1), role="ops"):
    return Question(id="q", question=text, role=role, as_of=as_of)


# ---------- excluded_docs (yours) ----------

def test_nothing_is_excluded_without_supersedes():
    assert excluded_docs(_q("Between what hours may calls be made?"), _corpus([OLD, OTHER])) == set()


def test_current_question_drops_the_superseded_version():
    assert excluded_docs(_q("Between what hours may calls currently be made?"), _corpus([OLD, NEW, OTHER])) == {"HOURS_V1"}


def test_question_without_date_wording_is_treated_as_current():
    # as_of is often a placeholder, so without date wording it must not resurrect the old version
    assert excluded_docs(_q("Between what hours may calls be made?", as_of=date(2020, 1, 1)),
                         _corpus([OLD, NEW])) == {"HOURS_V1"}


def test_historical_question_keeps_the_version_in_force_then():
    q = _q("As of 1 March 2026, between what hours could calls be made?", as_of=date(2026, 3, 1))
    assert excluded_docs(q, _corpus([OLD, NEW, OTHER])) == {"HOURS_V2"}


def test_historical_question_after_the_change_uses_the_new_version():
    q = _q("As of 1 December 2026, between what hours could calls be made?", as_of=date(2026, 12, 1))
    assert excluded_docs(q, _corpus([OLD, NEW])) == {"HOURS_V1"}


# ---------- plumbing (done) ----------

def test_excluded_passages_are_never_retrieved():
    c = _corpus([OLD, NEW, OTHER])
    hits, _ = TfidfRetriever(c).search_with_access("collections calls hours", k=3, role="ops",
                                                    exclude_docs={"HOURS_V1"})
    assert "HOURS_V1#s1" not in [h.passage_id for h in hits]


def test_an_excluded_blocked_document_cannot_trigger_not_permitted():
    legal_old = ("HOURS_V1", date(2026, 2, 1), "legal", [], OLD[4])
    c = _corpus([legal_old, NEW, OTHER])
    _, access = TfidfRetriever(c).search_with_access("collections calls 08:00 and 19:00", k=2, role="ops",
                                                      exclude_docs={"HOURS_V1"})
    assert access.best_blocked_rank != 1


def test_restart_on_a_changed_corpus_never_returns_removed_text(tmp_path):
    def dense(docs):
        c = _corpus(docs)
        return DenseRetriever(c, embedder=Embedder("fake", backend=FakeEmbedBackend(), cache_dir=tmp_path))

    first = dense([OLD, OTHER])  # first start: embeds both passages
    assert first.embedder.last_embedded == 2
    second = dense([NEW, OTHER])  # restart on v2 (V1 removed, V2 added)
    assert second.embedder.last_embedded == 1  # only the new passage is embedded
    hits = second.search("calls hours", k=2, role="ops")
    assert "HOURS_V1#s1" not in [h.passage_id for h in hits]


def test_superseded_citation_presented_as_current_is_flagged():
    c = _corpus([OLD, NEW])
    answer = {"citations": [{"doc_id": "HOURS_V1", "section": "HOURS_V1#s1", "quote": "x"}]}
    assert superseded_cited_as_current(answer, _q("What are the call hours?"), c) == ["HOURS_V1"]
    historical = _q("As of 1 March 2026, what were the call hours?", as_of=date(2026, 3, 1))
    assert superseded_cited_as_current(answer, historical, c) == []


def test_pack_builds_two_versions(tmp_path):
    from policybook.data import load_corpus
    from policybook.freshness import successors
    from policybook.freshness_pack import build

    paths = build(out_dir=tmp_path)
    v1, v2 = load_corpus(paths["v1"]), load_corpus(paths["v2"])
    assert len(v2.docs) == len(v1.docs) + 3
    assert sum(1 for _ in open(tmp_path / 'questions_v2.jsonl')) == 8
    assert set(successors(v2)) == {"HARBOUR_collections_contact_standard_2026", "HARBOUR_statement_delivery_standard_2026"}
    assert not successors(v1)


# ---------- questions about another time (kept in, the model picks) ----------

def test_question_about_another_time_keeps_every_version():
    q = _q("In February 2026, between what hours could calls be made?", as_of=date(2026, 12, 1))
    assert excluded_docs(q, _corpus([OLD, NEW, OTHER])) == set()


def test_successor_not_yet_in_force_is_excluded_even_before_both_versions():
    q = _q("As of 1 January 2026, what were the call hours?", as_of=date(2026, 1, 1))
    assert excluded_docs(q, _corpus([OLD, NEW])) == {"HOURS_V2"}


def test_citing_the_old_version_for_a_past_time_is_not_flagged():
    c = _corpus([OLD, NEW])
    answer = {"citations": [{"doc_id": "HOURS_V1", "section": "HOURS_V1#s1", "quote": "x"}]}
    assert superseded_cited_as_current(answer, _q("Before version 2, what were the call hours?"), c) == []


def test_time_reference():
    from policybook.generate import time_reference

    assert time_reference("Between what hours may calls currently be made?") == "now"  # "may" is not a month
    assert time_reference("As of 1 March 2026, what were the hours?") == "at_date"
    assert time_reference("In February 2026, what were the hours?") == "other"
    assert time_reference("What did the original regulation require?") == "other"
    assert time_reference("What did the rule say on 5 May 2025?") == "other"
    assert time_reference("Who may promote a credit rating agency?") == "none"


def test_versions_rule_is_added_only_when_two_versions_are_retrieved():
    from policybook.generate import VERSIONS_RULE, build_messages

    c = _corpus([OLD, NEW, OTHER])
    q = _q("In February 2026, what were the hours?")
    both, _ = build_messages(q, [c.by_id["HOURS_V1#s1"], c.by_id["HOURS_V2#s1"]], c)
    one, _ = build_messages(q, [c.by_id["HOURS_V2#s1"], c.by_id["FEES#s1"]], c)
    assert VERSIONS_RULE in both[0]["content"] and VERSIONS_RULE not in one[0]["content"]


def test_dev_prompt_is_unchanged_by_the_versions_rule(corpus):
    from policybook.generate import VERSIONS_RULE, build_messages

    q = _q("What is the minimum net worth of a credit rating agency?", role="legal")
    msgs, _ = build_messages(q, corpus.passages[:6], corpus)
    assert VERSIONS_RULE not in msgs[0]["content"] and "\n6." not in msgs[0]["content"]


def test_header_says_what_a_document_replaces():
    from policybook.generate import build_messages

    c = _corpus([OLD, NEW])
    msgs, _ = build_messages(_q("What are the call hours?"), [c.by_id["HOURS_V2#s1"]], c)
    assert "(effective 2026-11-01; replaces HOURS_V1, effective 2026-02-01)" in msgs[1]["content"]
