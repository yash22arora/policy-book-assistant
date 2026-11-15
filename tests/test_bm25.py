"""Step 1: BM25. Small hand-made corpora, each test checks one property of the formula."""

import math

import pytest

from conftest import make_corpus
from policybook.retrieval.bm25 import Bm25Retriever, tokenize


def test_tokenize_lowercases_and_splits():
    assert tokenize("Regulation 16(a): The Board, SEBI.") [:3] == ["regulation", "16", "a"]
    assert "sebi" in tokenize("The Board, SEBI.")


def test_matching_passage_ranks_first():
    c = make_corpus(["records shall be preserved for five years", "the board may grant registration",
                     "fees are payable annually"])
    hits = Bm25Retriever(c).search("how long are records preserved", k=3, role="public")
    assert hits[0].passage_id == "DOC0#s1"


def test_rare_term_outweighs_common_term():
    common = "agency " * 1
    c = make_corpus([f"{common} arbitration clause", f"{common} general terms", f"{common} other terms",
                     f"{common} more terms"])
    s = Bm25Retriever(c).scores("agency arbitration")
    assert s[0] > max(s[1:])  # only DOC0 has the rare word


def test_repeats_saturate():
    c = make_corpus(["fee " * 1 + "x y z", "fee " * 10 + "x y z", "unrelated words here", "more unrelated words"])
    s = Bm25Retriever(c, b=0.0).scores("fee")
    assert s[1] > s[0]
    assert s[1] / s[0] < 3  # ten times the term, far less than ten times the score


def test_length_normalisation_controlled_by_b():
    short = "fee due"
    long = "fee due " + "filler " * 30
    c = make_corpus([short, long, "unrelated", "unrelated again"])
    with_b = Bm25Retriever(c, b=0.75).scores("fee")
    no_b = Bm25Retriever(c, b=0.0).scores("fee")
    assert with_b[0] > with_b[1]  # same tf, shorter passage wins when length matters
    assert no_b[0] == pytest.approx(no_b[1])  # b = 0 ignores length


def test_score_matches_the_formula_on_a_tiny_example():
    c = make_corpus(["cat sat", "dog sat on mat", "bird"])
    k1, b = 1.5, 0.75
    s = Bm25Retriever(c, k1=k1, b=b).scores("cat")
    N, df, tf, dl, avgdl = 3, 1, 1, 2, (2 + 4 + 1) / 3
    idf = math.log((N - df + 0.5) / (df + 0.5) + 1)
    expected = idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))
    assert s[0] == pytest.approx(expected, rel=1e-6)
    assert s[2] == 0


def test_role_filter_applies():
    c = make_corpus(["secret fee rule", "public fee rule"], roles=["legal", "public"])
    hits = Bm25Retriever(c).search("fee rule", k=5, role="public")
    assert [h.passage_id for h in hits] == ["DOC1#s1"]
