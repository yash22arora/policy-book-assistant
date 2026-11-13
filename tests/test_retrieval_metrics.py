"""These fail until you implement eval/retrieval_metrics.py. The numbers match the notes."""

import pytest

from policybook.eval.retrieval_metrics import mean, recall_at_k, reciprocal_rank


def test_recall_hit_and_miss():
    assert recall_at_k(["a", "x", "y"], {"a"}, k=1) == 1.0
    assert recall_at_k(["x", "a", "y"], {"a"}, k=1) == 0.0
    assert recall_at_k(["x", "a", "y"], {"a"}, k=2) == 1.0


def test_recall_partial_with_two_gold():
    assert recall_at_k(["x", "a", "y"], {"a", "b"}, k=2) == 0.5


def test_recall_k_larger_than_list():
    assert recall_at_k(["a"], {"a"}, k=10) == 1.0


def test_reciprocal_rank():
    assert reciprocal_rank(["a", "x"], {"a"}) == 1.0
    assert reciprocal_rank(["x", "a"], {"a"}) == 0.5
    assert reciprocal_rank(["x", "y", "a"], {"a"}) == pytest.approx(1 / 3)
    assert reciprocal_rank(["x", "y"], {"a"}) == 0.0


def test_reciprocal_rank_uses_first_gold_only():
    assert reciprocal_rank(["x", "b", "a"], {"a", "b"}) == 0.5


def test_mrr_example_from_the_notes():
    # gold found at rank 1, at rank 3, and not found -> (1 + 0.33 + 0) / 3 = 0.44
    rrs = [
        reciprocal_rank(["a"], {"a"}),
        reciprocal_rank(["x", "y", "a"], {"a"}),
        reciprocal_rank(["x", "y", "z"], {"a"}),
    ]
    assert mean(rrs) == pytest.approx(0.444, abs=1e-3)


def test_recall_counts_each_gold_id_once_within_top_k():
    # A duplicate wastes a slot in the top k; it must not count twice or pull in rank 3.
    assert recall_at_k(["a", "a", "b"], {"a", "b"}, k=2) == 0.5


def test_recall_raises_on_empty_gold():
    with pytest.raises(ValueError):
        recall_at_k(["a", "b"], set(), k=2)


def test_reciprocal_rank_raises_on_empty_gold():
    with pytest.raises(ValueError):
        reciprocal_rank(["a", "b"], set())
