"""Retrieval metrics.  >>> YOURS TO WRITE <<<

Both functions work on plain ids, so the same code scores passage-level and doc-level retrieval.

`ranked` is the retriever's output, best first (index 0 = rank 1).
`gold` is the set of correct ids for one question.

Done when: `uv run pytest tests/test_retrieval_metrics.py` passes.
"""

from __future__ import annotations

from typing import Sequence


def recall_at_k(ranked: Sequence[str], gold: set[str], k: int) -> float:
    """Fraction of the gold ids that appear in the top k of `ranked`.

    Eg: gold = {"a", "b"}, ranked = ["x", "a", "y"], k = 2 -> 0.5
    Decide what to return when `gold` is empty, and say why in a comment.
    """
    raise NotImplementedError("recall_at_k — see eval/retrieval_metrics.py")


def reciprocal_rank(ranked: Sequence[str], gold: set[str]) -> float:
    """1 / (rank of the FIRST gold id in `ranked`), or 0.0 if none appears.

    Eg: gold = {"a"}, ranked = ["x", "y", "a"] -> 1/3
    MRR is the mean of this over all questions; the CLI does the averaging.
    """
    raise NotImplementedError("reciprocal_rank — see eval/retrieval_metrics.py")


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0
