"""BM25 retriever.  >>> YOURS TO WRITE (step 1) <<<

Why: TF-IDF missed `NUM_107` and `REG_167` partly because a phrase repeated 3-4 times in a short
passage beat the long passage that actually answered (see EXPERIMENT_LOG 2026-11-13). BM25 caps the
credit for repeats and normalises for length. Measure it; don't assume it fixes those.

Score of passage d for query q (sum over query terms t that appear in d):

    idf(t)    = ln( (N - df(t) + 0.5) / (df(t) + 0.5) + 1 )
    score(d)  = sum_t  idf(t) * tf(t,d) * (k1 + 1) / ( tf(t,d) + k1 * (1 - b + b * len(d) / avgdl) )

    N = number of passages, df(t) = passages containing t, tf(t,d) = count of t in d,
    len(d) = tokens in d, avgdl = mean len(d).  k1 ~ 1.2-2.0 (saturation), b ~ 0.75 (length).
    The "+ 1" inside ln keeps idf positive even for terms in most passages.

Hints:
- Do the counting once in __init__: tokenised passages, their lengths, avgdl, df per term
  (`collections.Counter` is enough at 391 passages). search() should only loop over query terms.
- Write it by hand: 30-40 lines. Afterwards, check one score against `rank_bm25` if you want.
- Tokenising matters more than you'd think: lowercase, split on non-alphanumerics, and keep
  things like "16(a)" or "28A" findable. Try with and without stop words; log what you tried.

Done when `uv run pytest tests/test_bm25.py` passes, then:
  uv run policybook retrieval-eval --retriever bm25 --watch misses
"""

from __future__ import annotations

from datetime import date

import numpy as np

from policybook.data import Corpus
from policybook.retrieval.base import Retriever
from policybook.schemas import Hit


def tokenize(text: str) -> list[str]:
    """Lowercased word tokens. Used for passages AND queries, so both are split the same way."""
    raise NotImplementedError("bm25.tokenize")


class Bm25Retriever(Retriever):
    name = "bm25"

    def __init__(self, corpus: Corpus, k1: float = 1.5, b: float = 0.75) -> None:
        super().__init__(corpus)
        self.k1, self.b = k1, b
        # TODO: tokenise every passage and precompute lengths, avgdl and document frequencies.

    def scores(self, query: str) -> np.ndarray:
        """BM25 score of every passage (index i = corpus.passages[i]) for this query."""
        raise NotImplementedError("Bm25Retriever.scores")

    def search(self, query: str, k: int, role: str, as_of: date | None = None) -> list[Hit]:
        return self.top_k(self.scores(query), k, role)
