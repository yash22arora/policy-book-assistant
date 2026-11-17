"""BM25 retriever

Why: TF-IDF missed `NUM_107` and `REG_167` partly because a phrase repeated 3-4 times in a short
passage beat the long passage that actually answered (see EXPERIMENT_LOG 2026-11-13). BM25 caps the
credit for repeats and normalises for length. Need to measure actual results before assuming it is better.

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
import math
import re
from collections import Counter, defaultdict
from datetime import date
import numpy as np

from policybook.data import Corpus
from policybook.retrieval.base import Retriever
from policybook.schemas import Hit


def tokenize(text: str) -> list[str]:
    """Lowercased word tokens. Used for passages AND queries, so both are split the same way."""
    return re.findall(r"\w+", text.lower())


class Bm25Retriever(Retriever):
    name = "bm25"

    def __init__(self, corpus: Corpus, k1: float = 1.5, b: float = 0.75) -> None:
        super().__init__(corpus)
        self.k1, self.b = k1, b

        # Term counts per passage: tf(t, d) is self.term_counts[d][t].
        self.term_counts: list[Counter[str]] = [
            Counter(tokenize(p.text)) for p in corpus.passages]
        self.n_passages = len(self.term_counts)

        # Passage lengths in tokens, and the average (avgdl).
        self.doc_len = np.array([sum(c.values())
                                for c in self.term_counts], dtype=float)
        avgdl = float(self.doc_len.mean()) if self.n_passages else 0.0

        # df(t): in how many passages each term appears at least once.
        self.doc_freq: Counter[str] = Counter()
        for counts in self.term_counts:
            self.doc_freq.update(counts.keys())

        # Inverted index: term -> [(passage index, tf)], so a query only touches passages with its words.
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, counts in enumerate(self.term_counts):
            for term, tf in counts.items():
                self.postings[term].append((i, tf))

        # The length part of the denominator doesn't depend on the query, so compute it once:
        # k1 * (1 - b + b * len(d) / avgdl)
        self.length_norm = k1 * \
            (1 - b + b * self.doc_len /
             avgdl) if avgdl else np.full(self.n_passages, k1)

    def idf(self, term: str) -> float:
        """ln((N - df + 0.5) / (df + 0.5) + 1): rare terms count more; the + 1 keeps it positive."""
        df = self.doc_freq.get(term, 0)
        return math.log((self.n_passages - df + 0.5) / (df + 0.5) + 1)

    def scores(self, query: str) -> np.ndarray:
        """BM25 score of every passage (index i = corpus.passages[i]) for this query.

        Each distinct query term counts once, however often it appears in the query.
        """
        scores = np.zeros(self.n_passages)
        for term in set(tokenize(query)):
            postings = self.postings.get(term)
            if not postings:
                continue  # a word no passage contains adds nothing
            idf = self.idf(term)
            for i, tf in postings:
                # tf * (k1 + 1) / (tf + length_norm): repeats help less and less (saturation),
                # and longer-than-average passages are scaled down.
                scores[i] += idf * tf * \
                    (self.k1 + 1) / (tf + self.length_norm[i])
        return scores

    def search(self, query: str, k: int, role: str, as_of: date | None = None,
               exclude_docs: set[str] | None = None) -> list[Hit]:
        return self.top_k(self.scores(query), k, role, exclude_docs)
