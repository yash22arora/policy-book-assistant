"""Role-blocked questions: noticing that the answer exists but this requester may not see it.

Why: a public user asking about a legal-only rule must hear "you are not permitted to see this", not
"there is no such rule". The second is a lie, and the grader scores it 0 (OP-05 README: "Access denied,
not file not found"). But the model is only ever shown passages the requester may see, so it can't tell
"withheld" from "missing". The signal has to come from retrieval.

How: score EVERY passage before the role filter, then look at where the blocked ones land. Only numbers
leave this module. No passage ids, no text, no titles: blocked material must never reach a prompt, an
answer or a trace. That's what makes a leak impossible rather than unlikely.

Dev data (TF-IDF): for 19 of the 21 not_permitted questions the single best passage in the whole corpus
is one the requester can't see; for 0 of the 65 answerable public/ops questions is it. `legal` sees
everything, so a legal requester can never be refused this way.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from policybook.data import Corpus
from policybook.schemas import can_see


@dataclass(frozen=True)
class AccessCheck:
    """What retrieval saw beyond the requester's role. Numbers only, by design."""

    # highest score among passages the requester may see (0.0 if none)
    best_visible_score: float
    # highest score among passages they may NOT see (0.0 if none)
    best_blocked_score: float
    # 1-based rank of that passage among ALL passages; None if nothing is blocked
    best_blocked_rank: int | None


def check_access(scores: np.ndarray, corpus: Corpus, role: str) -> AccessCheck:
    """`scores[i]` is the score of `corpus.passages[i]`, computed with NO role filter.

    Hints:
    - `can_see(role, corpus.doc_of(passage_id).role)` from policybook.schemas tells you who may see what.
    - A boolean mask (visible vs blocked) plus `scores[mask].max()` gives the two best scores.
    - For the rank: sort all indices by score, best first (same stable sort as `top_k`), and find where
      the first blocked passage sits.
    """
    best_blocked_rank = None
    visible_mask = np.array([can_see(role, corpus.doc_of(
        passage.passage_id).role) for passage in corpus.passages])
    best_visible_score = float(scores[visible_mask].max(
    )) if visible_mask.any() else 0.0
    best_blocked_score = float(scores[~visible_mask].max()) if (
        ~visible_mask).any() else 0.0
    if (~visible_mask).any():
        ranked_indices = np.argsort(-scores, kind='stable')
        for rank, idx in enumerate(ranked_indices, start=1):
            if not visible_mask[idx]:
                best_blocked_rank = rank
                break

    return AccessCheck(best_visible_score, best_blocked_score, best_blocked_rank)


def is_not_permitted(check: AccessCheck) -> bool:
    """The decision: refuse with "not permitted" before calling the model?

    Start with the simplest rule the data supports and write down why. Things to weigh:
    - A false alarm turns an answerable question into a refusal (coverage and accuracy drop), and tells
      the user something exists that they can't read when it doesn't.
    - A miss sends a blocked question to the model, which then says "not in corpus": the lie the README
      warns about.
    """
    if check.best_blocked_rank is None:
        return False  # nothing blocked, so no reason to refuse
    if check.best_blocked_score < BLOCKED_MARGIN * check.best_visible_score:
        # The best passage is blocked but only by a hair: two unrelated passages nearly tied (seen in the
        # freshness pack, 0.1327 vs 0.1325, after the relevant document was withdrawn). Not evidence that
        # the answer is withheld, so don't claim it is.
        return False
    return True  # a blocked passage is clearly the best match: the requester may not see the answer


# How much better the best blocked passage must score than the best visible one. On dev any margin from 1.0
# to 1.2 catches the same 19/21 with 0 false alarms (1.3 drops one), so 1.1 sits in the flat region.
BLOCKED_MARGIN = 1.1
