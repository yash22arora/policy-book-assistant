"""Which document versions may answer a question.  >>> YOURS TO WRITE: excluded_docs() <<<

Why: after the update pack, the corpus holds old and new versions side by side. The manifest says which
document replaced which (`supersedes`, a list of doc_ids). The reviewer's rule (rubric.md, Freshness):
citing a document that appears in some other document's `supersedes` list, *presented as current*, fails the
question. Historical questions may cite the version that was in force on their explicit date.

How it plugs in: before retrieval, the pipeline asks `excluded_docs(question, corpus)` which doc_ids are not
in force for this question, and those passages are never retrieved, exactly like the role filter. A
superseded document isn't secret, but filtering early means the model never has to choose between two
versions of the same rule. The not-permitted check ignores excluded passages too, so a withdrawn legal
document can't trigger "not permitted".

How a question relates to time comes from its wording (`generate.time_reference`): no time words means
"current"; "as of"/"currently" means the as_of date is the time asked about; any other time reference (a
year, a month, "before", "original") means the question may be about a different time than as_of, so every
version stays in and the model picks, guided by effective dates and a prompt rule that's added only when two
versions were retrieved. On dev the as_of date is often a placeholder (2020-01-01), which is why it's only
trusted when the wording asks for it.

What the synthetic pack (`data/freshness/pack.json`) expects:
- "Between what hours may collections calls *currently* be made?"  -> only version 2 may answer
- "*As of* 1 March 2026, how many times ... ?"                        -> only the original may answer
- A withdrawal notice supersedes the standard it withdraws, so the notice answers, not the dead standard.
- An amendment that doesn't list `supersedes` excludes nothing: both are retrieved, and its text says what
  changed.

Done when `uv run pytest tests/test_freshness.py` passes.
"""

from __future__ import annotations

from policybook.data import Corpus
from policybook.schemas import DocMeta, Question
from policybook.generate import time_reference


def successors(corpus: Corpus) -> dict[str, list[DocMeta]]:
    """doc_id -> the documents that supersede it (most documents have none)."""
    out: dict[str, list[DocMeta]] = {}
    for doc in corpus.docs.values():
        for old in doc.supersedes:
            out.setdefault(old, []).append(doc)
    return out


def excluded_docs(question: Question, corpus: Corpus) -> set[str]:
    """doc_ids that must not answer this question.

    Decided with the question's time reference (generate.time_reference):
    - "none" (no time wording): a current question. Exclude every document another one supersedes. The as_of
      date isn't trusted here because on dev it's often a placeholder.
    - "now" or "at_date": the as_of date is the time asked about. Exclude an old version once a successor is in
      force on that date, and exclude a successor that isn't in force yet. A document is never excluded for its
      own effective date, the same as documents that have no versions.
    - "other" (a year, a month, "before", "original", "amendment"...): the question may be about another time
      than as_of, and working out exactly which is error-prone. Exclude nothing; the model sees every version
      with its effective date in the header and a prompt rule to pick the one in force at that time.
    """
    succ = successors(corpus)
    if not succ:
        return set()
    kind = time_reference(question.question)
    if kind == "other":
        return set()
    if kind == "none" or not question.as_of:
        return set(succ)
    as_of = question.as_of
    excluded: set[str] = set()
    for old_id, news in succ.items():
        for successor in news:
            if successor.effective_date <= as_of:
                excluded.add(old_id)  # already replaced on that date
            else:
                excluded.add(successor.doc_id)  # not in force yet on that date
    return excluded


def superseded_cited_as_current(answer: dict, question: Question, corpus: Corpus) -> list[str]:
    """The reviewer's freshness check for one answer: superseded doc_ids it cites when it isn't a
    point-in-time question. Empty means pass."""
    if time_reference(question.question) in ("at_date", "other"):  # asks about a particular time
        return []
    replaced = successors(corpus)
    return sorted({c["doc_id"] for c in answer.get("citations", []) if c["doc_id"] in replaced})
