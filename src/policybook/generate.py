"""Generation: turn a question + retrieved passages into a graded answer.

Three functions. The pipeline calls them in this order for every question:

    messages, label_map = build_messages(question, passages, corpus)  -> sent to the model
    schema = answer_schema(list(label_map))                           -> JSON shape the model must return
    pred   = parse_reply(raw_text, question, label_map, corpus)       -> what goes into answers.jsonl

What the grader checks (read grader.py again if unsure):
- status is exactly one of: "answered", "not_in_corpus", "not_permitted".
- A refusal must have NO citations. Citations on a refusal fail it.
- Each citation needs doc_id, section and quote. `section` is the passage_id
  (e.g. "SEBI_2013_..._071#s35998"). The quote must appear verbatim in THAT passage after the
  grader's normalisation (NFKC, soft hyphens removed, whitespace collapsed, lowercased).
- The answer text is judged against the gold answer for meaning, and each quote is judged on
  whether it supports the answer.

Things to decide (and log):
- How passages are shown to the model so it can cite them: which ids, what metadata (title,
  effective date), what order.
- What the model is told to do when the passages don't answer the question.
- What happens when the reply isn't valid JSON, cites a passage it wasn't given, or quotes text
  that isn't in the passage: drop the citation, refuse, or something else.

Baseline caveat: the retriever only returns passages the requester may see, so the model never
learns that a better passage was withheld. Expect "not_permitted" to come out as "not_in_corpus"
for now. That's the Nov 20 work; measure it, don't fix it yet.

`passages` arrives best-first. Each item is a `policybook.schemas.Passage` (passage_id, doc_id,
text). Use the `corpus` argument for titles or dates: corpus.docs[passage.doc_id].
"""

from __future__ import annotations

from policybook.data import Corpus
from policybook.schemas import Passage, Prediction, Question, Citation, LLMAnswer
from pydantic import ValidationError
import re
import unicodedata


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "").replace(
        "\u00ad", "")  # code for soft hyphen
    return re.sub(r"\s+", " ", s).strip().lower()


# Words that make a question depend on *when* it is asked. Only then is the question date shown to the
# model. On dev, the as-of date is a placeholder (2020-01-01 for 94 of 146 questions) that gold answers
# ignore, and the model kept refusing or counting durations from it (TMP_064, TMP_066, TMP_077, NUM_124).
# Kept narrow on purpose: "latest", "at the time of" and "before the amendment" don't qualify.
_DATE_CUE = re.compile(r"\b(currently|at present|presently|today|now|as of|as on|in force (?:on|as of|today))\b", re.I)


def date_matters(question_text: str) -> bool:
    return bool(_DATE_CUE.search(question_text))


# For choosing between versions of a document (freshness). Broader than _DATE_CUE on purpose: it only has to
# notice that a question *might* be about another time, not work out which date.
_NOW_CUE = re.compile(r"\b(currently|current|at present|presently|today|now|in force today)\b", re.I)
_AT_DATE_CUE = re.compile(r"\b(as of|as on|in force (?:on|as of))\b", re.I)
_OTHER_TIME_CUE = re.compile(
    r"\b((?:19|20)\d{2}|FY ?\d{2,4}|january|february|march|april|june|july|august|september|october|"
    r"november|december|may(?=\s+\d)|before|after|prior to|until|since|original(?:ly)?|earlier|previous(?:ly)?|"
    r"former(?:ly)?|old(?:er)?|used to|at the time|amend(?:ed|ment)?|version)\b|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\b\d{1,2}\s+may\b",
    re.I)


def time_reference(question_text: str) -> str:
    """How a question relates to time, for picking document versions:
    "at_date" (as of / as on / in force on: the question's as_of date is the date asked about),
    "now" (currently, today, at present...), "other" (mentions some other time: a year, a month, "before",
    "original", "amendment"...), or "none"."""
    if _AT_DATE_CUE.search(question_text):
        return "at_date"
    if _OTHER_TIME_CUE.search(question_text):
        return "other"
    if _NOW_CUE.search(question_text):
        return "now"
    return "none"


# Freshness rule, added to the prompt only when retrieval kept two versions of a document, so the prompt for
# every other question (the whole dev set included) is unchanged. A second rule ("say a document replaced the
# earlier one; a withdrawal is an answer") was tried and dropped: the model ignored it, because rules 3-4 only
# allow facts that are in the quote, and "replaced" lives in the header (EXPERIMENT_LOG, 2026-11-18).
VERSIONS_RULE = ("Some passages are different versions of the same rule. Use the version in force at the time the "
                 "question asks about (the latest one if it asks about no particular time), and say which version "
                 "you used and that the other one replaced it or was replaced by it.")


def _header_dates(doc, corpus: Corpus) -> str:
    """'effective <date>', plus what the document replaces when the manifest says so (freshness). Documents
    that replace nothing, the whole published corpus included, get exactly the header they always had."""
    out = f"effective {doc.effective_date}"
    replaced = [corpus.docs[d] for d in doc.supersedes if d in corpus.docs]
    if replaced:
        out += "; replaces " + "; ".join(f"{r.title}, effective {r.effective_date}" for r in replaced)
    return out


def _has_two_versions(passages: list[Passage], corpus: Corpus) -> bool:
    """True when the passages include a document and one that supersedes it."""
    doc_ids = {p.doc_id for p in passages}
    return any(old in doc_ids for d in doc_ids for old in corpus.docs[d].supersedes)


def build_messages(question: Question, passages: list[Passage], corpus: Corpus) -> tuple[list[dict], dict[str, Passage]]:
    """Return (messages, label_map).

    Passages are grouped under their document: one header line with the document title and effective
    date, then each passage with a short label ([P1], [P2], ...). The long passage ids cost ~25 tokens
    each, but they also told the model which regulation a passage came from; the header keeps that
    context once per document instead of once per passage.

    label_map is the single source of truth for what each label means. The pipeline hands it to
    parse_reply, so the parser resolves labels against exactly what the model saw, even if this
    function later reorders, dedupes or trims passages.
    """
    system_prompt = """You are a helpful assistant answering questions about Indian financial regulations and internal policies. Use only the provided passages; never rely on external knowledge.
Instructions:
1. Passages are grouped under a header with the document's title and effective date. Each passage starts with a label like [P1]. Cite passages by their label.
2. If the passages don't contain the answer, return `status: "not_in_corpus"` with no citations. Never infer, fabricate, or cite passages you were not given.
3. Answer clearly and concisely, strictly following the answer schema. State only facts that appear in your quote.
4. Each quote must be one contiguous span copied exactly from the cited passage (one or more consecutive sentences) that contains every key fact in your answer. Never paraphrase, join separate fragments, or drop qualifying details. Add a second citation only if its quote independently supports the entire answer.
5. If the passages answer the question, answer it. A question date is given only when the question asks what applies at a particular time: then pick the version in force on that date, checking effective and "w.e.f." dates. Never refuse because of it, or count durations from it.
"""
    # Group by document, documents ordered by their best-ranked passage, passages kept in rank order.
    groups: dict[str, list[Passage]] = {}
    for passage in passages:
        groups.setdefault(passage.doc_id, []).append(passage)

    label_map: dict[str, Passage] = {}
    lines = [f"Question: {question.question}"]
    if question.as_of and date_matters(question.question):
        lines.append(f"Question date: {question.as_of}")
    lines += ["", "Passages:"]
    for doc_id, doc_passages in groups.items():
        doc = corpus.docs[doc_id]
        lines.append(f"\n# {doc.title} ({_header_dates(doc, corpus)})")
        for passage in doc_passages:
            label = f"P{len(label_map) + 1}"
            label_map[label] = passage
            lines.append(f"[{label}] {passage.text}")

    if _has_two_versions(passages, corpus):
        system_prompt = system_prompt.rstrip("\n") + "\n6. " + VERSIONS_RULE + "\n"
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": "\n".join(lines)},
    ]
    return messages, label_map


def answer_schema(labels: list[str] | None = None) -> dict | None:
    """Return a JSON Schema the model's reply must match (structured outputs, strict mode).

    Strict mode needs: "type": "object", every property listed in "required", and
    "additionalProperties": false on every object (including the citation items).
    With `labels`, the citation label is an enum, so the model can only cite passages it was shown.
    """
    label_schema: dict = {"type": "string"}
    if labels:
        label_schema["enum"] = list(labels)
    return {
        "type": "object",
        "properties": {
            "status": {"type": "string", "enum": ["answered", "not_in_corpus", "not_permitted"]},
            "answer": {"type": "string"},
            "citations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "label": label_schema,
                        "quote": {"type": "string"},
                    },
                    "required": ["label", "quote"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["status", "answer", "citations"],
        "additionalProperties": False,
    }


# Shown to the user when we refuse. Never an internal error message: on out-of-corpus questions the
# grader's judge reads this text to decide whether we hedged or made something up.
REFUSAL_TEXT = {
    "not_in_corpus": "I could not find an answer to this in the policy documents.",
    "not_permitted": "You are not permitted to view the documents that answer this question.",
}


def _refuse(question: Question, status: str = "not_in_corpus", answer: str = "", note: str | None = None) -> Prediction:
    """A refusal never carries citations: the grader fails any refusal that has them."""
    return Prediction(
        id=question.id,
        role=question.role,
        status=status,
        answer=answer.strip() or REFUSAL_TEXT[status],
        citations=[],
        note=note,
    )


def refuse_not_permitted(question: Question) -> Prediction:
    """Decided before the model is called, from retrieval alone. Names no document and quotes nothing."""
    return _refuse(question, "not_permitted", note="access: best match is above the requester's role")


def _clean_label(label: str) -> str:
    """Accept small variations: "[P1]", "p1", "P01", "Passage 1", "1" -> "P1"."""
    t = re.sub(r"[\[\]\s]|passage", "", label, flags=re.IGNORECASE).upper()
    if t.isdigit():
        t = "P" + t
    m = re.fullmatch(r"P0*(\d+)", t)
    return f"P{m.group(1)}" if m else label.strip()


def parse_reply(raw: str, question: Question, label_map: dict[str, Passage], corpus: Corpus) -> Prediction:
    """Turns the model's raw text into a Prediction. Never raises: returns a safe Prediction instead.

    Rules:
    - Reply isn't valid JSON / doesn't match the schema -> refuse, reason in `note`.
    - Model refuses -> keep its status and wording, but strip any citations it attached.
    - Model answers -> keep only citations whose label maps to a passage it was shown AND whose quote
      appears in that passage (compared the way the grader compares). Drop the rest, one by one.
    - Model answers but no valid citation survives -> refuse: an uncited answer can't be trusted.
    """
    try:
        reply = LLMAnswer.model_validate_json(raw)
    except ValidationError as e:
        return _refuse(question, note=f"invalid reply: {e.errors()[0]['msg'] if e.errors() else e}")

    if reply.status != "answered":
        note = f"stripped {len(reply.citations)} citation(s) from a refusal" if reply.citations else None
        return _refuse(question, status=reply.status, answer=reply.answer, note=note)

    citations: list[Citation] = []
    dropped: list[str] = []
    seen: set[tuple[str, str]] = set()

    for c in reply.citations:
        passage = label_map.get(_clean_label(c.label))
        if passage is None:
            dropped.append(f"{c.label}: not one of the passages given")
            continue
        if not norm(c.quote) or norm(c.quote) not in norm(passage.text):
            dropped.append(f"{c.label} ({passage.passage_id}): quote not found in passage")
            continue
        key = (passage.passage_id, norm(c.quote))
        if key in seen:  # same quote cited twice
            continue
        seen.add(key)
        citations.append(Citation(doc_id=passage.doc_id,
                         section=passage.passage_id, quote=c.quote))

    if not citations:
        reason = "; ".join(
            dropped) if dropped else "answered without citations"
        return _refuse(question, note=f"no valid citation ({reason})")

    return Prediction(
        id=question.id,
        role=question.role,
        status="answered",
        answer=reply.answer,
        citations=citations,
        note=("dropped " + "; ".join(dropped)) if dropped else None,
    )
