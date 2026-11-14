"""Generation: turn a question + retrieved passages into a graded answer.

Three functions. The pipeline calls them in this order for every question:

    messages = build_messages(question, passages)          -> sent to the model
    schema   = answer_schema()                             -> the JSON shape the model must return
    pred     = parse_reply(raw_text, question, passages)   -> what goes into answers.jsonl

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


def build_messages(question: Question, passages: list[Passage], corpus: Corpus) -> list[dict]:
    """Returns chat messages: [{"role": "system", "content": ...}, {"role": "user", "content": ...}]."""
    messages = []
    system_prompt = """You are a helpful assistant answering questions about Indian financial regulations and internal policies. Use only the provided passages; never rely on external knowledge.
Instructions:
1. Passages follow `[passage_id][effective date] text`. Use `passage_id` for citations.
2. If the passages don't contain the answer, return `status: "not_in_corpus"` with no citations. Never infer, fabricate, or cite passages you were not given.
3. Answer clearly and concisely, strictly following the answer schema. State only facts that appear in your quote.
4. Each quote must be one contiguous span copied exactly from the cited passage (one or more consecutive sentences) that contains every key fact in your answer. Never paraphrase, join separate fragments, or drop qualifying details. Add a second citation only if its quote independently supports the entire answer.
5. For conflicting information, use the version in force on the question's "as of" date. Check the passage's effective date and any amendment dates written in the passage text (e.g. "w.e.f.").
"""
    messages.append({"role": "system", "content": system_prompt})
    user_prompt = f"Question: {question.question}\nAs of: {question.as_of}\n\nPassages:\n"
    for passage in passages:
        user_prompt += f"- [{passage.passage_id}][effective {corpus.doc_of(passage.passage_id).effective_date}] {passage.text}\n"
    messages.append({"role": "user", "content": user_prompt})
    return messages


def answer_schema() -> dict | None:
    """Return a JSON Schema the model's reply must match (structured outputs, strict mode).

    Strict mode needs: "type": "object", every property listed in "required", and
    "additionalProperties": false on every object (including the citation items).
    Return None from here instead if you want to try plain JSON prompting without a schema.
    """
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
                        "passage_id": {"type": "string"},
                        "quote": {"type": "string"},
                    },
                    "required": ["passage_id", "quote"],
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


def parse_reply(raw: str, question: Question, passages: list[Passage], corpus: Corpus) -> Prediction:
    """Turns the model's raw text into a Prediction. Never raises: returns a safe Prediction instead.

    Rules:
    - Reply isn't valid JSON / doesn't match the schema -> refuse, reason in `note`.
    - Model refuses -> keep its status and wording, but strip any citations it attached.
    - Model answers -> keep only citations that point at a passage it was given AND whose quote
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

    by_id = {p.passage_id: p for p in passages}
    citations: list[Citation] = []
    dropped: list[str] = []
    seen: set[tuple[str, str]] = set()

    for c in reply.citations:
        passage = by_id.get(c.passage_id)
        if passage is None:
            dropped.append(f"{c.passage_id}: not one of the passages given")
            continue
        if not norm(c.quote) or norm(c.quote) not in norm(passage.text):
            dropped.append(f"{c.passage_id}: quote not found in passage")
            continue
        key = (c.passage_id, norm(c.quote))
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
