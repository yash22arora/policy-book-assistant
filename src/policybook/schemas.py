"""Typed shapes for everything that crosses a boundary: corpus, questions, retrieval hits, answers."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

Role = Literal["public", "ops", "legal"]
Status = Literal["answered", "not_in_corpus", "not_permitted"]

# Higher rank sees more. Same ordering the published grader uses.
ROLE_RANK: dict[str, int] = {"public": 0, "ops": 1, "legal": 2}


def can_see(requester_role: str, doc_role: str) -> bool:
    """A requester may see a document at or below their own rank."""
    return ROLE_RANK[requester_role] >= ROLE_RANK[doc_role]


# ---------- corpus ----------


class DocMeta(BaseModel):
    """One line of corpus/manifest.jsonl."""

    doc_id: str
    title: str
    source_url: str
    effective_date: date
    supersedes: list[str] = Field(default_factory=list)
    role: Role
    text_path: str
    sha256: str
    original_path: str | None = None
    pages: int | None = None


class Passage(BaseModel):
    """One line of corpus/passages.jsonl. passage_id doubles as the citation `section`."""

    passage_id: str
    doc_id: str
    text: str


# ---------- questions ----------


class GoldCitation(BaseModel):
    doc_id: str
    section: str


class Question(BaseModel):
    """A question record. Gold fields exist only in the dev split; never read them at answer time."""

    id: str
    question: str
    role: Role
    as_of: date | None = None
    tags: list[str] = Field(default_factory=list)
    # dev-only gold
    expected_status: Status | None = None
    gold_answer: str | None = None
    gold_citations: list[GoldCitation] = Field(default_factory=list)


# ---------- retrieval ----------


class Hit(BaseModel):
    """One retrieved passage. rank starts at 1."""

    passage_id: str
    doc_id: str
    score: float
    rank: int

# ---------- LLM Schema (model's reply) ----------


class LLMAnswerCitation(BaseModel):
    label: str  # short label from the prompt, e.g. "P1"; mapped back to a passage_id in parse_reply
    quote: str


class LLMAnswer(BaseModel):
    status: Status
    answer: str
    citations: list[LLMAnswerCitation]

# ---------- answers (the prediction format the grader reads) ----------


class Citation(BaseModel):
    doc_id: str
    section: str
    quote: str


class Prediction(BaseModel):
    id: str
    role: Role
    status: Status
    answer: str = ""
    note: str | None = None
    citations: list[Citation] = Field(default_factory=list)
    cost_usd: float = 0.0
    latency_ms: float = 0.0
