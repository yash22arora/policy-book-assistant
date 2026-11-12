"""Loading the corpus and question files, and writing JSONL results."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

from pydantic import BaseModel

from policybook import config
from policybook.schemas import DocMeta, Passage, Question


def read_jsonl(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{line_no}: invalid JSON") from e


def write_jsonl(path: Path, rows: Iterable[BaseModel | dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            obj = row.model_dump(mode="json") if isinstance(row, BaseModel) else row
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
            n += 1
    return n


@dataclass
class Corpus:
    docs: dict[str, DocMeta]  # doc_id -> metadata
    passages: list[Passage]  # in file order
    by_id: dict[str, Passage]  # passage_id -> passage

    def doc_of(self, passage_id: str) -> DocMeta:
        return self.docs[self.by_id[passage_id].doc_id]


def load_corpus(corpus_dir: Path | None = None) -> Corpus:
    corpus_dir = corpus_dir or config.corpus_dir()
    docs = {
        m.doc_id: m
        for m in (DocMeta.model_validate(r) for r in read_jsonl(corpus_dir / "manifest.jsonl"))
    }
    passages = [Passage.model_validate(r) for r in read_jsonl(corpus_dir / "passages.jsonl")]

    unknown = {p.doc_id for p in passages} - docs.keys()
    if unknown:
        raise ValueError(f"passages reference docs missing from the manifest: {sorted(unknown)[:5]}")

    by_id = {p.passage_id: p for p in passages}
    if len(by_id) != len(passages):
        raise ValueError("duplicate passage_id in passages.jsonl")
    return Corpus(docs=docs, passages=passages, by_id=by_id)


def load_questions(path: Path) -> list[Question]:
    return [Question.model_validate(r) for r in read_jsonl(path)]
