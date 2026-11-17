"""Builds our synthetic update pack into two corpus directories, the way the reviewer's freshness run works.

    uv run policybook freshness-pack            # writes .cache/freshness/{v1,v2}/ and their question files

v1 = the published corpus + the pack's `base` documents. v2 = v1 + the `update` documents (a superseding
version, an amendment, a withdrawal notice). Same manifest / passages / text layout as the published corpus,
so the service and the grader read them through CORPUS_DIR exactly as they will read the real pack.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

from policybook import config
from policybook.data import read_jsonl, write_jsonl

PACK_PATH = config.REPO_ROOT / "data" / "freshness" / "pack.json"
OUT_DIR = config.REPO_ROOT / ".cache" / "freshness"


def split_passages(doc_id: str, text: str) -> list[dict]:
    """The intro (before the first '## ') is section 0, then one passage per '## ' section."""
    chunks = [c.strip() for c in ("\n" + text).split("\n## ")]
    parts = [chunks[0]] + ["## " + c for c in chunks[1:]]
    return [{"passage_id": f"{doc_id}#s{i:05d}", "doc_id": doc_id, "text": p} for i, p in enumerate(parts) if p]


def _add_docs(corpus_dir: Path, docs: list[dict]) -> None:
    manifest = list(read_jsonl(corpus_dir / "manifest.jsonl"))
    passages = list(read_jsonl(corpus_dir / "passages.jsonl"))
    for d in docs:
        text_path = f"text/{d['doc_id']}.txt"
        (corpus_dir / text_path).write_text(d["text"], encoding="utf-8")
        manifest.append({"doc_id": d["doc_id"], "title": d["title"], "source_url": "synthetic://policybook-freshness-pack",
                         "effective_date": d["effective_date"], "supersedes": d["supersedes"], "role": d["role"],
                         "text_path": text_path, "sha256": hashlib.sha256(d["text"].encode("utf-8")).hexdigest()})
        passages.extend(split_passages(d["doc_id"], d["text"]))
    write_jsonl(corpus_dir / "manifest.jsonl", manifest)
    write_jsonl(corpus_dir / "passages.jsonl", passages)


def _questions(pack: dict, version: str) -> list[dict]:
    rows = []
    for q in pack["questions"]:
        v = q[version]
        row = {k: q[k] for k in ("id", "question", "role", "as_of", "tags")}
        row.update(expected_status=v["expected_status"], gold_answer=v["gold_answer"])
        row["gold_citations"] = [{"doc_id": c["doc_id"], "section": f"{c['doc_id']}#s{c['section']:05d}"}
                                 for c in v.get("gold_citations", [])]
        rows.append(row)
    return rows


def build(out_dir: Path = OUT_DIR, source: Path | None = None) -> dict[str, Path]:
    pack = json.loads(PACK_PATH.read_text(encoding="utf-8"))
    source = source or config.REFERENCES_DIR / "corpus"
    paths = {}
    for version, extra in (("v1", pack["base"]), ("v2", pack["base"] + pack["update"])):
        target = out_dir / version
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(source, target)
        _add_docs(target, extra)
        write_jsonl(out_dir / f"questions_{version}.jsonl", _questions(pack, version))
        paths[version] = target
    return paths
