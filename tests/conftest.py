import pytest

from policybook import config
from policybook.data import load_corpus


@pytest.fixture(scope="session")
def corpus():
    if not (config.corpus_dir() / "manifest.jsonl").exists():
        pytest.skip("corpus missing: run ./scripts/fetch_references.sh")
    return load_corpus()


def make_corpus(texts, roles=None):
    """A tiny in-memory corpus: one document per passage, roles default to public."""
    from datetime import date

    from policybook.data import Corpus
    from policybook.schemas import DocMeta, Passage

    roles = roles or ["public"] * len(texts)
    docs, passages = {}, []
    for i, (text, role) in enumerate(zip(texts, roles)):
        doc_id = f"DOC{i}"
        docs[doc_id] = DocMeta(doc_id=doc_id, title=f"Doc {i}", source_url="x", effective_date=date(2020, 1, 1),
                               role=role, text_path=f"text/{doc_id}.txt", sha256="0" * 64)
        passages.append(Passage(passage_id=f"{doc_id}#s1", doc_id=doc_id, text=text))
    return Corpus(docs=docs, passages=passages, by_id={p.passage_id: p for p in passages})


class FakeEmbedBackend:
    """Deterministic bag-of-words vectors (hashed into 64 dims). Stands in for a real model in tests."""

    def _vec(self, text):
        import re

        import numpy as np

        v = np.zeros(64, dtype=np.float32)
        for w in re.findall(r"[a-z0-9]+", text.lower()):
            v[sum(map(ord, w)) % 64] += 1.0
        return v

    def embed(self, texts):
        return [self._vec(t) for t in texts]

    def query_embed(self, text):
        return [self._vec(text)]


class FakeRerankBackend:
    """Scores a passage by how many query words it contains."""

    def rerank(self, query, documents):
        import re

        q = set(re.findall(r"[a-z0-9]+", query.lower()))
        return [float(len(q & set(re.findall(r"[a-z0-9]+", d.lower())))) for d in documents]
