"""Local embedding and reranker models (fastembed, ONNX on CPU: no API cost, no GPU, no gateway).

Plumbing only: load a model, turn text into vectors or relevance scores, cache passage vectors on disk.
How those vectors and scores are used to rank passages is the retrievers' job (dense.py, rerank.py).

Models download once from Hugging Face into `.cache/models` in the repo on first use (needs internet).
Kept in the repo (gitignored) rather than fastembed's temp-folder default, which the OS can clear.
For the submission each model must be pinned: `fingerprint()` hashes the downloaded model files, so a
run can record exactly which weights it used.
"""

from __future__ import annotations

import hashlib
import os
import threading
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

from policybook import config

# Chosen 2026-11-17: best of four on dev and on reworded questions (EXPERIMENT_LOG). Override with EMBED_MODEL.
DEFAULT_EMBED_MODEL = "snowflake/snowflake-arctic-embed-m"  # 768-dim, ~0.43 GB, needs a query prefix
DEFAULT_RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"  # cross-encoder, ~80 MB; override with RERANK_MODEL
CACHE_DIR = config.REPO_ROOT / ".cache" / "embeddings"
# Query instructions the model card requires for short query -> passage retrieval. Matched by substring.
# bge v1.5 is left out on purpose: its card says the instruction is optional, and on the dev set it was a
# wash (bge-small slightly worse with it, bge-base slightly better in hybrid).
_RETRIEVAL_INSTRUCTION = "Represent this sentence for searching relevant passages: "
QUERY_PREFIXES = {
    "snowflake-arctic-embed": _RETRIEVAL_INSTRUCTION,
    "mxbai-embed-large-v1": _RETRIEVAL_INSTRUCTION,
}
MODELS_DIR = config.REPO_ROOT / ".cache" / "models"
EMBED_BATCH = 16  # passages per embedding call; bounds peak memory on small boxes


class EmbedBackend(Protocol):
    def embed(self, texts: Sequence[str]): ...
    def query_embed(self, text: str): ...


class RerankBackend(Protocol):
    def rerank(self, query: str, documents: Sequence[str]): ...


def _model_dir_fingerprint(model) -> str | None:
    """sha256 over the model's files, or None if we can't find them (e.g. a test fake)."""
    path = getattr(getattr(model, "model", None), "_model_dir", None) or getattr(model, "_model_dir", None)
    if not path or not Path(path).exists():
        return None
    h = hashlib.sha256()
    for f in sorted(Path(path).rglob("*")):
        if f.is_file():
            h.update(f.relative_to(path).as_posix().encode())
            h.update(f.read_bytes())
    return h.hexdigest()[:16]


class Embedder:
    """Text -> L2-normalised vectors. Passage vectors are cached on disk per (model, texts)."""

    def __init__(self, model_name: str | None = None, backend: EmbedBackend | None = None,
                 cache_dir: Path | None = CACHE_DIR) -> None:
        model_name = model_name or os.environ.get("EMBED_MODEL") or DEFAULT_EMBED_MODEL
        self.model_name = model_name
        if backend is None:
            from fastembed import TextEmbedding  # imported lazily: heavy, and tests use fakes

            backend = TextEmbedding(model_name, cache_dir=str(MODELS_DIR))
        self.backend = backend
        self.cache_dir = cache_dir

    @staticmethod
    def _normalise(m: np.ndarray) -> np.ndarray:
        m = np.asarray(m, dtype=np.float32)
        norms = np.linalg.norm(m, axis=-1, keepdims=True)
        return m / np.where(norms == 0, 1, norms)

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray:
        """Shape (len(texts), dim). Cached per passage text, so after a corpus update only new or changed
        passages are embedded. Vectors are looked up by the current texts only, so a removed or edited
        passage can never come back from the cache."""
        keys = [hashlib.sha256(t.encode("utf-8")).hexdigest()[:24] for t in texts]
        store: dict[str, np.ndarray] = {}
        path = self.cache_dir / f"{self.model_name.replace('/', '__')}-passages.npz" if self.cache_dir else None
        if path and path.exists():
            with np.load(path) as z:
                store = dict(zip(z["keys"].tolist(), z["vectors"]))
        missing = [i for i, k in enumerate(keys) if k not in store]
        seeded = False
        if missing and path:
            # Older caches stored one file per exact corpus. Reuse one if it matches, instead of re-embedding.
            legacy_key = hashlib.sha256(("\n\x00".join(texts) + self.model_name).encode()).hexdigest()[:16]
            legacy = self.cache_dir / f"{self.model_name.replace('/', '__')}-{legacy_key}.npy"
            if legacy.exists():
                store.update(zip(keys, np.load(legacy)))
                missing, seeded = [i for i, k in enumerate(keys) if k not in store], True
        if missing or seeded:
            if missing:
                # Small batches: one big batch of ~400 passages was OOM-killed on a 4 GB Linux box.
                new = self._normalise(np.array(list(self._embed_batched([texts[i] for i in missing]))))
                store.update({keys[i]: v for i, v in zip(missing, new)})
            if path:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".tmp.npz")
                np.savez(tmp, keys=np.array(list(store)), vectors=np.stack(list(store.values())))
                tmp.replace(path)  # never leave a half-written cache behind
        self.last_embedded = len(missing)  # how many passages this call actually embedded (indexing cost)
        return np.stack([store[k] for k in keys]).astype(np.float32)

    def _embed_batched(self, texts: list[str], batch_size: int = EMBED_BATCH):
        for start in range(0, len(texts), batch_size):
            yield from self.backend.embed(texts[start:start + batch_size])

    def encode_query(self, text: str) -> np.ndarray:
        """Shape (dim,). Adds the model's query instruction where its model card asks for one.

        fastembed's query_embed adds nothing for these models, so it has to happen here. Passages get
        no prefix, so the passage cache is unaffected.
        """
        prefix = next((p for name, p in QUERY_PREFIXES.items() if name in self.model_name), "")
        return self._normalise(np.array(list(self.backend.query_embed(prefix + text)))[0])

    def fingerprint(self) -> str | None:
        return _model_dir_fingerprint(self.backend)


class CrossEncoder:
    """(query, passage) pairs -> relevance scores. Higher means more relevant; not a probability."""

    def __init__(self, model_name: str | None = None, backend: RerankBackend | None = None) -> None:
        model_name = model_name or os.environ.get("RERANK_MODEL") or DEFAULT_RERANK_MODEL
        self.model_name = model_name
        # Threads ONNX may use per call (RERANK_THREADS; empty = onnxruntime's default, all cores).
        self.threads = int(os.environ["RERANK_THREADS"]) if os.environ.get("RERANK_THREADS") else None
        if backend is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            backend = TextCrossEncoder(model_name, cache_dir=str(MODELS_DIR), threads=self.threads)
        self.backend = backend
        # One scoring call at a time. Each call already uses every core it's given, so concurrent calls
        # only fight over the same cores (measured: 12 in flight was far slower than 12 queued).
        self._lock = threading.Lock()

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        with self._lock:
            return [float(s) for s in self.backend.rerank(query, list(texts))]

    def fingerprint(self) -> str | None:
        return _model_dir_fingerprint(self.backend)
