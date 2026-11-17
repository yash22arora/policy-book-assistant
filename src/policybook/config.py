"""Paths and settings, read from environment variables with sensible defaults."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
REFERENCES_DIR = REPO_ROOT / "vendor" / "hiring-problems" / "references" / "OP-05"
RESULTS_DIR = REPO_ROOT / "results"
RAW_DIR = RESULTS_DIR / "raw"
GRADER_PATH = REFERENCES_DIR / "grader.py"

# What ships (decided 2026-11-17, EXPERIMENT_LOG and DECISIONS #5): TF-IDF's top 5 plus the embedder's best
# new passage, 6 passages to the model. The service and answer-eval default to these.
SHIPPING_MODEL = "gpt-5.4-mini-2026-03-17"  # reasoning effort none, temperature 0 (DECISIONS #1)
SHIPPING_RETRIEVER = "tfidf+dense"
SHIPPING_K = 6
SHIPPING_MIX_TFIDF_N = 5

# The public challenge repo commit every run used (scripts/fetch_references.sh pins the same one).
BENCHMARK_COMMIT = "d87699bb97de6504b33f681eed66918a4d433ba0"

# The grader's judge is fixed by the challenge (MODELS.md: OP-05 grader judge). Not ours to choose.
JUDGE_MODEL = "gpt-4.1-mini-2025-04-14"


def load_dotenv(path: Path | None = None) -> None:
    """Read KEY=VALUE lines from .env into the environment. Real environment variables win."""
    path = path or REPO_ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and value and key not in os.environ:
            os.environ[key] = value


def corpus_dir() -> Path:
    """The corpus is an input, not a constant: the reviewer swaps it via CORPUS_DIR."""
    return Path(os.environ.get("CORPUS_DIR", REFERENCES_DIR / "corpus"))


def dev_questions_path() -> Path:
    return REFERENCES_DIR / "questions_dev.jsonl"


def heldout_questions_path() -> Path:
    return REFERENCES_DIR / "questions_heldout.jsonl"
