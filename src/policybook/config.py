"""Paths and settings, read from environment variables with sensible defaults."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
REFERENCES_DIR = REPO_ROOT / "vendor" / "hiring-problems" / "references" / "OP-05"
RESULTS_DIR = REPO_ROOT / "results"
RAW_DIR = RESULTS_DIR / "raw"


def corpus_dir() -> Path:
    """The corpus is an input, not a constant: the reviewer swaps it via CORPUS_DIR."""
    return Path(os.environ.get("CORPUS_DIR", REFERENCES_DIR / "corpus"))


def dev_questions_path() -> Path:
    return REFERENCES_DIR / "questions_dev.jsonl"


def heldout_questions_path() -> Path:
    return REFERENCES_DIR / "questions_heldout.jsonl"
