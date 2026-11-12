import pytest

from policybook import config
from policybook.data import load_corpus


@pytest.fixture(scope="session")
def corpus():
    if not (config.corpus_dir() / "manifest.jsonl").exists():
        pytest.skip("corpus missing: run ./scripts/fetch_references.sh")
    return load_corpus()
