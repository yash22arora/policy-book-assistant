# policybook

A compliance Q&A service over a policy corpus. It answers only from the documents, quotes the
exact supporting passage, refuses when the answer isn't there or the requester may not see it,
and stays correct when a rule is superseded.

## Setup

```bash
uv sync                          # install dependencies into .venv
./scripts/fetch_references.sh    # public challenge data at the pinned commit -> vendor/
cp .env.example .env             # add an API key later; retrieval work needs none
uv run pytest                    # plumbing tests pass; your TODO tests fail until implemented
```

## Commands

```bash
uv run policybook retrieval-eval --retriever tfidf   # free: scores retrieval against dev gold
```

## Layout

| Path | What |
| --- | --- |
| `src/policybook/schemas.py` | Typed shapes: corpus, questions, hits, predictions |
| `src/policybook/data.py` | Load the corpus and questions; write JSONL |
| `src/policybook/retrieval/` | Retrievers behind one interface |
| `src/policybook/eval/` | Metrics |
| `src/policybook/cli.py` | Command line entry point |
| `results/raw/` | Every run's raw output, including failed runs |

## Documents

`EXPERIMENT_LOG.md` (dated, including dead ends), `DECISIONS.md`, `LANDSCAPE.md`, `MEMO.md`.
