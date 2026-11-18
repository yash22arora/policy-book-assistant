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

uv run policybook answer-eval --limit 5               # smoke test: 5 dev questions end to end (API cost)
uv run policybook answer-eval                         # all 146 dev questions; prints tokens, p95, cost
uv run policybook grade --run <run_id>                # official grader, deterministic checks only (free)
uv run policybook grade --run <run_id> --judge        # plus the judge model (API cost)
uv run policybook compare <run_id> <run_id> ...       # side-by-side table against the bars
```

Model and reasoning effort come from `.env` (`LLM_MODEL`, `LLM_REASONING_EFFORT`) or
`--model` / `--reasoning`. Every run is saved under `results/raw/<run_id>/`.

## Layout

| Path | What |
| --- | --- |
| `src/policybook/schemas.py` | Typed shapes: corpus, questions, hits, predictions |
| `src/policybook/data.py` | Load the corpus and questions; write JSONL |
| `src/policybook/retrieval/` | Retrievers behind one interface |
| `src/policybook/eval/` | Metrics |
| `src/policybook/llm.py` | OpenAI-compatible client: retries, per-call tokens and cost |
| `src/policybook/prices.py` | Verified list prices for exact snapshots (no default price) |
| `src/policybook/generate.py` | Prompt, answer schema and reply parsing |
| `src/policybook/pipeline.py` | One question: retrieve, prompt, call, parse, trace |
| `src/policybook/answer_eval.py` | `answer-eval`, `grade`, `compare` commands |
| `src/policybook/cli.py` | Command line entry point |
| `results/raw/` | Every run's raw output, including failed runs |

## Documents

`EXPERIMENT_LOG.md` (dated, including dead ends), `DECISIONS.md`, `LANDSCAPE.md`, `MEMO.md`.

## Chat client (optional)

`client-cli/` is a small terminal chat that runs on top of the running service. It's for demos only:
setup doesn't install it, and it isn't part of the evaluated pipeline. The answer appears a few words at a
time, but that's only for show. The service sends back the whole answer, already checked, and the client
prints it gradually. See [`client-cli/README.md`](client-cli/README.md).

```bash
./scripts/reproduce.sh serve                              # terminal 1
cd client-cli && uv sync && uv run policybook-chat        # terminal 2
```

![The chat answering as public, refusing a legal-only question for public, then answering it as legal](client-cli/docs/chat.png)
