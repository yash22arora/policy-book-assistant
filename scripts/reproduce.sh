#!/usr/bin/env bash
# Reproduce the OP-05 submission on a plain Linux box (no GPU).
#
#   ./scripts/reproduce.sh setup         install Python deps, fetch the pinned references, download the local
#                                        embedding model, warm the index (needs network; the only step that does)
#   ./scripts/reproduce.sh test          unit tests (no network, no API calls)
#   ./scripts/reproduce.sh serve         POST /ask and GET /healthz on $PORT, corpus from $CORPUS_DIR
#   ./scripts/reproduce.sh eval-dev      146 dev questions through the pipeline, graded with the official grader
#   ./scripts/reproduce.sh load-test [dev|heldout]
#                                        start the service and send a split to POST /ask at concurrency 12;
#                                        measures latency, tokens and cost (dev: also graded). Default dev.
#   ./scripts/reproduce.sh results       the submission's numbers: load-test dev, then results/manifest.json,
#                                        results/answers_dev.jsonl and results/answers.jsonl from that run
#   ./scripts/reproduce.sh freshness     build our synthetic update pack and run it before and after
#
# Model calls go to $LLM_BASE_URL with $LLM_API_KEY (both required for eval-*, load-test, freshness, serve).
# Defaults below are what the submission was measured with; any of them can be overridden from the environment.
set -euo pipefail
cd "$(dirname "$0")/.."

# A local .env (not part of the submission) fills in anything the environment doesn't already set.
if [ -f .env ]; then
  while IFS='=' read -r key value; do
    if [[ "$key" =~ ^[A-Z_][A-Z0-9_]*$ ]] && [ -n "$value" ] && [ -z "${!key:-}" ]; then
      export "$key=$value"
    fi
  done < .env
fi

export LLM_MODEL="${LLM_MODEL:-gpt-5.4-mini-2026-03-17}"
export LLM_REASONING_EFFORT="${LLM_REASONING_EFFORT:-none}"
export LLM_TEMPERATURE="${LLM_TEMPERATURE:-0}"
export PORT="${PORT:-8000}"

need_uv() {
  if ! command -v uv >/dev/null 2>&1; then
    echo "installing uv (Python package manager) for this user" >&2
    python3 -m pip install --user --quiet uv || curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
  fi
}

need_api() {
  : "${LLM_BASE_URL:?set LLM_BASE_URL (OpenAI-compatible, e.g. https://api.openai.com/v1)}"
  : "${LLM_API_KEY:?set LLM_API_KEY}"
}

pb() { uv run --frozen --no-sync policybook "$@"; }

wait_healthy() {
  for _ in $(seq 1 300); do
    curl -fs "localhost:$PORT/healthz" >/dev/null 2>&1 && return 0
    sleep 1
  done
  echo "service never became healthy" >&2
  return 1
}

case "${1:-}" in
  setup)
    need_uv
    uv sync --frozen
    ./scripts/fetch_references.sh
    # Download the embedding model and embed the corpus once, so serving needs no network beyond the gateway.
    uv run --frozen --no-sync python -c "
import time
from policybook import config
from policybook.data import load_corpus
from policybook.retrieval import REGISTRY
t = time.perf_counter()
r = REGISTRY[config.SHIPPING_RETRIEVER](load_corpus())
print(f'index ready in {time.perf_counter() - t:.1f} s ({len(r.corpus.passages)} passages)')
"
    ;;
  test)
    uv run --frozen --no-sync pytest -q
    ;;
  serve)
    need_api
    exec uv run --frozen --no-sync policybook serve
    ;;
  eval-dev)
    need_api
    pb answer-eval --split dev --concurrency 12 --tag reproduce
    pb grade --run latest --judge
    ;;
  load-test|results)
    need_api
    split="${2:-dev}"
    [ "$1" = results ] && split=dev
    run_id="loadtest-$split-c12-$(date -u +%Y%m%dT%H%M%SZ)"
    run_dir="results/raw/$run_id"
    mkdir -p "$run_dir"
    SERVICE_TRACE_PATH="$run_dir/service_trace.jsonl" uv run --frozen --no-sync policybook serve > "$run_dir/service.log" 2>&1 &
    svc=$!
    trap 'kill $svc 2>/dev/null || true' EXIT
    wait_healthy
    pb load-test --split "$split" --concurrency 12 --url "http://localhost:$PORT" --out "$run_dir" || true
    kill "$svc" 2>/dev/null || true
    if [ "$split" = dev ]; then
      pb grade --run "$run_id" --judge
    fi
    if [ "$1" = results ]; then
      pb manifest --final "$run_id"
    fi
    ;;
  freshness)
    need_api
    pb freshness-pack
    for v in v1 v2; do
      CORPUS_DIR=".cache/freshness/$v" pb answer-eval --questions ".cache/freshness/questions_$v.jsonl" --tag "fresh-$v"
      CORPUS_DIR=".cache/freshness/$v" pb grade --run latest --judge
    done
    ;;
  *)
    sed -n '2,19p' "$0"
    exit 2
    ;;
esac
