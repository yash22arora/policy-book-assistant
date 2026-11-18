# Landscape

What exists for "answer from our documents, with citations and access control", what I tried, what I kept,
and why. The run ids behind every number are in `EXPERIMENT_LOG.md`. Two constraints set most choices: review
runs on a CPU-only box that can only reach the model gateway, and every model I control must be budget class.

## Kept

| Component | What | Why |
| --- | --- | --- |
| Keyword retrieval | TF-IDF (scikit-learn) | Recall@5 0.924 on dev, about 1 ms per question, and it scores every passage, which the access check needs. Nothing beat it on dev wording. |
| Embeddings | `snowflake/snowflake-arctic-embed-m` via fastembed (ONNX, CPU) | The best of four embedders on dev (0.882) and on reworded questions (0.700). It fills the sixth slot. Cached per passage, so an update only embeds what changed. |
| Answer model | `gpt-5.4-mini-2026-03-17`, reasoning none, temperature 0 | The newest dated mini snapshot. Nano missed coverage (0.81), low reasoning was within noise, and medium was net -0.8 correct. |
| Output format | Strict JSON schema (structured outputs), labels as an enum | The model can only cite passages it was shown, and every reply parses. |
| Service | FastAPI + uvicorn | Small, typed, and easy to test without a model. |
| Grading | The published `grader.py`, plus my free retrieval and access evals | The official grader is the yardstick, so I didn't add a second one that could disagree with it. |

## Tried and dropped

Recall@5 on dev / on 40 reworded questions, unless noted.

| Tried | Result | Why dropped |
| --- | --- | --- |
| BM25 (own implementation) | 0.916 | Within 1–2 questions of TF-IDF everywhere |
| `bge-small`, `bge-base`, `mxbai-embed-large` | 0.832–0.866 / 0.575–0.600 | All below snowflake |
| Hybrid with reciprocal rank fusion (Cormack et al., 2009) | 0.874 | Fusion rewards agreement, so the weaker side dragged good hits down. It also has no full-corpus scores for the access check. |
| Cross-encoders: MiniLM-L-6, jina turbo, bge-reranker-base | 0.891–0.924 | No better than TF-IDF or BM25; bge-base took 1.5 s per question |
| **`bge-reranker-v2-m3` (int8)** | **0.966**; answers 0.882 twice | The one real quality win. p95 was 25.6 s at concurrency 12 on CPU, against a 10.8 s bar. Kept as a setting for a bigger box (DECISIONS #1). |
| ColBERT (Khattab & Zaharia, 2020), small and v2 | Best 0.857 / 0.600 | Below TF-IDF on dev and below snowflake on reworded questions |
| Medium reasoning; a `working` scratchpad field | -0.8 and -1.5 correct | Fixed arithmetic, but answers dropped conditions elsewhere |

## Considered, not built

| Option | Why not |
| --- | --- |
| Hosted rerankers or embeddings (Cohere, Voyage, Jina API) | Not reachable from the review box |
| LangChain, LlamaIndex, Haystack | The corpus comes pre-split, and the pipeline is one search and one model call. The access check needs every passage's score before role filtering, which these hide. Not measured; I judged them not worth the wrapping. |
| Vector databases (FAISS, Chroma, Qdrant, pgvector) | 391 vectors fit in memory, and a whole search takes about 60 ms. An index adds a service and gains nothing at this size. |
| Managed search with permissions (Azure AI Search, Vertex AI Search, Kendra) | Can't be rebuilt from a script on the review box. Their search-time filtering would still need custom work to say "not permitted" instead of "not found". |
| OpenAI file search | Uploads the corpus to the provider, may not be on the gateway, and hides retrieval scores |
| RAGAS, TruLens, DeepEval | Different judge prompts from the published rubric, so I'd be optimising the wrong score |
| `tiktoken` | Token use is measured from the provider's own usage numbers. tiktoken would only estimate it before a call. |
| Langfuse and similar tracing | Every request already writes a JSON trace line |

**Data:** IndiaFinBench (CC BY 4.0). Its temporal and contradiction slices are why version handling and the
question date got the most work. **Access check:** scoring the whole corpus and refusing before the model
when the best match is blocked. The reference pipeline's 0.9048 suggests the same idea; mine came out at the
same 19/21.
