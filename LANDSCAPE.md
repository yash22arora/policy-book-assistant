# Landscape

What exists for "answer from our documents, with citations and access control", what I tried, what I kept,
and why. The run ids behind every number are in `EXPERIMENT_LOG.md`.

Two constraints set most of these choices. Review runs on a CPU-only Linux box whose only network access is
the model gateway, and every model I control has to be budget class. So anything hosted, other than the
answer model, was out before measuring.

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

| Tried | Result (recall@5 dev / reworded, unless noted) | Why dropped |
| --- | --- | --- |
| BM25 (own implementation) | 0.916 | Within 1–2 questions of TF-IDF everywhere |
| `BAAI/bge-small-en-v1.5`, `bge-base-en-v1.5`, `mixedbread-ai/mxbai-embed-large-v1` | 0.832 / 0.575, 0.840 / 0.600, 0.866 / 0.600 | All below snowflake. The largest one was slower and no better. |
| Hybrid BM25 + dense with reciprocal rank fusion (Cormack et al., 2009) | 0.874 | Fusion rewards agreement, so the weak side dragged good hits down (one fell from #1 to #23). It also can't produce the full-corpus scores the access check needs. |
| Cross-encoder `Xenova/ms-marco-MiniLM-L-6-v2` over the top 20 | 0.891; answers 0.840 | Prefers "same topic" over "has the number" |
| `jinaai/jina-reranker-v1-turbo-en` | 0.916, 0.25 s per question | Fast, but no better than BM25 |
| `BAAI/bge-reranker-base` | 0.924, 1.5 s per question | Same recall as TF-IDF, nearly as slow as m3 |
| **`BAAI/bge-reranker-v2-m3` (int8)** | **0.966** (top 20), 0.950 (top 10); answers 0.882 twice | The one real quality win. About 1.9 s of CPU per question gave a p95 of 25.6 s at concurrency 12 on an M1 Air, against a 10.8 s bar. It's a setting (`RERANK_MODEL`) if the review box is much bigger (DECISIONS #1). |
| ColBERT late interaction (Khattab & Zaharia, 2020): `answerai-colbert-small-v1`, `colbertv2.0` | Best 0.857 / 0.600 | Below TF-IDF on dev and below snowflake on reworded questions, in every variant |
| Medium reasoning | Answers 103.5 vs 104.3 correct (4 runs) | Fixed the arithmetic, then dropped conditions elsewhere; p95 up to 10.7 s |
| A `working` scratchpad field | -1.5 correct | The explanation moved out of the answer |

## Considered, not built

| Option | Why not |
| --- | --- |
| Hosted rerankers and embeddings (Cohere, Voyage, Jina API) | Not reachable from the review box: its only network access is the model gateway. |
| Using the answer model as a reranker | About 1,000 extra input tokens per question, against a bar of 1,005 for the whole question. |
| LangChain, LlamaIndex, Haystack | The corpus arrives already split into passages (391 of them), and the pipeline is one retrieval step and one model call. The access check also needs every passage's score *before* role filtering, which these frameworks' retrievers hide. Not measured; I judged the wrapping wasn't worth it. |
| Vector databases (FAISS, Chroma, Qdrant, pgvector) | 391 vectors fit in memory, and the whole search, embedding the question included, takes about 60 ms on a CPU. An index would add a service and a sync step and gain nothing at this size. |
| Managed enterprise search with document permissions (Azure AI Search, Vertex AI Search, Amazon Kendra) | It's the closest real product, and permission filtering is built in. Ruled out because the reviewer has to rebuild everything from a script on a plain Linux box. Their permission filter also works at search time, so saying "not permitted" instead of "not found" would still need custom work. |
| OpenAI file search / hosted vector stores | It would mean uploading the corpus to the provider, the gateway may not offer it, and it hides retrieval scores. |
| RAG evaluation frameworks (RAGAS, TruLens, DeepEval) | Their judge prompts differ from the published rubric. Optimising for them could move me away from the score that counts. |
| `tiktoken` for counting tokens | The token bar is measured from the provider's own usage numbers, which every run records. tiktoken would only estimate prompt size before a call. Worth adding if prompts ever need trimming on the fly. |
| Tracing tools (Langfuse and similar) | Every request already writes a JSON line with hits, tokens, cost, latency and the raw reply. |

## Ideas and data I relied on

- **IndiaFinBench** (CC BY 4.0): the regulator layer and the dev questions. Its temporal and contradiction
  slices are why version handling and the question date got the most work.
- **Reciprocal rank fusion** (Cormack, Clarke & Büttcher, 2009), **cross-encoder reranking** (Nogueira &
  Cho, 2019) and **ColBERT** (Khattab & Zaharia, 2020): each tried and measured above.
- **Refusing on access before the model is called.** I scored the full corpus, checked whether the best
  match was blocked, and refused without calling the model. The reference pipeline's 0.9048 suggests it used
  the same idea. Mine came out at the same 19/21.
