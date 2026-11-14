# Experiment log

Dated entries, newest last. Every run is logged, including failed ones and dead ends.
Raw outputs live in `results/raw/` under the run id.

## 2026-11-12

- Read the brief, rubric, grader, freshness contract and submission schema.
- Dev set: 146 questions (119 answered, 21 not_permitted, 6 not_in_corpus). Every answerable dev
  question has exactly one gold passage.
- Corpus: 34 documents, 391 passages (117–1,437 characters, median 393). Roles: public 25, ops 3,
  legal 6. Role ordering public < ops < legal, same as the grader.
- Project scaffold (packaging, loaders, schemas, CLI, test harness) written with a coding agent
  (Claude) and reviewed by me. Retrieval, metrics, prompts and design decisions are written by me.
- Next: implement recall@k / MRR and the TF-IDF baseline; run the first retrieval eval.

## 2026-11-13

- Implemented recall@k and MRR metrics at passage and document levels, and the TF-IDF baseline.
- The TF-IDF baseline uses a `TfidfVectorizer` to vectorize the passages and queries, and computes cosine similarity to rank passages for each query. The retrieval results are filtered based on the role of the user and the role of the document.

#### Observations from the first retrieval eval:

- Run: `retrieval-tfidf-20261113T112946Z` (rows and summary in `results/raw/`). Scored on the 119 answerable dev questions; refusal questions have no gold passage and are excluded.
- Metric choices: recall@k counts distinct gold ids within the top k, and both metrics raise on an empty gold set, so refusal questions can't slip into the averages unnoticed.
- Small slices: contradiction_detection has 8 questions and internal_policy 2, so a single question moves those scores by 12.5 and 50 points. Watching them, not tuning on them.
- Budget link: passages are ~100 tokens at the median, so only ~5–6 fit the reference input budget (~1,005 tokens per question). Recall@5 (0.924) is the number that matters for generation, not recall@20.
- The retriever always returns k hits, even when scores are near zero. A low top score may be a useful signal for refusing out-of-corpus questions later.

#### Numbers:

- At document level it’s nearly perfect: MRR 0.979, and recall@20 is 1.0. The right document is almost always ranked first.
- At passage level it’s weaker: recall@1 is 0.647 and MRR 0.753, although recall@5 is 0.924 and recall@20 is 0.992.
- 9 questions where the right passage missed the top 5. In all 9, the top result came from the correct document. The gold passage sat at rank 7–20, beneath sibling sections that share most of its vocabulary.
- Ranking is the problem, not finding, hence, a reranker with cross-encoders might help.
- Temporal questions already have recall@3 = 1.0, yet they are where the published reference attempt scored worst on answer correctness (0.71; their calibration run, not my measurement). Fix here would be choosing the version in force on the date and prompting for it.

### Failure taxonomy (first entries, from reading the misses)

- `indiafinbench_NUM_107` (gold never in the top 20): vocabulary mismatch. The question asks when records
  may be "destroyed"; the gold passage (Regulation 19(2)) says records are "preserved for a minimum period of
  five years". The only shared content word is "records", while "investment adviser / advice" matches many
  other sections of the same regulation. Keyword search can't connect destroy and preserve; dense or hybrid
  retrieval (Embeddings + BM25), or query rewriting, should.
- `indiafinbench_REG_167` (gold at rank 20): the domain phrase outweighs the specific ask. "credit rating
  agency" appears in almost every passage of this regulation but is rare across the corpus, so its IDF is
  high, and short passages that repeat it 2–4 times (Regulations 5(l), 9(e), 16(2)) outrank the long gold
  passage (Regulation 4), whose score is diluted by its list of categories. BM25's term-frequency saturation
  may reduce the repetition effect, but its length normalisation also penalises the long gold passage, so
  measure rather than assume. A reranker, which reads "eligible categories of promoters" against the list
  itself, is the more likely fix. Stemming won't separate them: "promoters" would match "promoted" in the
  gold but also "promoter" in the wrong hits.
- Pattern across all 9 misses: right document, wrong section. Retrieval fixes should target ranking within
  a document.

### Next

- Next (Sat Nov 14): an end-to-end baseline before improving retrieval. Set a hard spend limit on the API
  key, send the top-5 TF-IDF passages to the model with one prompt and a structured JSON output (status,
  answer, citations), run all 146 dev questions, and score with `grader.py --no-judge`, then with the judge.
  BM25, hybrid search and a reranker come after, one change at a time, measured against those numbers.

## 2026-11-14

### Model choice (details in DECISIONS.md, decision 1)

- Checked OpenAI's current models before writing any generation code. `gpt-5-mini-2025-08-07` (the
  reference model) shuts down on 11 Dec 2026, four days after the deadline and during review, so I'm not
  building on it.
- `gpt-4.1-mini` is ruled out as the generator because it is the grader's judge (self-preference risk).
  `gpt-6-luna` is ruled out for now: not named mini/nano and only an alias, no dated snapshot.
- The cost bar is in tokens (about 1,005 in / 743 out per question, reasoning tokens count as output),
  so high reasoning effort works against it. Plan: compare `gpt-5.4-mini-2026-03-17` at reasoning none
  and low, and `gpt-5.4-nano-2026-03-17` at none, on all 146 dev questions with the same prompt.
  Prices from the official model pages, read today: mini $0.75 / $4.50, nano $0.20 / $1.25 per 1M tokens.

### Generation pipeline

- Written with the coding agent (Claude), reviewed by me: the model client (`llm.py`: retries with
  backoff, per-call tokens, reasoning tokens and cost, no default prices), `prices.py`, the pipeline and
  per-question trace, and the `answer-eval`, `grade` and `compare` commands, with tests that run the whole
  path through the official grader using a fake model.
- Written by me: the prompt and how passages are shown (`build_messages`), the strict JSON answer schema,
  the model-reply pydantic models, and quote normalisation matching the grader (NFKC, soft hyphens,
  whitespace, case).
- `parse_reply` rules, written together with the agent after a review of my first version:
  - invalid JSON or schema mismatch -> refuse, with the reason kept in an internal `note` field;
  - a refusal never keeps citations (the grader fails refusals that have them);
  - invalid citations (passage not given, or quote not in the passage) are dropped one at a time instead
    of throwing away the whole answer; if none survive, refuse;
  - refusals always carry a plain user-facing sentence, never an error message. An empty refusal leaves
    the grader's fabrication check incomplete, and the judge reads this text on out-of-corpus questions.
- Prompt choices for the baseline:
  - each passage is shown as `[passage_id][effective date] text`, plus the question's as-of date, since
    temporal questions need dates and the passage id is what the grader checks as `section`;
  - no instruction about "not_permitted": the retriever only returns passages the requester may see,
    so the model has nothing to base that judgment on and would only guess. Expect role-blocked
    questions to come back as not_in_corpus until the Nov 20 work.
  - rough size: about 870 input tokens before the schema is added, close to the 1,005 bar. Shorter
    passage labels and a tighter system prompt are levers to test later, one at a time.
- Tests: 31 passing, including 9 for the `parse_reply` rules.

### Runs

- `answers-dev-gpt-5.4-mini-2026-03-17-none-tfidfk5-20261114T153719Z`: smoke test, 5 questions. All 5
  failed with HTTP 429 (no API credit left); $0 spent. Kept as a failed run. Errors were recorded as
  errors, not counted as refusals, which is what I wanted.
- The client was retrying that 429 four times per question (36 s for 5 questions), but running out of
  credit never fixes itself on retry. It now fails on the first attempt for that error; normal 429 rate
  limits are still retried. Topped up the credit and re-ran.

### Next

- Read the five replies from the re-run smoke test (tokens per question, cost, any dropped citations),
  then run the three-way model comparison on all 146 dev questions, grade each with the judge, and fill
  in decision 1 with the numbers.
