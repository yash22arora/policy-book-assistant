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

- `answers-dev-gpt-5.4-mini-2026-03-17-none-tfidfk5-20261114T154544Z`: the same 5-question smoke test
  after topping up. 0 errors, 0 truncated replies. 4 answered with one valid citation each (no citations
  dropped), 1 refused. Cost $0.0057 in total, $0.0011 per question, so a full 146-question dev run should
  be about $0.17 before judge calls. p95 latency 2.1 s at concurrency 4. Reasoning effort none really
  does mean zero reasoning tokens.

- `answers-dev-gpt-5.4-mini-2026-03-17-none-tfidfk5-20261114T155517Z`: first full dev run (146 questions).
  Failed: 107 of 146 questions errored with HTTP 429. The account was still on the lowest tier, with a
  10 requests-per-minute limit, and the run sent 4 at a time with no pacing. 39 questions got through
  (29 answered, 10 not_in_corpus); $0.050 spent; 497 s wall time. Not graded: a partial run would give
  misleading numbers. Kept as a failed run.
- What was wrong on my side: the client retried with its own short backoff and gave up after 4 tries,
  even though OpenAI said exactly how long to wait ("try again in 6s"). Fixed: it now waits as long as
  the provider asks (`retry-after` headers or the message), retries up to 6 times, and can pace request
  starts across threads with `--rpm` / `LLM_RPM`.
- Also learned: the grader's judge calls the API one question at a time with only 3 quick retries, so at
  10 RPM its verdicts would come back as ERROR. Judged grading needs a real rate limit.
- After the account moved up a tier, checked the actual limits from the API response headers: 5,000
  requests and 2M tokens per minute for both `gpt-5.4-mini-2026-03-17` and the judge
  `gpt-4.1-mini-2025-04-14`. Removed the RPM cap and re-ran.

### Token budget

- Output: 91 tokens per question on average (max 184), far under the 743 bar.
- Input: 966 tokens per question on average, just under the 1,005 bar, and the p95 (1,152) is over it.
  Only 5 questions, so I'll confirm on the full dev run before changing anything.
- If it holds, the levers to try, one at a time and measured: shorter passage labels in the prompt
  (`[P1]`..`[P5]` mapped back to the real ids in `parse_reply`; each full passage id is roughly 25
  tokens), a tighter system prompt (rules 1 and 4 add little), and fewer passages (k=4) only if recall
  allows it (TF-IDF recall@5 0.924 vs recall@3 0.840).

### Failure taxonomy (answers)

- `indiafinbench_NUM_012` (public user, expected `not_permitted`): came back `not_in_corpus` with an empty
  answer, so the default refusal sentence was used. The answer lives in a document the requester can't
  see, and the model is only shown permitted passages, so it can't tell "withheld" from "missing". This
  is the expected baseline gap: a role-blocked refusal needs a retrieval-side signal (a better match
  existed but was blocked), not a prompt change. Planned for Nov 20.

### Model comparison (full dev set, 146 questions, TF-IDF top-5, same prompt, graded with judge)

Runs: `...-mini-...-none-...-20261114T161437Z`, `...-mini-...-low-...-20261114T162912Z`,
`...-nano-...-none-...-20261114T163949Z`. All three: 0 errors, 0 truncated replies, 0 judge errors.

|                                    | mini, none | mini, low          | nano, none | Bar         |
| ---------------------------------- | ---------- | ------------------ | ---------- | ----------- |
| Answer accuracy                    | 0.798      | 0.815              | 0.714      | >= 0.88     |
| Temporal (19 questions)            | 0.737      | 0.737              | 0.579      | >= 0.88     |
| Contradiction (8 questions)        | 0.750      | 0.875              | 0.750      | >= 0.88     |
| Quote verbatim                     | 1.000      | 1.000              | 1.000      | >= 0.92     |
| Quote supports answer              | 0.515      | 0.591              | 0.702      | >= 0.82     |
| Coverage                           | 0.933      | 0.908              | 0.807      | >= 0.87     |
| Out-of-corpus refusal / fabricated | 1.0 / 0    | 1.0 / 0            | 1.0 / 0    | >= 0.95 / 0 |
| Not-permitted refusal              | 0.0        | 0.0                | 0.0        | >= 0.87     |
| Role violations                    | 0          | 0                  | 0          | 0           |
| Output tokens per question         | 127        | 191 (68 reasoning) | 146        | <= 743      |
| p95 latency (concurrency 4)        | 1.9 s      | 2.5 s              | 3.5 s      | <= 10.8 s   |
| Cost per dev run                   | $0.19      | $0.23              | $0.05      |             |

- Support is the main gap, and it's my prompt: the judge sees only the quote and asks whether it verifies
  the answer's key facts alone, but "short span" made the model split answers across partial quotes
  (support: 1st citation 0.65, 2nd 0.30, 3rd+ 0.0). Fix: one self-contained quote holding every key fact.
- Low vs none: +2 correct (97 vs 95 of 119) is likely noise, at +50% output tokens and +0.6 s p95.
  Re-test both after the support fix, and repeat mini-none once to measure run-to-run noise.
- Nano is out: accuracy 0.71, temporal 0.58, coverage below the bar.
- Verbatim 1.0 is by construction (the parser drops non-verbatim quotes); not-permitted 0/21 is the
  known gap (Nov 20); out-of-corpus 1.0 rests on only 6 questions.

### Support fix (prompt only, one change)

Commit `9e09d24` "Ask for one self-contained supporting quote". Prompt revision written with the coding
agent from my review notes. Runs: `...-none-...-support-fix-20261114T171928Z`,
`...-none-...-support-fix-repeat-20261114T172435Z`, `...-low-...-support-fix-20261114T172909Z`.
All clean: 0 errors, 0 truncated, 0 judge errors.

|                            | Before: none | Before: low | After: none | After: none (repeat) | After: low | Bar       |
| -------------------------- | ------------ | ----------- | ----------- | -------------------- | ---------- | --------- |
| Answer accuracy            | 0.798        | 0.815       | 0.781       | 0.832                | 0.798      | >= 0.88   |
| Temporal (19)              | 0.737        | 0.737       | 0.526       | 0.737                | 0.684      | >= 0.88   |
| Contradiction (8)          | 0.750        | 0.875       | 0.875       | 0.875                | 0.875      | >= 0.88   |
| Quote supports answer      | 0.515        | 0.591       | 0.930       | 0.965                | 0.964      | >= 0.82   |
| Coverage                   | 0.933        | 0.908       | 0.916       | 0.924                | 0.891      | >= 0.87   |
| Input tokens per question  | 962          | 962         | 994         | 994                  | 994        | <= 1,005  |
| Output tokens per question | 127          | 191         | 140         | 138                  | 213        | <= 743    |
| p95 latency                | 1.9 s        | 2.5 s       | 2.0 s       | 2.0 s                | 3.0 s      | <= 10.8 s |

Verbatim stays 1.0, out-of-corpus 1.0 with 0 fabricated, not-permitted 0.0, role violations 0 in every run.

- Support went from **0.52** to **0.93-0.97**, above the bar, with accuracy and coverage flat. The fix worked.
- Noise is big: two identical runs differ by 0.05 accuracy and 0.21 on temporal. 10 of 119 answerable
  questions flipped correct/incorrect, but answer-vs-refuse changed on only 3 of 146, so most of the
  noise is in wording and the judge (the grader doesn't fix the judge's temperature). Rule from now on:
  a single-run accuracy difference under ~0.05 means nothing.
- Low reasoning buys nothing measurable (0.798 vs ~0.81 for none) for +55% output tokens, +1 s p95 and
  lower coverage. Picked gpt-5.4-mini at reasoning none (DECISIONS.md, decision 1).
- Input tokens are now the tightest bar: 994 mean, 55 of 146 questions over 1,005.

### Is TF-IDF only winning because dev echoes the documents? (paraphrase stress set)

The worry: TF-IDF leads on dev, but dev questions reuse the documents' own words. If the hidden questions
are reworded, it could fall apart.

First check, free: the held-out questions look like dev. Median best TF-IDF score 0.397 vs 0.379, 92% of
question words appear in the corpus for both, same gap between #1 and #5. So no sign the held-out set is
more reworded. What does differ is the mix: held-out has 55 temporal and 35 contradiction questions (20%
and 13%), the two kinds TF-IDF handles worst.

Second check: a stress set. 40 answerable dev questions reworded to keep the meaning but drop regulation
numbers and defined terms ("What paperwork does a ratings firm have to keep on file, and for how many
years?" instead of "...records must a credit rating agency maintain under SEBI (CRA) Regulations, 1999?").
Written by the coding agent from the question text only, without looking at the passages
(`data/stress/paraphrased_dev.jsonl`, README alongside). Picked: the 6 known misses, the 8 questions
MiniLM pushed down, a seeded sample per slice. Never graded, never used for tuning. Deliberately extreme.

Recall@5, same 40 questions:

| Retriever                   | Original wording | Reworded  |
| --------------------------- | ---------------- | --------- |
| TF-IDF (ships)              | 0.800            | **0.350** |
| BM25                        | 0.850            | 0.325     |
| Dense, bge-small            | 0.600            | 0.575     |
| Dense, snowflake-m          | 0.775            | **0.700** |
| Hybrid (RRF), snowflake     | 0.800            | 0.525     |
| TF-IDF + m3, 10 candidates  | 0.900 (20 cand.) | 0.500     |
| Hybrid + m3, 10 candidates  |                  | 0.575     |

- Keyword retrieval collapses on reworded questions (0.80 -> 0.35). The concern was real.
- The snowflake embedder barely moves. m3 can't help much: it only reorders candidates, and TF-IDF's
  top 10 already misses half of them.

### ColBERT (late interaction): negative result

Suggested as the middle ground: per-token vectors, passages cached, only the question encoded at query
time, so word-level precision at embedding cost. Corpus is tiny (391 passages, ~40k token vectors), so
full-corpus scoring is one matrix multiply; no PLAID index needed. Retriever and tests by the coding agent;
I downloaded the models. Two models, two modes: B reorders TF-IDF's top 20, C scores the whole corpus.

| Recall@5                          | Dev (119) | Reworded (40) | Search    |
| --------------------------------- | --------- | ------------- | --------- |
| A: TF-IDF                         | **0.924** | 0.350         | ~1 ms     |
| B: TF-IDF top 20 -> ColBERT small | 0.832     | 0.450         | 33 ms     |
| B: TF-IDF top 20 -> ColBERTv2     | 0.874     | 0.500         | 94 ms     |
| C: ColBERT small, whole corpus    | 0.790     | 0.550         | 44 ms     |
| C: ColBERTv2, whole corpus        | 0.857     | 0.600         | 95 ms     |
| Snowflake dense (reference)       | 0.882     | **0.700**     | 55 ms     |

- Below TF-IDF on dev and below snowflake on reworded questions, in every variant.
- The specific test, "can it tell the passage with the actual number from one on the same topic?": no.
  On the questions MiniLM pushed down, ColBERTv2 pushes them further (`NUM_040` 2 -> 17, `REG_098` 1 -> 14,
  `internal-004` 5 -> 17). Only m3 keeps them up. Good at reworded meaning (`CON_069`, `REG_177` to rank 1),
  same blind spot as MiniLM for exact rules and numbers.

### Mixed top 5: TF-IDF's best few, then the embedder fills the rest

TF-IDF and the embedder fail in different places, and fusing their scores failed because fusion rewards
agreement. So no fusion: the first n slots are TF-IDF's, the embedder's best ones not already picked fill
the rest. Simulated from saved runs first, then built (`tfidf+dense`, n from `MIX_TFIDF_N`).

Which embedder (recall@5, dev | reworded):

| Embedder           | Alone         | TF-IDF 4 + 1  | TF-IDF 3 + 2      |
| ------------------ | ------------- | ------------- | ----------------- |
| bge-small (33M)    | 0.832 / 0.575 | 0.908 / 0.425 | 0.908 / 0.475     |
| bge-base (110M)    | 0.840 / 0.600 | 0.916 / 0.475 | 0.933 / 0.550     |
| **snowflake-m**    | 0.882 / 0.700 | 0.924 / 0.550 | **0.933 / 0.575** |
| mxbai-large (335M) | 0.866 / 0.600 | 0.908 / 0.400 | 0.908 / 0.450     |

- Snowflake is best alone and in both mixes, and fast (~60 ms). Now the default embedder.
- The built retriever matches the simulation exactly: n = 3 gives 0.933 dev / 0.575 reworded, n = 4 gives
  0.924 / 0.550 (`retrieval-tfidf-dense-n3-...`, `-n4-...`, `-para-n3-...`, `-para-n4-...`). Search p50 61 ms.
- Not-permitted unchanged: the access check still runs on TF-IDF's scores (19/21, 0 false alarms).
- n = 3 was picked by looking at dev, which is mild tuning. n = 4 has no downside on dev at all, so it's
  the fallback if the answer runs disagree.

### Mixed retrieval in answer runs (paid)

Runs: `...-tfidf-densek5-t0-mix3-20261117T092217Z` (+ repeat), `...-tfidf-densek6-t0-mix5k6-20261117T093138Z`
(+ repeat). All at concurrency 12, judge-graded, snowflake embedder.

|                           | Date-only (TF-IDF 5) | Mix 3 + 2 (5 passages) | **Mix 5 + 1 (6 passages)** | Bar       |
| ------------------------- | -------------------- | ---------------------- | -------------------------- | --------- |
| Correct of 119            | 103, 102             | 100, 104               | **105, 104**               | 105       |
| Answer accuracy           | 0.866 / 0.857        | 0.840 / 0.874          | **0.882 / 0.874**          | >= 0.88   |
| Contradiction (8)         | 0.875 / 0.875        | **1.000 / 1.000**      | 1.000 / 0.875              | >= 0.88   |
| Temporal (19)             | **0.895 / 0.895**    | 0.842 / 0.789          | 0.842 / 0.842              | >= 0.88   |
| Coverage                  | 0.958 / 0.958        | 0.958 / 0.975          | 0.966 / 0.966              | >= 0.87   |
| Input tokens per question | 791                  | 806                    | 896 (1,030 per model call) | <= 1,005  |
| p95 latency               | 3.0 / 2.1 s          | 3.4 / 3.0 s            | 2.3 / 2.4 s                | <= 10.8 s |

Not-permitted 0.905, role violations 0, verbatim 1.0, out-of-corpus 1.0 with 0 fabricated in all six.

- **3 + 2:** the dense slots fixed `REG_177`, `REG_165` and `CON_069` in both runs (wrong in every TF-IDF run
  so far), so contradiction passed. But `REG_176` lost its gold passage, TF-IDF's #5, to a dense one, in
  both runs. The temporal dip is flips (`TMP_069`, `TMP_078`, `TMP_038`) with unchanged passages.
- **5 + 1:** keep all five TF-IDF passages and add the embedder's best new one, so nothing TF-IDF found can be
  pushed out. Simulated at 0.941 dev / 0.575 reworded recall. Best accuracy so far without m3 (105, 104),
  and one run clears the 0.88 bar. `CON_069`, `REG_165`, `REG_082`, `NUM_010` fixed in both runs; `REG_134`
  and `TMP_066` broke in both. Both look like a sixth passage distracting the model, not lost evidence:
  `TMP_066` now says "the passages do not state when the concept was first introduced".
- Token caveat: averaged over all questions it's 896 (role-blocked ones skip the model), but per model call
  it's 1,030, just over 1,005. Depends on how the reviewer's reader divides the gateway ledger.
- No variant passes every bar in both runs. They differ by one or two questions per slice, which is the
  run-to-run noise. What 5 + 1 adds beyond dev: it can't lose what TF-IDF finds, and on reworded questions
  it finds the right passage far more often (0.575 vs 0.350).

### Shipping setup locked

- Mix 5 + 1 (6 passages) is now the default for `answer-eval` and the service (`config.SHIPPING_*`).
- Tried a shorter system prompt to bring per-call input under 1,005: saved 39 tokens per call but cost
  3 correct answers in both runs (102 / 101), because a terser rule 3 made answers sparser ("Within two
  month's..." without the obligation). Reverted. I deleted those two runs (and the 5-question `working`
  smoke run) before re-reading the rule that `results/raw/` must hold every run; about $0.45 of spend in
  total. Keeping every run from here on.

### The service

`POST /ask` and `GET /healthz` (`policybook serve`, port from `$PORT`, corpus from `CORPUS_DIR`). Scaffold by
the coding agent: startup builds the corpus, the shipping retriever and the model client once, routes run in
a thread pool, one trace line per request (`SERVICE_TRACE_PATH`). Written by me: `healthz` (503 until the
index is ready, then passage count and index time) and `ask` (exactly the four contract fields; a failed
model call is HTTP 502, never a refusal, and still leaves a trace line).

Live check: index ready in ~2 s with cached embeddings; a role-blocked question refused without a model
call; an unknown role rejected (422); a real answer with a verbatim citation on my Mac. Known gap: the
model client retries a dead connection up to 6 times with a 60 s timeout, so an outage can hold a request
for minutes. Worth capping before the load test.

## 2026-11-18

### Freshness: versions, an update pack, and what breaks

The reviewer swaps the corpus for one with a superseding version, an amendment and a withdrawal notice, and
checks that answers change and no superseded document is cited as current. Their pack is private, so the
coding agent built a synthetic one in the same format (`data/freshness/pack.json`, invented servicing rules
for the fictional Harbour lender; `policybook freshness-pack` builds corpus v1 and v2). `answer-eval` takes
`--questions`, and `grade` uses the run's own question file and corpus and reports "superseded cited as
current".

Which versions may answer, per question: I wrote the first `excluded_docs()` (current questions drop
superseded documents; "as of" questions use the as_of date). Then the point-in-time gap I raised: a question
asked today about the past ("In February 2026...") isn't caught by date cues. I asked about a small model
call to extract the date; we went with reading the wording instead (DECISIONS #6), implemented by the coding
agent: no time words = current, "as of"/"currently" = use as_of, any other time reference = keep every
version and let the model pick with effective dates in the headers.

| Run                          | Corpus | Correct (answerable) | Superseded as current | Notes                                                  |
| ---------------------------- | ------ | -------------------- | --------------------- | ------------------------------------------------------ |
| `...-fresh-v1-...184709Z`    | v1     | 5 / 6                | n/a                   | 60-day answer failed on a gold fact the question didn't ask |
| `...-fresh-v2-...185012Z`    | v2     | 3 / 6                | 0                     | withdrawn question refused as "not permitted" (near tie) |
| `...-fresh2-v1-...185809Z`   | v1     | **6 / 6**            | n/a                   | after the margin fix and trimming our own gold          |
| `...-fresh2-v2-...185836Z`   | v2     | 3 / 6                | 0                     | "replaces" header added; amendment now mentioned        |
| `...-fresh3-v2-...190527Z`   | v2     | 3 / 6                | 0                     | + a "say it replaced / withdrawal is an answer" rule    |

All runs: verbatim 1.0, role violations 0, not-permitted and out-of-corpus questions right.

- What works: answers change where the rule changed (call hours 08-19 -> 09-18, payment window 60 -> 45
  days), no superseded document cited as current, and historical questions ("as of 1 March 2026", "in
  February 2026", "before version 2") answered from the old version, even when asked after the change.
- False "not permitted": once the withdrawn standard was excluded, a legal SEBI passage beat a public RBI
  one by 0.0002 for a public question. Now the blocked passage must be at least 10% better (dev unchanged:
  19/21, 0 false alarms; DECISIONS #4).
- Our own gold was too strict once: "No more than 60 days ahead (and no earlier than today)" failed a correct
  "60 days" for a fact the question didn't ask. Trimmed to "No more than 60 days ahead".
- Still failing on v2, judged: answers that are right but don't say the rule changed, and the withdrawal with no
  replacement read as "not in corpus". A prompt rule for both was in the prompt and ignored: rules 3-4 only
  allow facts that are in the quote, and "replaced" is in the header, not the text. Dropped it rather than
  loosen the quote rules, which hold citation support at ~0.95. Known limitation, written up in DECISIONS #6.
- Which v2 question fails moves between runs (6 answerable questions, one per case), so this pack checks
  behaviour, not a score.

### Re-indexing cost and service timeouts (plumbing, coding agent)

- Embeddings are now cached per passage text instead of per whole corpus, so a corpus update only embeds the
  passages that are new or changed (a test checks: v1 -> v2 embeds 1 of 2). Lookups go by the current texts
  only, so removed or edited text can't come back from the cache. Old whole-corpus cache files are reused
  once if they match. With a warm cache the index builds in ~1.5-3.5 s; a cold start embeds all ~400
  passages once.
- The service's model client now gives up sooner (20 s timeout, 3 attempts; `SERVICE_LLM_*` in `.env`)
  instead of holding a request for minutes on a dead upstream. Batch evals keep the longer defaults, which
  wait out rate limits.
- The end-to-end eval test pins `--retriever tfidf` so it never loads a real embedding model.

### `reproduce.sh` and the load test (plumbing, coding agent)

`scripts/reproduce.sh` modes: `setup` (Python deps from the lock file, the pinned reference repo, the
embedding model download and a warm index; the only step that needs the internet), `test`, `serve`,
`eval-dev`, `load-test` (starts the service, sends the 272 held-out questions at concurrency 12, writes
`results/answers.jsonl` plus latency and token summaries) and `freshness`. Model defaults are pinned in the
script and overridable. New `policybook load-test` command for the concurrency-12 measurement, reading
tokens and cost from the service's own trace file.

Tested from a fresh clone on a 4-core, 4 GB Linux (ARM) box, with the model cache copied in since that box
can't reach Hugging Face:

- First `setup` was OOM-killed while embedding: one batch of ~400 passages. Now 16 passages per batch: peak
  memory 1.07 GB, cold index 54 s, then 1.1 s once cached.
- `test`: 103 passed. `serve`: healthy in ~1 s, a role-blocked question refused, an unreachable model returns
  HTTP 502 within seconds. `load-test` plumbing checked against that service (30 questions, concurrency 12).

### Load test: held-out questions through the service at concurrency 12

Run: `loadtest-heldout-c12-20261117T193048Z` (mine; `./scripts/reproduce.sh load-test`, other apps closed).
All 272 held-out questions to `POST /ask`, 12 at a time. No grading: held-out has no labels.

| Measure                         | Result                         | Bar       |
| ------------------------------- | ------------------------------ | --------- |
| Errors                          | 0 of 272                       |           |
| p50 / p95 / max latency         | 1.9 s / **6.8 s** / 25.0 s     | <= 10.8 s |
| Input tokens per question       | 834 (1,031 per model call)     | <= 1,005  |
| Output tokens per question      | 110                            | <= 743    |
| Cost                            | $0.305 ($0.0011 per question)  |           |

- 198 answered, 52 not permitted (35 public, 17 ops requesters; legal never, as it should be), 22 not in
  corpus. 52 of 272 skipped the model, which is why tokens per question sit under per-call tokens.
- Retrieval is 94 ms p50 / 207 ms p95; the rest is the model call (2.0 s p50, 7.4 s p95).
- The 25 s maximum is `NUM_127`: the first model call hit the service's 20 s timeout and the retry succeeded.
  `TMP_044` took 18.7 s in one call. Upstream variance; p95 unaffected.

Packaging check against SUBMISSION_SCHEMA.md (coding agent): OP-05 wants `results/answers_dev.jsonl`, and the
grader's `results/answers.jsonl` is graded against dev gold, so held-out answers don't belong there (the
reviewer produces their own through the service). The load test no longer copies anything into `results/`.
New `policybook manifest --final <run>` builds `results/manifest.json` from every run folder (89 runs: model,
settings, input file hash, tokens, cost, status, failed and partial ones included), copies the final dev
answers to both answer files, and drafts `submission.yaml` outside the repo. Spend so far: about $6.09 of
metered generation plus ~$1.41 of estimated judge calls (the grader doesn't record judge usage).

### Final dev run: the numbers the submission claims

Run: `loadtest-dev-c12-20261117T200718Z` (`./scripts/reproduce.sh results`, final code). All 146 dev questions
through the `POST /ask` service at concurrency 12, graded with the official grader and judge. This is the
run `results/manifest.json` claims, chosen before it ran, not the best of several. Earlier runs of the same
setup are in the manifest too (mix 5 + 1: 105 and 104 correct).

| Bar                              | Result                          | Target    |         |
| -------------------------------- | ------------------------------- | --------- | ------- |
| Answer accuracy                  | 0.874 (104 / 119)               | >= 0.88   | missed  |
| Temporal (19)                    | 0.789 (15 / 19)                 | >= 0.88   | missed  |
| Contradiction (8)                | 1.000                           | >= 0.88   | passed  |
| Citation verbatim / support      | 1.000 / 0.942                   | >= 0.92 / >= 0.82 | passed |
| Coverage                         | 0.966                           | >= 0.87   | passed  |
| Out-of-corpus refusal / fabricated | 1.000 / 0                     | >= 0.95 / 0 | passed |
| Not-permitted refusal            | 0.905                           | >= 0.87   | passed  |
| Role violations (deterministic)  | 0                               | 0         | passed  |
| Tokens in / out per question     | 896 / 118                       | <= 1,005 / <= 743 | passed |
| p95 latency, concurrency 12      | 2.8 s (held-out run: 6.8 s)     | <= 10.8 s | passed  |
| Cost per question                | $0.0012                         |           |         |

- Same accuracy as the two earlier runs of this setup (105, 104): no surprise from the service path.
- Temporal misses: `TMP_040`, `TMP_049`, `TMP_066` are wrong in every mix run (date arithmetic over a renewal
  window; a correct answer the judge rejects on wording; the sixth passage distracting the model);
  `TMP_038` flipped this time.
- Spend to date in the manifest: $7.73 (generation $6.27 metered, judge ~$1.46 estimated).

### Next

- Docs: README, DECISIONS down to three plus short notes, LANDSCAPE, MEMO, the required analysis.


### Side quest: a chat client (`client-cli/`)

- I wanted a nicer way to demo this than curl, so I asked for a small Textual chat: the POLICY BOOK banner
  pinned at the top, the input at the bottom, a role/date status line, and each answer shown with a badge
  and numbered sources.
- It calls the real `POST /ask`, so it gives the same refusals, role checks and citations as the harness.
- The streaming is fake: the finished answer is printed a few words at a time. Real token streaming would
  show text before the citation check runs, and that check is the whole point.
- It lives in its own folder with its own `pyproject.toml`. Nothing in the pipeline, setup or results
  changed, and the review box never installs it. The tests use a fake service (7 pass).
- Written by the coding agent. I reviewed it.

### No access check, no answers

- Closed the gap I'd left open: before this, a retriever with no per-passage scores (hybrid, or any
  reranker) answered without the role check. A role-blocked question would come back as "not in corpus" or
  as a guess, never as "not permitted".
- Now `answer_one` refuses to run with one, and `answer-eval` and the service fail at startup, before any
  model call. `retrieval-eval` still runs all of them, since ranking alone never shows anyone an answer.
- The cross-encoder rerankers take the check from their base retriever, the same way ColBERT and the mix
  already did. `bm25+rerank` (m3) can still answer, so the "bring m3 back on a bigger box" option in
  DECISIONS still holds. `hybrid` and `hybrid+rerank` can't answer any more. They never had answer runs.
  The four m3 answer runs in `results/raw` ran without the check, so re-running them now would add
  "not permitted" refusals they didn't have.
- Nothing shipped changes: the shipping mix already had the check. Tests: 105 pass.
