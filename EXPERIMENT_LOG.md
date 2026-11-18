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

### Model choice (details in DECISIONS.md, smaller decisions)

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
  lower coverage. Picked gpt-5.4-mini at reasoning none (DECISIONS.md, smaller decisions).
- Input tokens are now the tightest bar: 994 mean, 55 of 146 questions over 1,005.

### Next

- Shorter passage labels (`[P1]`..`[P5]`) to win back input tokens, measured on its own.
- Grade one run twice to split judge noise from model noise (cheap).
- Read the ~16 wrong answers and sort them; temporal is both the weakest and the noisiest slice.
- Retrieval ablations (BM25, hybrid, reranker) after that; not-permitted signal on Nov 20.

## 2026-11-15

### Grouping passages under their document (prompt + plumbing, one change)

Commit `1abf9d6`. Instead of repeating the long passage id on every passage, each document's title and
effective date is printed once and its passages are labelled `[P1]`..`[P5]`. Implemented by the coding
agent at my direction. Keeping the document name was deliberate: the long ids were ugly but told the
model which regulation a passage came from, and many questions name the regulation. Dropping that to
save tokens could cost accuracy. `build_messages` now returns the label map, the pipeline passes that
same map to `parse_reply` (so labels can't drift if passages are ever reordered or trimmed), the trace
records it, and the schema only accepts labels that were shown.

Runs: `...-grouped-20261114T191953Z`, `...-grouped-repeat-20261114T192515Z`, compared two-vs-two with the
support-fix runs. All clean: 0 errors, 0 judge errors.

|                            | Support fix (run 1) | Support fix (run 2) | Grouped (run 1) | Grouped (run 2) | Bar       |
| -------------------------- | ------------------- | ------------------- | --------------- | --------------- | --------- |
| Answer accuracy            | 0.781               | 0.832               | 0.798           | 0.773           | >= 0.88   |
| Temporal (19)              | 0.526               | 0.737               | 0.579           | 0.632           | >= 0.88   |
| Contradiction (8)          | 0.875               | 0.875               | 0.875           | 0.875           | >= 0.88   |
| Quote supports answer      | 0.930               | 0.965               | 0.938           | 0.936           | >= 0.82   |
| Coverage                   | 0.916               | 0.924               | 0.882           | 0.882           | >= 0.87   |
| Input tokens per question  | 994                 | 994                 | 902             | 902             | <= 1,005  |
| Questions over 1,005 input | 55                  | 55                  | 13              | 13              |           |
| Output tokens per question | 140                 | 138                 | 109             | 111             | <= 743    |
| p95 latency                | 2.0 s               | 2.0 s               | 1.9 s           | 1.8 s           | <= 10.8 s |

Verbatim 1.0, out-of-corpus 1.0 with 0 fabricated, role violations 0 throughout.

- Token bar met with room: input 994 -> 902 per question, questions over the limit 55 -> 13. Short labels
  also shrink the schema and the reply, so output fell too (139 -> 110).
- Accuracy unchanged within noise (93.5 vs 96 correct of 119 on average; identical runs differ by 6).
- Coverage dropped the same way in both runs (0.92 -> 0.882), thin against 0.87: 14 answerable questions
  refused per run vs 9-10, all the model's own refusals.
- Likely cause, not proven: `TMP_066` and `REG_112` were refused in both grouped runs and neither earlier
  run, gold passage at rank 1-2 in both. Both have an as-of date before the rule they ask about. With the
  date in a header, rule 5 ("use the version in force on the as-of date") seems to tip the model into
  refusing. The dev set's as-of dates don't always constrain the answer that way (`NUM_012` has 2031).
- Keeping grouping. Next change: reword rule 5 so dates only choose between conflicting versions.

### Rule 5: as-of date only picks between versions (prompt only, one change)

Commit `27e7940`. Runs: `...-rule5-20261114T194342Z`, `...-rule5-repeat-20261114T194516Z`, both clean.

- Coverage recovered in both runs: 0.882 -> 0.924 / 0.908, answerable questions refused 14 -> 9 / 11.
  `REG_112` now answered correctly in both; `TMP_066` still refused in both.
- Accuracy 0.840 / 0.781 (100 / 93 of 119): first run looked like a jump, the repeat didn't. Average
  +3 questions vs grouped, inside the noise. Not claiming an accuracy gain.
- Temporal flat (0.632 / 0.579), support steady (~0.94), input 902 -> 941 tokens (longer rule), still
  under 1,005. Keeping the change.
- Also fixed `grade`/`compare` picking the "latest" run by folder time, which graded run 1 twice. They
  now pick by the timestamp in the run id (commit `2fed402`).

### Judge noise vs model noise

- Rule-5 run 1 was graded twice by accident (same answers, judge called again). Accuracy 0.8403 both
  times, temporal 0.6316 both times, coverage and contradiction identical. Only support moved
  (0.9145 vs 0.9402, ~3 of ~117 quote verdicts).
- So the 0.05-0.06 accuracy swing between identical runs is the model writing different answers, not
  the judge. The judge is stable on fixed text but sensitive to wording (`NUM_108`: "305 total clients"
  passed once, "305 clients" failed once). I'd assumed it was mostly judge noise; it isn't.
- Consequence: re-grading doesn't reduce noise, only more answer runs do. Support gaps under ~0.03 are
  noise too. Next: see if `temperature: 0` is accepted at reasoning none, to cut variance at the source.

### Error analysis (29 answerable questions wrong or refused in either rule-5 run)

- 16 fail in both runs: 6 retrieval misses (gold not in top 5; all in the CRA and AIF regulations with
  many look-alike sections), 4 "as of" misreads, 2 numeric/date reasoning slips (`NUM_009`, `NUM_114`),
  2 incomplete or over-complete answers (`TMP_034`, `REG_023`), 1 judge error (`NUM_074`: "₹33,000 crore"
  matches the gold, marked incorrect twice).
- "As of" is 2020-01-01 for 94 of 146 dev questions (16 of 19 temporal), and the gold answers ignore it
  ("when was X introduced?" expects 2023 with as-of 2020). The model takes it literally: refused
  `TMP_064`, `TMP_077`, `TMP_066` with the gold passage at rank 1, and computed `NUM_124` as of 2020.
- 13 fail in one run only: wording-sensitive grading and the model flipping between answer and refusal.
- Fixing retrieval and the as-of reading alone would add ~10 correct, ~0.89, over the 0.88 bar.

### Temperature 0 (client setting, one change)

Commit `65c332b`. gpt-5.4-mini accepts `temperature: 0` at reasoning none. Runs: `...-t0-t0-20261114T202114Z`,
`...-t0-t0-repeat-20261114T202655Z` (the doubled `t0` is cosmetic: the run id already adds it), compared
with the two rule-5 runs at default temperature.

- Gap between identical runs: accuracy 0.059 -> 0.016 (0.824 / 0.840). Same answer text for 89 of 146
  questions vs 59. Temporal (0.684) and coverage (0.916) matched exactly across both runs.
- Not deterministic: 10 of 119 still flip correct/incorrect, 5 of 146 flip answer/refuse. Still two runs
  per change, but gaps should be smaller now.
- Level unchanged within noise (accuracy 0.832 vs 0.811 average). Not a quality fix, a measurement fix.
- Made temperature 0 the default (`LLM_TEMPERATURE=0`).

### Question date (prompt only, one change)

Commit `7d5051f`. The as-of line is now "Question date", and rule 5 says to use it only when the question
asks what applied at a particular time; otherwise it must not drive refusals, "not yet in force" calls or
duration counts. Same prompt size (3,806 vs 3,817 chars). Runs at temperature 0:
`...-t0-question-date-20261114T204306Z`, `...-t0-question-date-repeat-20261114T204801Z`, both clean.

- Temporal 0.684 / 0.684 -> 0.789 / 0.789. `TMP_077`, `TMP_066`, `TMP_069` correct in both runs.
- Accuracy 0.849 / 0.849 (101 of 119, best so far, up from 98 / 100). Coverage 0.950 / 0.941, answerable
  refusals 10 -> 6 / 7. Support 0.908 / 0.974 (quote-verdict noise, both above bar).
- Not fixed: `TMP_064` still refused with the gold passage at rank 1 (something other than the date);
  `NUM_124` no longer counts from 2020 but still gets the arithmetic wrong.
- 18 answerable questions still fail; temporal still furthest from its bar (4 left: `TMP_034`, `TMP_040`,
  `TMP_064`, `TMP_049`). Biggest bucket is still the 6 retrieval misses. Decision 3 in DECISIONS.md.

### BM25 (retrieval only, free eval)

Commit adding `retrieval/bm25.py`. Retrieval scaffold (local embedding and reranker model plumbing,
`retrieval-eval --watch`, search latency) and the BM25 scorer written by the coding agent at my request;
tokenizer and the shared `top_k` helper (moved out of TF-IDF) written by me. k1 = 1.5, b = 0.75, each
distinct query term counted once, stop words kept. Run: `retrieval-bm25-20261115T155523Z`.

|                    | TF-IDF (Nov 13) | BM25  | Diff                 |
| ------------------ | --------------- | ----- | -------------------- |
| Recall@1           | 0.647           | 0.655 | +0.008 (1 question)  |
| Recall@3           | 0.840           | 0.824 | -0.016 (2 questions) |
| Recall@5           | 0.924           | 0.916 | -0.008 (1 question)  |
| Recall@10          | 0.966           | 0.975 | +0.009 (1 question)  |
| Recall@20          | 0.992           | 0.992 | 0                    |
| MRR                | 0.753           | 0.760 | +0.007               |
| Document-level MRR | 0.979           | 0.990 | +0.011               |

| Known miss | TF-IDF rank   | BM25 rank     |
| ---------- | ------------- | ------------- |
| `CON_069`  | 7             | 2             |
| `REG_165`  | 8             | 5             |
| `REG_172`  | 11            | 7             |
| `REG_177`  | 11            | 9             |
| `REG_167`  | 20            | 18            |
| `NUM_107`  | not in top 20 | not in top 20 |

- Minimal difference: every change is one or two questions either way, and recall@5 (what actually
  reaches the model) is one question lower. BM25 is not better than TF-IDF on this corpus overall.
- It does lift the known misses: 2 of 6 move into the top 5 (`CON_069`, `REG_165`) and the rest move up a
  few places, which fits the saturation and length-normalisation story from Nov 13. `NUM_107`
  ("destroyed" vs "preserved") is still missing, as expected for any keyword method.
- Not worth a paid answer run on its own. Its value is as the keyword half of a hybrid retriever.
- Tokenizer is simple (`\w+`, lowercased): splits "16(a)" into "16" + "a" and "w.e.f." into three tokens.
  Not tuned yet; worth trying only if hybrid leaves keyword misses.
- Search is cheap: p50 0.8 ms per query.

### Dense (retrieval only, free eval)

`DenseRetriever.scores` written by me (cosine similarity over the cached passage vectors); the embedding
model plumbing was already in the scaffold. Local model `BAAI/bge-small-en-v1.5`, no API calls.
Run: `retrieval-dense-20261115T172323Z`.

|                    | TF-IDF | BM25   | Dense |
| ------------------ | ------ | ------ | ----- |
| Recall@1           | 0.647  | 0.655  | 0.538 |
| Recall@5           | 0.924  | 0.916  | 0.832 |
| Recall@20          | 0.992  | 0.992  | 0.924 |
| MRR                | 0.753  | 0.760  | 0.649 |
| Document-level MRR | 0.979  | 0.990  | 0.951 |
| Search p50         | ~1 ms  | 0.8 ms | 18 ms |

| Known miss | TF-IDF | BM25 | Dense |
| ---------- | ------ | ---- | ----- |
| `CON_069`  | 7      | 2    | 1     |
| `REG_165`  | 8      | 5    | 3     |
| `REG_172`  | 11     | 7    | 6     |
| `REG_177`  | 11     | 9    | 2     |
| `REG_167`  | 20     | 18   | 12    |
| `NUM_107`  | -      | -    | -     |

(`-` = not in the top 20.)

- Worse overall (10 fewer questions in the top 5 than BM25). This corpus is full of exact strings
  ("Regulation 19(2)", "w.e.f.", amounts) and keyword matching is good at those.
- Better on exactly the questions that are worded differently from their passage: 4 of the 6 misses
  land in its top 6.
- `NUM_107` still missing. Dense gets the right document (its whole top 8 is from the IA Regulations),
  but can't pick the one-line "preserved for a minimum period of five years" out of many similar short
  sections. That's an ordering problem for the reranker, not a vocabulary problem.
- Ceiling for hybrid: top 5 has the gold passage for 109 questions with BM25, 99 with dense, 112 with
  either. So even perfect fusion adds at most ~3 questions at k = 5. Still worth building since the
  reranker sits on top of it, but the bigger gap is ordering: BM25's top 20 already has the gold
  passage 99% of the time.
- First build took 99 s to embed the corpus; vectors are cached on disk now.

### Better tokenizer or embedding model? Not yet

Asked myself this before hybrid. The data says the problem is ordering, not matching:

- **Tokenizer:** BM25's top 20 has the gold passage for 118 of 119 questions, so a smarter tokenizer
  (keeping "19(2)" or "w.e.f." intact) might move a question or two at most. OpenAI's tokenizer is the
  wrong tool: it splits words into subword pieces for billing, which hurts keyword matching.
- **Embedding model:** the one swap with real upside (BM25 misses 10 questions at top 5), but the
  reranker attacks the same misses more directly by reading question and passage together.
- **OpenAI embeddings:** a few cents for the corpus, but an extra network call per question, a dependency
  on the reviewer's gateway supporting `/embeddings`, unclear whether those tokens count against the
  token bar, runtime embedding for the update pack, and no dated snapshot. Too much risk before a free
  local model has been ruled out.

Order: hybrid, then reranker, then a bigger local embedder (`bge-base-en-v1.5`, one-line swap, free eval)
only if semantic misses remain, and OpenAI embeddings only after that and only if the rules allow it.
One change at a time so each number has one cause.

## 2026-11-16

### Hybrid: BM25 + dense with reciprocal rank fusion (retrieval only, free eval)

`reciprocal_rank_fusion` and `HybridRetriever.search` written by me: take the top 50 from each side
(both already role-filtered), score each passage as the sum of 1 / (60 + rank), break ties by id.
Review caught two bugs in my first version, both from using `k` for two things: the RRF constant (60)
was also cutting the fused list, and `search` never cut to the `k` the caller asked for, so every search
returned ~60 hits. Recall@k was still scored right (it only looks at the first k ranks), but in the answer
pipeline k = 5 would have sent 60 passages to the model. Renamed the constant to `rrf_k`; the final edit
restoring the `k` argument was made by the coding agent at my request, which also added two tests that
would have caught this (`test_hybrid_returns_at_most_k_hits`, `test_rrf_does_not_truncate`).

Runs: `retrieval-hybrid-20261115T191922Z` (buggy, ~60 hits per question, kept for the record) and
`retrieval-hybrid-20261115T195441Z` (fixed). Recall is identical between them; MRR 0.7144 -> 0.7137 (the extra hits had been counted).

|                    | BM25      | Dense | Hybrid |
| ------------------ | --------- | ----- | ------ |
| Recall@1           | **0.655** | 0.538 | 0.597  |
| Recall@3           | **0.824** | 0.723 | 0.798  |
| Recall@5           | **0.916** | 0.832 | 0.874  |
| Recall@10          | **0.975** | 0.874 | 0.908  |
| Recall@20          | **0.992** | 0.924 | 0.975  |
| MRR                | **0.760** | 0.649 | 0.714  |
| Search p50         | 0.8 ms    | 18 ms | 20 ms  |

| Known miss | BM25 | Dense | Hybrid |
| ---------- | ---- | ----- | ------ |
| `CON_069`  | 2    | 1     | 1      |
| `REG_165`  | 5    | 3     | 4      |
| `REG_172`  | 7    | 6     | 5      |
| `REG_177`  | 9    | 2     | 5      |
| `REG_167`  | 18   | 12    | 14     |
| `NUM_107`  | -    | -     | -      |

Negative result: hybrid is worse than BM25 alone on every metric. At top 5 it gains 4 questions
(`REG_112`, `REG_172`, `REG_177`, `REG_180`) and loses 9 that BM25 had:

| Question       | BM25 rank | Dense rank | Hybrid rank |
| -------------- | --------- | ---------- | ----------- |
| `REG_065`      | 1         | -          | 23          |
| `NUM_039`      | 1         | -          | 6           |
| `NUM_124`      | 1         | 17         | 7           |
| `REG_082`      | 3         | -          | 25          |
| `CON_030`      | 3         | -          | 19          |
| `NUM_033`      | 3         | -          | 17          |
| `REG_098`      | 5         | -          | 15          |
| `REG_169`      | 5         | 20         | 11          |
| `internal-004` | 5         | -          | 19          |

(`-` = not in dense's top 20.)

- Why: RRF rewards agreement over confidence. BM25's #1, missing from dense's list, scores 1/61 = 0.016;
  a passage both rank ~10th scores 2/70 = 0.029 and beats it. That's fine when both retrievers are about
  equally good. Here dense is much weaker, so it mostly drags BM25's confident hits down.
- It even hurts recall@20 (0.992 -> 0.975: `REG_065` and `REG_082` fall out entirely), so hybrid's top 20
  is a worse candidate pool for the reranker than BM25's.
- Not tuning RRF weights or `rrf_k` to rescue it. With 119 dev questions I'd be fitting the dev set by
  hand, and "why 0.7?" has no good answer.
- Not worth a paid answer run. Keeping the code: `hybrid+rerank` is still one of the reranker variants to
  measure.

### Local models moved into the repo

- Embedding and reranker models now download into `.cache/models` (gitignored) instead of fastembed's
  temp folder, which macOS can clear. Change made by the coding agent at my request; it also lets the
  agent run the free retrieval evals from its sandbox. Same weights: the model fingerprint is unchanged
  (`65fa9b555f6efb7f`), and the agent's rerun matched my run exactly.

### Reranker: MiniLM cross-encoder over the top 20 (retrieval only, free eval)

`RerankRetriever.search` written by me: take the base retriever's top 20 (already role-filtered), score
each (question, passage) pair with the cross-encoder, sort, keep k. Ties keep the base order, so runs
are repeatable. Model `Xenova/ms-marco-MiniLM-L-6-v2` (~80 MB, local). Runs: `retrieval-bm25-rerank-20261115T202452Z`
(mine), `retrieval-tfidf-rerank-20261115T202930Z` and `retrieval-hybrid-rerank-20261115T202824Z` (run by
the coding agent).

|                  | TF-IDF    | BM25      | BM25 + rerank | TF-IDF + rerank | Hybrid + rerank |
| ---------------- | --------- | --------- | ------------- | --------------- | --------------- |
| Recall@1         | 0.647     | **0.655** | 0.613         | 0.613           | 0.613           |
| Recall@3         | **0.840** | 0.824     | 0.832         | 0.832           | 0.832           |
| Recall@5         | **0.924** | 0.916     | 0.891         | 0.891           | 0.874           |
| Recall@10        | 0.966     | **0.975** | 0.950         | 0.950           | 0.924           |
| MRR              | 0.753     | **0.760** | 0.729         | 0.732           | 0.725           |
| Search p50 / p95 | ~1 ms     | ~1 ms     | 423 / 636 ms  | 501 / 805 ms    | 522 / 773 ms    |

Recall@20 equals the base retriever's by construction (it only reorders the same 20).

| Known miss | BM25 | BM25 + rerank |
| ---------- | ---- | ------------- |
| `CON_069`  | 2    | 1             |
| `REG_165`  | 5    | 1             |
| `REG_172`  | 7    | 2             |
| `REG_177`  | 9    | 1             |
| `REG_167`  | 18   | 10            |
| `NUM_107`  | -    | -             |

Second negative result. Worse than plain TF-IDF or BM25 at top 5 in every combination.

- Good at the misses worded differently from their passage: 4 of 6 now at rank 1 or 2.
- Bad at "which passage has the specific number or rule". Against BM25 at top 5 it gains 5 questions
  (`NUM_010` 9->4, `REG_112` 9->1, `REG_172` 7->2, `REG_177` 9->1, `REG_180` 6->3) and loses 8 (`NUM_033`
  3->9, `NUM_040` 5->18, `NUM_080` 1->7, `REG_082` 3->7, `REG_098` 5->12, `REG_169` 5->11, `REG_186` 4->7,
  `internal-004` 5->20). Examples: `NUM_080` asks for "the first two auction weeks" and it puts Week 4 on
  top; `NUM_033` prefers the definition of an independent director (more shared words) over the passage
  with the actual 2% / fifty-lakh cap. It's a small model trained on web search queries: it judges "about
  the same topic", not "contains the answer".
- Checked against the best answer runs (question date, t0, TF-IDF top 5): all 8 lost questions are
  currently answered correctly (8/8 and 7/8), while only 3 of the 5 gained are currently wrong. Best case
  +3, up to 8 correct answers at risk. Net loss, so no paid run.
- Latency is fine at concurrency 1 (~0.5 s), but it's CPU work, so it will grow at concurrency 12. Matters
  more for a bigger model.
- Pipeline stays on TF-IDF top 5: best recall@5 of everything tried so far (0.924), and every answer run
  so far used it.

### Plumbing

- Reranker model is now picked with `RERANK_MODEL` in `.env` (default stays MiniLM-L-6); the run summary
  already records which model and weights were used. Optional `HF_TOKEN` in `.env` for model downloads.
  Both added by the coding agent at my request, documented in `.env.example`.

### Reranker swap: bge-reranker-v2-m3 int8 (retrieval only, free eval)

Same reranker code, model switched with `RERANK_MODEL=BAAI/bge-reranker-v2-m3-int8` (0.57 GB, local).
Both runs are mine: `retrieval-tfidf-rerank-20261115T210429Z`, `retrieval-bm25-rerank-20261116T062930Z`.
The cross-run comparison against the answer runs was done by the coding agent.

|                  | TF-IDF    | TF-IDF + MiniLM | TF-IDF + m3  | BM25 + m3    |
| ---------------- | --------- | --------------- | ------------ | ------------ |
| Recall@1         | 0.647     | 0.613           | 0.698        | **0.723**    |
| Recall@3         | 0.840     | 0.832           | **0.933**    | **0.933**    |
| Recall@5         | 0.924     | 0.891           | **0.966**    | **0.966**    |
| Recall@10        | 0.966     | 0.950           | **0.975**    | **0.975**    |
| MRR              | 0.753     | 0.732           | 0.816        | **0.826**    |
| Search p50 / p95 | ~1 ms     | 0.5 / 0.8 s     | 4.2 / 6.4 s  | 4.6 / 7.0 s  |

| Known miss | TF-IDF | TF-IDF + m3 | BM25 + m3 |
| ---------- | ------ | ----------- | --------- |
| `CON_069`  | 7      | 1           | 1         |
| `REG_165`  | 8      | 1           | 1         |
| `REG_172`  | 11     | 1           | 1         |
| `REG_177`  | 11     | 1           | 1         |
| `REG_167`  | 20     | 2           | 1         |
| `NUM_107`  | -      | -           | -         |

First retrieval change that clearly beats TF-IDF.

- Recall@5 0.924 -> 0.966 (+5 questions). Recall@3 (0.933) is already above TF-IDF's recall@5.
- Against TF-IDF at top 5, both versions gain the same 7 and lose the same 2. Gained: `CON_069`,
  `REG_165`, `REG_167`, `REG_172`, `REG_177` (all wrong in both question-date answer runs) plus `REG_007`,
  `REG_086` (already right). Lost: `REG_169` (3 -> 8/9) and `internal-004` (5 -> 17/19), both currently
  right. Best case about +5 correct answers, which would put accuracy around the 0.88 bar.
- TF-IDF vs BM25 as the base: identical top 5. BM25 orders a bit better (3 more questions at rank 1, all
  5 reworded misses at rank 1). Retrieval is deterministic, so that's real, just small. The latency gap is
  probably machine load, not the base.
- Unlike MiniLM, m3 does pick the passage with the specific rule or number. The difference is the model,
  not the idea of reranking.
- Both `internal_policy` questions end up outside the top 5: m3 seems to rank the company policy
  documents below regulations. Only 2 dev questions, but worth checking against held-out.
- `NUM_107` still missing: it isn't in any base retriever's top 20, so no reranker can see it.
- Blocker is latency: 4-5 s p50 for search alone, one question at a time. With the model call that's
  ~8.5 s, and at concurrency 12 the CPU is shared, so it won't meet the 10.8 s p95 bar as is.
- Capping passage length won't help: passages are short (p95 125 words, max 234), well under the
  512-token limit. The cost is a 568M-parameter model run 20 times per question.
- Not running the full-precision m3 (2.27 GB): slower still, and int8 already does the job.
- Housekeeping: I'd pasted the HF token into `.env.example` by mistake; moved to `.env` before committing.

### Plumbing

- `RERANK_CANDIDATES` in `.env` sets how many base hits the reranker re-scores (default 20); the run
  summary now records it. Added by the coding agent at my request.

### m3 with 10 candidates (retrieval, free eval)

`RERANK_CANDIDATES=10`, BM25 base. Run: `retrieval-bm25-rerank-20261116T082828Z`.

|                  | BM25 + m3, 20 candidates | BM25 + m3, 10 candidates | TF-IDF |
| ---------------- | ------------------------ | ------------------------ | ------ |
| Recall@1         | 0.723                    | 0.731                    | 0.647  |
| Recall@3         | 0.933                    | 0.933                    | 0.840  |
| Recall@5         | 0.966                    | 0.950                    | 0.924  |
| MRR              | 0.826                    | 0.829                    | 0.753  |
| Search p50 / p95 | 4.6 / 7.0 s              | 1.7 / 3.0 s              | ~1 ms  |

- Lost exactly the two predicted questions (`REG_167`, `REG_086`, BM25 ranks 18 and 14); 2.6x faster.
- k = 3 dropped: against TF-IDF top 5 it loses 4 currently-correct questions vs 2 for k = 5, and input
  tokens (~940) are already under the bar, so the saving buys nothing.

### Answer runs at concurrency 12 (paid)

Runs: `...-bm25-rerankk5-t0-m3c10-20261116T083339Z` (m3 int8, 10 candidates) and
`...-bm25-rerankk5-t0-m3c10-repeat-20261116T084133Z`. The second was meant as a repeat, but the
`RERANK_*` settings didn't reach that shell, so it ran MiniLM with 20 candidates. Caught from `run.json`,
which now records the reranker model and candidate count (added by the coding agent). The settings now
live in `.env` so this can't happen again.

|                            | TF-IDF (question date, x2) | BM25 + m3, 10 cand. | BM25 + MiniLM, 20 cand. | Bar       |
| -------------------------- | -------------------------- | ------------------- | ----------------------- | --------- |
| Answer accuracy            | 0.849 / 0.849              | **0.882**           | 0.840                   | >= 0.88   |
| Temporal (19)              | 0.789 / 0.789              | **0.895**           | 0.737                   | >= 0.88   |
| Contradiction (8)          | 0.875 / 0.875              | **1.000**           | 0.875                   | >= 0.88   |
| Quote supports answer      | 0.908 / 0.974              | 0.952               | 0.924                   | >= 0.82   |
| Coverage                   | 0.950 / 0.941              | 0.975               | 0.933                   | >= 0.87   |
| Input tokens per question  | 937                        | 977                 | 967                     | <= 1,005  |
| p95 latency                | 1.8 s (concurrency 4)      | **82 s**            | 7.0 s                   | <= 10.8 s |

Verbatim 1.0, out-of-corpus 1.0 with 0 fabricated, role violations 0, not-permitted 0.0 in all.

- m3: first run over the accuracy bar, 105 of 119. All four predicted gains came through (`CON_069`,
  `REG_165`, `REG_172`, `REG_177`) plus `NUM_101` and `TMP_040`; four right in both TF-IDF runs went
  wrong (`NUM_033`, `NUM_068`, `REG_134`, `REG_137`). One run only, right on the bar.
- MiniLM: 0.840, as the retrieval eval predicted (no better than TF-IDF). Not pursuing.
- Latency is the blocker. 82 s is per question and real, not a bug: the run took ~7 minutes vs ~1 for
  TF-IDF. The model call is 1.3 s p50 / 2.0 s p95; the rest is the reranker waiting for CPU. Alone, m3
  needs ~1.7 s of full-CPU time per question, so 12 in flight queue to ~20 s each at best, worse with 12
  ONNX runs fighting over the same cores. Even MiniLM goes from 0.5 s alone to 7 s at concurrency 12.
- To fit 10.8 s with 12 in flight, reranking has to cost about 0.6 s of CPU per question, ~3x less than m3.

### Hosted rerankers? Checked the rules

- Reproduction runs `scripts/reproduce.sh` on "a plain Linux box with no GPU", with egress restricted to
  the reviewer's metered gateway (OP-05 problem page, EVALUATION_PROTOCOL.md). The gateway is
  OpenAI-compatible, so a Cohere/Voyage/Jina rerank API or my own GPU endpoint wouldn't be reachable
  during review. MODELS.md allows rerankers, but the egress rule decides it.
- Using the chat model itself as a reranker doesn't fit the token bar (10 passages is ~1,000 input tokens).
- So the reranker has to run locally on CPU, and the reviewer's box (cores unknown) is the target, not my
  M1 Air. The laptop is a fair proxy, not the bottleneck.

### Jina reranker turbo (retrieval, free eval)

`RERANK_MODEL=jinaai/jina-reranker-v1-turbo-en`, 10 candidates, BM25 base. Run (mine):
`retrieval-bm25-rerank-20261116T130926Z`.

- Fast enough (search p50 0.25 s, p95 0.44 s alone) but no better than BM25 alone: recall@1 0.571,
  recall@3 0.857, recall@5 0.916, MRR 0.717.
- Fixes `REG_177`, `CON_069`, `REG_172` (rank 1), `REG_165` only to 5; `REG_167` and `NUM_107` not found.
- Fails the recall@5 >= ~0.95 bar. Small rerankers so far (MiniLM, jina turbo) are fast but not good
  enough; m3 is good but too slow.

### Free-credit options (Deployment.inc's FREE_CREDITS.md)

- Modal GPU, Voyage embeddings and rerankers, free LLM tiers: none reachable at review time (CPU-only box,
  egress only to the gateway). Modal could only speed up my own experiments.
- Observability (Langfuse etc.) and vector databases: not needed; traces are already files and the corpus
  fits in memory.

### Plumbing

- `EMBED_MODEL` in `.env` picks the dense embedding model (default bge-small), like `RERANK_MODEL`.
  Added by the coding agent at my request.

### Bigger embedders, and a bug in how queries were embedded (retrieval, free eval)

Idea: only the smallest embedder had been tried. An embedder only encodes the question at query time
(passage vectors are cached), so a bigger one costs milliseconds, not seconds. If dense got close to BM25,
RRF hybrid might finally pay off. I ran bge-base, snowflake-arctic-embed-m and mxbai-embed-large.

Snowflake came out terrible (dense recall@5 0.655), which looked wrong for a model that strong. It was a
bug: snowflake and mxbai expect a fixed instruction in front of every search query ("Represent this
sentence for searching relevant passages: "), and fastembed doesn't add it. Our code comment claimed it
did. The coding agent added it per model and reran the affected runs. For bge v1.5 the instruction is
optional and it was a wash here (bge-small slightly worse with it, bge-base's hybrid slightly better), so
bge stays without it.

| Embedder (size)          | Dense recall@5 | Hybrid recall@5 | Hybrid MRR | Search p50 | Runs (dense / hybrid)  |
| ------------------------ | -------------- | --------------- | ---------- | ---------- | ---------------------- |
| bge-small (33M)          | 0.832          | 0.874           | 0.714      | ~18 ms     | Nov 15 runs            |
| bge-base (110M)          | 0.840          | 0.899           | 0.723      | ~60 ms     | `132919Z` / `132938Z`  |
| snowflake-m, no prefix   | 0.655          | 0.824           | 0.656      | ~70 ms     | `134002Z` / `134018Z`  |
| **snowflake-m, prefix**  | **0.882**      | 0.908           | **0.752**  | ~70 ms     | `134345Z` / `134400Z`  |
| mxbai-large (335M)       | 0.866          | 0.916           | 0.747      | 190-250 ms | `140230Z` / `143837Z`  |
| BM25 / TF-IDF            |                | 0.916 / 0.924   | 0.760 / 0.753 | ~1 ms   |                        |

Also run with the instruction, kept for the record: bge-small (`134412Z` / `134416Z`: 0.815 / 0.866) and
bge-base (`134317Z` / `134329Z`: 0.840 / 0.916). Current code no longer adds it for bge.

- Bigger helped, but not enough. Hybrid tops out around 0.91 at top 5 and never beats plain TF-IDF.
- `NUM_107` never shows up in any embedder's top 20, so the "destroyed vs preserved" idea was wrong:
  meaning-based search doesn't find it either. Skipped bge-large and Qwen3 since mxbai didn't move it.
- Lesson: read the model card before judging a model. The snowflake number was a bug of mine, not the model.

### bge-reranker-base (retrieval, free eval)

Run (mine): `retrieval-bm25-rerank-20261116T145340Z`, 10 candidates. Recall@5 0.924, MRR 0.772, search
p50 1.5 s / p95 2.5 s alone. Same top 5 as TF-IDF in effect: gains the 4 reworded misses, loses 4 that are
currently right (`REG_082`, `REG_098`, `REG_168`, `internal-004`). And nearly as slow as m3: half the
parameters but not quantized, so the int8 m3 runs about as fast. No.

### m3, properly repeated (paid)

The earlier "repeat" had run MiniLM by mistake, so I ran m3 again with the settings pinned in `.env`:
`...-bm25-rerankk5-t0-m3c10-r2-20261116T145728Z`, concurrency 12, graded with the judge.

|                       | m3 run 1  | m3 run 2  | TF-IDF (x2)   | Bar       |
| --------------------- | --------- | --------- | ------------- | --------- |
| Answer accuracy       | 0.882     | 0.882     | 0.849 / 0.849 | >= 0.88   |
| Temporal (19)         | 0.895     | 0.895     | 0.789 / 0.789 | >= 0.88   |
| Contradiction (8)     | 1.000     | 1.000     | 0.875 / 0.875 | >= 0.88   |
| Coverage              | 0.975     | 0.975     | 0.950 / 0.941 | >= 0.87   |
| Quote supports answer | 0.952     | 0.921     | 0.908 / 0.974 | >= 0.82   |
| p95 latency (conc. 12)| 82 s      | 127 s     | 1.8 s (conc. 4) | <= 10.8 s |

- Same accuracy twice, only 4 questions flipping (2 each way: `NUM_108`, `NUM_119` / `NUM_074`, `REG_134`).
  The quality gain is real: m3 is the only change so far that clears the accuracy, temporal and
  contradiction bars together.
- Latency got worse (127 s), but my Mac was also running Notion, Chrome, VS Code and Claude desktop.

### Queueing the reranker (paid, latency only)

Twelve m3 calls in flight were fighting over the same CPU cores, each one trying to use all of them. The
coding agent added a lock so only one rerank runs at a time (12 questions queue instead), plus an optional
`RERANK_THREADS` cap and a test that two reranks never overlap. Ran once more with every other app closed:
`...-m3c10-serial-20261116T155456Z` (not graded; accuracy is already settled).

- p95 82 s / 127 s -> **25.6 s** (p50 22.9 s, max 26.6 s), whole run 276 s for 146 questions.
- That's the floor on this machine: m3 needs ~1.9 s of CPU per question, so with 12 in flight each
  question waits behind ~11 others. The lock removed the fighting, not the work.
- Still 2.4x over the 10.8 s bar. m3 would need a machine roughly 2.5x faster than an M1 Air, and the
  review box is "a plain Linux box with no GPU" of unknown size.

### Where retrieval lands

- Rerankers: the fast ones (MiniLM, jina turbo) aren't accurate enough; the accurate one (m3) is too slow
  on CPU at concurrency 12. Embedders and hybrid plateau around 0.91.
- **Keeping TF-IDF top 5.** m3 goes into DECISIONS.md as the change that won on quality and lost on
  latency. If Deployment.inc says the review box is much bigger than my laptop, it comes back.
- Two days of retrieval work and the pipeline didn't change. Still worth it: I know why TF-IDF stays, what
  the best alternative buys (+4 questions), and what it costs.

## 2026-11-17

### Not-permitted refusals (retrieval signal, one change)

The problem: a public user asking about a legal-only rule has to hear "you're not permitted to see this",
not "there's no such rule". We were at 0 of 21, because the model only ever sees passages the requester
may read, so "withheld" and "missing" look the same to it.

The signal: score every passage before the role filter and look at where the blocked ones land. On dev
(TF-IDF), the single best passage in the whole corpus is blocked for 19 of the 21 not-permitted
questions, and for 0 of the 65 answerable public/ops questions. So the rule is as simple as it gets:
**if the best match is one you can't see, refuse as not permitted**, before the model is called. No
threshold to tune.

Leak safety was the design constraint. `search_with_access()` scores once and returns the visible hits
plus three numbers (best visible score, best blocked score, rank of the best blocked passage). No blocked
id, title or text leaves retrieval, so none can reach the prompt, the answer or the trace. A test checks
exactly that.

Written by me: `check_access`, `is_not_permitted`, and `TfidfRetriever.scores`. Scaffold by the coding
agent: the `AccessCheck` shape, `search_with_access`, the pipeline wiring (refuse without calling the
model), a free `access-eval` command and the tests. My first `check_access` had two bugs the tests caught:
the visible score was never set when something was blocked (a `for/else` that never reached `else`), and
the rank was computed among blocked passages only instead of among all of them.

Free check (`access-tfidf-20261116T185052Z`): **19/21 caught (0.905), 0 false alarms** on 119 answerable
and 6 out-of-corpus questions. Same as the reference pipeline's 0.9048, so they likely use the same idea.

The two misses:

- `NUM_136`: the question says "draft letter of offer", which also appears in an unrelated public passage,
  so that passage edges out the legal one (0.341 vs 0.309). The model then reads it, finds no fee rule,
  and says "not in corpus". A second rule ("model refused and a blocked passage was in the top 3 ->
  not permitted") would catch it, but would also relabel two answerable questions the model wrongly
  refuses (`TMP_064`, `REG_165`) as "not permitted", which tells the user something is hidden from them
  when it isn't. +1 question for a new kind of wrong answer. Skipped.
- `TMP_013`: an ops user asks which regulations set up the mutual-fund framework. The gold passage is
  legal-only, but plenty of ops passages say "SEBI (Mutual Funds) Regulations, 1996", and the model
  answers exactly that from them in both runs. A correct answer from documents the user may see; the
  dataset only expects a refusal because its chosen evidence sits in a legal document. Leaving it.

Answer runs at concurrency 12: `...-tfidfk5-t0-access-20261116T185648Z`, `...-access-repeat-20261116T185713Z`.

|                           | Before (question date, x2) | Access run 1 | Access run 2 | Bar       |
| ------------------------- | -------------------------- | ------------ | ------------ | --------- |
| Not-permitted             | 0.000 / 0.000              | **0.905**    | **0.905**    | >= 0.87   |
| Answer accuracy           | 0.849 / 0.849              | 0.866        | 0.832        | >= 0.88   |
| Temporal (19)             | 0.789 / 0.789              | 0.895        | 0.737        | >= 0.88   |
| Contradiction (8)         | 0.875 / 0.875              | 0.875        | 0.875        | >= 0.88   |
| Coverage                  | 0.950 / 0.941              | 0.958        | 0.933        | >= 0.87   |
| Quote supports answer     | 0.908 / 0.974              | 0.942        | 0.931        | >= 0.82   |
| Input tokens per question | 937                        | 818          | 818          | <= 1,005  |
| p95 latency               | 1.8 s (concurrency 4)      | **2.3 s**    | **1.9 s**    | <= 10.8 s |

Verbatim 1.0, out-of-corpus 1.0 with 0 fabricated, role violations 0 in both.

- Not-permitted fixed: 19/21 in both runs, as the free check predicted. Those 19 skip the model, so
  average input tokens drop from 937 to 818.
- Accuracy unchanged on average (0.849): answerable questions take the same path as before. The run-to-run
  gap (103 vs 99 correct) is mostly the old date problem: run 2 refused `TMP_064`, `TMP_066`, `TMP_077`
  again. 97 of 146 answers were identical text despite temperature 0.
- First concurrency-12 latency for the pipeline that ships: p95 ~2 s, a fifth of the bar.

### Closing the accuracy gap with prompts (four tries, one kept)

Starting point: ~101 of 119 correct (0.849) over four runs; the bar needs 105. From the error breakdown,
the steady failures were 6 retrieval misses, 5 maths/date slips with the right passage in hand, 2 misreads,
3 wording or judge cases, and the old question-date problem. Retrieval stays TF-IDF, so this was all prompt.

| Try | Runs (correct of 119) | Temporal | Contradiction | Tokens in / out | Kept? |
| --- | --- | --- | --- | --- | --- |
| Baseline (access runs, question date always shown) | 101, 101, 103, 99 | ~0.80 | 0.875 | 818 / ~120 | |
| "State values you calculate; give the date or number" | 89 (one run) | 0.421 | 0.875 | | No |
| `working` scratchpad field | 99, 100 | 0.737 | 0.875 | 887 / 179 | No |
| `working` + standalone answers + date only when asked | 103, 100 | 0.842 / 0.895 | 0.750 | 908 / 214 | No |
| **Date only when asked** | **103, 102** | **0.895 / 0.895** | 0.875 | **791 / 116** | **Yes** |

Runs: `...-t0-computed-20261116T195845Z`, `...-t0-working-20261116T201940Z` (+ repeat),
`...-t0-standalone-date-20261116T203529Z` (+ repeat), `...-t0-date-only-20261117T053703Z` (+ repeat).

- **"Give the date or number"** made answers terse, and the judge marks an answer wrong when it drops a
  condition the gold has. "Three years." instead of "three years from commencement of production or
  allotment, whichever is later". Lost 15, gained 1. Reverted after one run.
- **`working` scratchpad** (my idea from the error breakdown, built by the coding agent): a JSON field
  before the answer for notes and arithmetic, kept in the trace only. The notes were sensible and fixed
  `TMP_040`, but the model moved its explanation into `working` and kept a bare result in `answer`
  ("introduced on 15-06-2023", dropping which amendment). Net -1.5.
- **`working` + "answer must stand on its own"** won back the trimmed answers, but longer answers brought
  new extra claims the judge penalises, and its notes talked `CON_036` from "Yes" into "No" (contradiction
  0.875 -> 0.750). Net zero, ~90 more tokens per question. Dropped.
- **Question date only when the question asks about a point in time** (currently, at present, today, now,
  as of, as on, in force on). On dev only 4 questions qualify and 3 of those are role-blocked anyway, so
  for answerable questions the placeholder 2020-01-01 is simply gone. `TMP_064` (1/4 -> 2/2) stops
  refusing, the other date questions stay right, temporal passes in both runs, and the prompt is smaller.
  One new miss, `REG_111`, adds an extra sentence the gold doesn't have. Code by the coding agent at my
  request; the cue list was checked against dev first, since wider cues ("latest", "at the time of")
  mostly matched questions that don't need a date.

Bars now: everything passes except accuracy (0.866 / 0.857 vs 0.88, ~2-3 questions short) and
contradiction (7/8, one short). Of the 15 always-wrong questions, 6 are retrieval misses only m3 fixed
(including `CON_069`, the contradiction one), 5 are reasoning slips that move a question or two between
runs, 4 are wording or extra claims. I think this is about the ceiling for prompt changes on TF-IDF.

### Retrieval, step by step (summary)

The number that matters is recall@5: how often the right passage is in the 5 that reach the model.
TF-IDF set the bar at 0.924.

| #  | Step                                          | Recall@5    | Search time (1 question) | What happened                                                                                              | Verdict            |
| -- | --------------------------------------------- | ----------- | ------------------------ | ---------------------------------------------------------------------------------------------------------- | ------------------ |
| 1  | TF-IDF (baseline)                             | **0.924**   | ~1 ms                    | Right document almost always (0.979), sometimes the wrong section. 6 questions miss entirely              | Ships              |
| 2  | BM25                                          | 0.916       | ~1 ms                    | Within 1-2 questions of TF-IDF everywhere. Lifted 2 of the 6 misses into the top 5                        | No better          |
| 3  | Dense, bge-small                              | 0.832       | 18 ms                    | Much worse overall (exact terms need keywords), but found 4 of the 6 reworded misses                      | No                 |
| 4  | Hybrid BM25 + dense (RRF)                     | 0.874       | 18 ms                    | Fusion rewards agreement; the weak dense side dragged BM25's best hits down (#1 -> #23). Gained 4, lost 9 | Worse than either  |
| 5  | + MiniLM reranker, top 20                     | 0.891       | 0.5 s                    | Fixed reworded misses, but picks "same topic" over "has the number". Answer run 0.840                      | No                 |
| 6  | + m3 reranker, top 20                         | **0.966**   | 4.2-4.6 s                | First real win: 5 of 6 misses to rank 1-2                                                                   | Too slow           |
| 7  | m3, top 10                                    | 0.950       | 1.7 s                    | Answer runs 0.882 twice, temporal 0.895, contradiction 1.0: every quality bar passed                       | Too slow           |
| 8  | m3 at concurrency 12                          |             | p95 82 s -> 25.6 s queued | ~1.9 s of CPU per question = ~22 s floor with 12 in flight on an M1 Air                                    | Parked (10.8 s bar) |
| 9  | Jina turbo reranker                           | 0.916       | 0.25 s                   | Fast enough, no better than BM25                                                                            | No                 |
| 10 | bge-reranker-base                             | 0.924       | 1.5 s                    | Same as TF-IDF, nearly as slow as m3                                                                        | No                 |
| 11 | Bigger embedders -> hybrid                    | 0.899-0.916 | 60-250 ms                | bge-base, snowflake, mxbai plateau around 0.91. Snowflake first looked terrible: a missing query prefix (my bug) | No            |
| 12 | Hosted rerankers or embeddings                | n/a         |                          | Review box is CPU-only and can only reach the model gateway                                                 | Ruled out          |

Where it landed: TF-IDF top 5 ships. m3 is the one change that clears the quality bars but can't meet the
latency bar on CPU (DECISIONS #1); it comes back if the evaluation machine is big enough. Outside retrieval,
same TF-IDF: accuracy 0.798 -> 0.861 (support-quote fix, temperature 0, date fix), not-permitted 0 -> 0.905
(access check), p95 ~2-3 s at concurrency 12.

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
call to extract the date; we went with reading the wording instead (DECISIONS #3), implemented by the coding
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
  19/21, 0 false alarms; DECISIONS #2).
- Our own gold was too strict once: "No more than 60 days ahead (and no earlier than today)" failed a correct
  "60 days" for a fact the question didn't ask. Trimmed to "No more than 60 days ahead".
- Still failing on v2, judged: answers that are right but don't say the rule changed, and the withdrawal with no
  replacement read as "not in corpus". A prompt rule for both was in the prompt and ignored: rules 3-4 only
  allow facts that are in the quote, and "replaced" is in the header, not the text. Dropped it rather than
  loosen the quote rules, which hold citation support at ~0.95. Known limitation, written up in DECISIONS #3.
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

### Medium reasoning: fixes the hard ones, breaks the easy ones (paid, not shipped)

The question: of the 11 answerable questions wrong with the right passage in hand, 4 are arithmetic or date
counting and 2 are misreads. That's what reasoning is for, and the "low reasoning buys nothing" result was from
Nov 14, before the date fixes, at 68 reasoning tokens per question. A stronger model isn't an option
(budget class only, and gpt-5.4-mini is the newest dated mini). Pass bar set before running: an average of at
least 107 correct, temporal up in both runs, output tokens at or under 743, refusals no worse.

Runs: `...-medium-tfidf-densek6-reason-medium-20261118T151047Z`, `-r2-...151703Z`, `-r3-...153813Z`,
`-r4-...154248Z`. Shipped setup, reasoning medium, temperature unset (reasoning rejects 0), batch path at
concurrency 12.

|                          | none (3 runs)            | medium (4 runs)                    | Bar       |
| ------------------------ | ------------------------ | ---------------------------------- | --------- |
| Correct of 119           | 105, 104, 104 (avg 104.3) | 101, 106, 103, 104 (avg **103.5**) | 105       |
| Temporal (19)            | 0.842, 0.842, 0.789      | 0.842, **1.000**, 0.842, 0.947     | >= 0.88   |
| Contradiction (8)        | 1.0, 0.875, 1.0          | 0.875, 0.875, 1.0, 1.0             | >= 0.88   |
| Quote supports answer    | ~0.94                    | 0.949, 0.902, 0.934, 0.872         | >= 0.82   |
| Output tokens per question | 118                    | 291-308 (reasoning ~185)           | <= 743    |
| p95 latency (batch, c12) | 2.3-2.8 s                | 10.7, 5.7, 5.5, 6.8 s              | <= 10.8 s |
| Cost per question        | $0.0012                  | $0.0020                            |           |

Out-of-corpus 1.0 with 0 fabricated, not-permitted 0.905, role violations 0 in all four. One truncated reply
(2,000 tokens, all reasoning) in run 1.

- It fixed what I expected: `REG_134` 4/4 (0/3 before), `NUM_009`, `TMP_040`, `TMP_066` 3/4 (all 0/3),
  `NUM_124` and `TMP_049` 2/4 (0/3). Temporal clears the bar on average (0.908).
- It broke a spread of questions that were stable at none: `REG_188` 1/4 (3/3), `NUM_039`, `NUM_103`, `REG_164`
  2/4 (3/3), and 3/4 on eleven others. Reading them: the answer drops a condition or the computed number
  ("No. ... not more than ten per cent", without the 10.5%), because the working stays in the hidden reasoning.
  So I was wrong that hidden reasoning avoids the `working` scratchpad's failure; it does the same thing,
  less often. `NUM_010` got worse: 30 July in every run (gold 29 July, an off-by-one on 120 days).
- Net: -0.8 correct per run. Fails the bar on accuracy. Latency also gets close: one dev run had p95 10.7 s, and
  held-out ran ~2.4x dev's p95 at none.
- Routing reasoning to "calculation" questions only, simulated from these runs (free): calculation words alone
  route 26 of 119 and give 102.8 expected correct; any digit routes 103 and gives 104.0. No cue beats none
  (104.3), because the losses are in the same kinds of questions as the wins.
- Decision: stay at reasoning none, temperature 0. The four runs are in `results/raw/` and the manifest
  (spend now $9.10).

