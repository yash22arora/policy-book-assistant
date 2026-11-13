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
  retrieval (RAG + BM25), or query rewriting, should.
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
