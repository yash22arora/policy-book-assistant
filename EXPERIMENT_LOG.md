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
