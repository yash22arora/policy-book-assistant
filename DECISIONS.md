# Decisions

Three decisions that shaped the system, in the format JUDGMENT_REVIEW.md asks for: what I first thought,
the options, the constraint that mattered, the evidence that changed my view, what I picked, and what would
make me reverse it. The first one is the failure. Smaller decisions are at the end. Dates point to
`EXPERIMENT_LOG.md`; run ids to `results/raw/` (prefix `answers-dev-gpt-5.4-mini-2026-03-17-none-` omitted).

## 1. Whether to rerank retrieved passages, and what shipped instead

**Status:** decided 2026-11-16, revised 2026-11-17. This one failed on latency, and it's the one I'd most
like to reverse.

**What I first thought.** Retrieval was the biggest group of wrong answers (6 of 18), and all six had the
right document but the wrong section on top. That's the textbook case for a cross-encoder reranker, which
reads the question and each passage together.

**Options.**

- Keep TF-IDF top 5 (recall@5 0.924 on dev).
- BM25, dense embeddings, or BM25 + dense with rank fusion (RRF). Cheap, but none beat TF-IDF. Fusion even
  made things worse (0.874): it rewards agreement, and the weaker dense side dragged good keyword hits down.
  Bigger embedders only lifted it to ~0.91.
- Rerank the top 10-20 with a local cross-encoder. Four tried: MiniLM-L-6 (0.891) and jina turbo (0.916) are
  fast but no better; bge-reranker-base (0.924) is no better and slow; bge-reranker-v2-m3 int8 is clearly
  better (0.950 with 10 candidates, 0.966 with 20). ColBERT (late interaction) as a middle ground: 0.857-0.874.
- A hosted reranker. Ruled out by the rules: review runs on a CPU-only box whose network only reaches the
  model gateway.

**The constraint that mattered.** p95 latency of 10.8 s with 12 questions in flight, on CPU.

**Evidence.** m3 with 10 candidates scored 0.882 on two answer runs (TF-IDF: 0.849 twice), with temporal
0.895 and contradiction 1.0: the only change that cleared all three. But at concurrency 12 its p95 was 82 s,
and still 25.6 s after I made reranks queue instead of fighting over cores, on an idle M1 Air. It needs ~1.9 s
of CPU per question, so 12 in flight means ~22 s of waiting however it's scheduled
(`bm25-rerankk5-t0-m3c10-20261116T083339Z`, `-m3c10-r2-20261116T145728Z`, `-m3c10-serial-20261116T155456Z`;
EXPERIMENT_LOG 2026-11-16).

Then a second question changed what shipped. Dev questions mostly reuse the documents' own words, which
flatters TF-IDF. On 40 dev questions reworded without the documents' terms (`data/stress/`), TF-IDF fell from
0.80 to 0.35 recall@5 while the snowflake embedder held 0.70 (EXPERIMENT_LOG 2026-11-17). The held-out
questions look like dev, so this is a risk check, not a forecast.

**What I picked.** No reranker. Instead of fusing scores, mix: TF-IDF's top 5 plus the embedder's best
passage TF-IDF didn't pick, 6 passages in all. It can't lose anything TF-IDF finds, adds ~60 ms, and recovers
0.575 on the reworded set. Answer runs: 105 and 104 correct, then 104 in the final run through the service
(accuracy 0.874, contradiction 1.0, temporal 0.789, p95 2.8 s; `tfidf-densek6-t0-mix5k6-20261117T093138Z`
and repeat, `loadtest-dev-c12-20261117T200718Z`). The cost is ~90 input tokens: 896 per question averaged,
1,030 per model call. Trimming the prompt to win them back cost 3 answers, so I kept it.

**What would make me reverse it.** An evaluation machine with several times my laptop's CPU (m3 comes back:
it's a setting, `RERANK_MODEL`), a reranker that keeps m3's quality at a third of its cost, or a rule change
that lets a hosted reranker through the gateway.

## 2. Where role filtering happens, and how "not permitted" is decided without leaking

**Status:** decided 2026-11-13, extended 2026-11-17, margin added 2026-11-18.

**What I first thought.** Filter after retrieval: take the top results, drop what the requester can't see.
It kept the retriever "pure". And I assumed the model could tell "withheld" from "missing" on its own.

**Options.**

- Filter after retrieval. Simple, but a public user whose top 5 holds two legal passages gets three back,
  and one forgotten check anywhere downstream is a leak.
- Filter inside the retriever: skip passages the requester can't see until there are k. Restricted text
  never leaves retrieval.
- For refusals: let the model decide "not permitted" from what it's shown, or give retrieval a signal.

**The constraint that mattered.** One role violation fails the submission outright, and the grader also
scores "not permitted" separately from "not in the corpus" (bar 0.87). Saying "there's no such rule" to a
compliance officer when there is one is the worst kind of wrong answer.

**Evidence.** None of the 119 answerable dev questions has its gold passage above the requester's role, so
filtering inside the retriever costs nothing on dev (`retrieval-tfidf-20261113T112946Z`). But the model was
at 0 of 21 on "not permitted": it only ever sees passages the requester may read, so withheld and missing
look the same to it. Scoring every passage before the filter showed a clean signal: for 19 of the 21
blocked questions the single best passage in the whole corpus is blocked; for 0 of 65 answerable
public/ops questions is it (EXPERIMENT_LOG 2026-11-17).

**What I picked.** Filter inside the retriever, and score every passage once. Retrieval returns the visible
hits for the prompt plus three numbers about what it withheld (best visible score, best blocked score, rank
of the best blocked passage). If a blocked passage is **clearly** the best match, the system refuses as "not
permitted" before calling the model. No blocked id, title or text leaves retrieval, so a leak would need a
bug in one small function rather than a slip anywhere downstream; a test checks the answer and the trace.
Dev: 19/21 (0.905) with 0 false alarms, the same as the reference pipeline's 0.9048
(`access-tfidf-20261116T185052Z`, `tfidfk5-t0-access-20261116T185648Z` and repeat). Those 19 also skip
the model, which saves tokens.

```mermaid
flowchart TD
    Q["Question + requester role"] --> S["Score all passages once<br/>(TF-IDF, before any filter)"]
    S --> V["Visible passages: TF-IDF top 5 + embedder's best new one<br/>(both role-filtered, versions in force)"]
    S --> C["Access check<br/>best visible score · best blocked score · blocked rank"]
    C -->|"blocked passage is #1<br/>and ≥ 10% better"| R["Refuse: not permitted<br/>no model call, no citations"]
    C -->|otherwise| P["Prompt with top 6 visible passages"]
    V --> P
    P --> M["Model answers or says 'not in corpus'"]

    subgraph Retrieval boundary
        S
        V
        C
    end
```

Blocked passages only ever move three numbers inside the retrieval boundary; nothing blocked reaches the
prompt, the answer or the trace.

"Clearly" came from a failure: on our synthetic update pack, once a withdrawn document was excluded, two
unrelated passages nearly tied (0.1327 blocked vs 0.1325 visible) and a public question was refused as
"not permitted". The blocked passage now has to beat the best visible one by 10%. On dev any margin from 1.0
to 1.2 gives the same 19/21 and 0 false alarms, so it isn't tuned to that case (EXPERIMENT_LOG 2026-11-18).

**What would make me reverse it.** A held-out set where answerable questions often have a blocked passage on
top (false alarms) or blocked questions whose best match is visible (misses). `policybook access-eval` shows
both in seconds, for free. The check needs every passage scored. The shipping mix and the cross-encoder
rerankers borrow it from their TF-IDF or BM25 base. Hybrid can't produce it, so `answer-eval` and the
service refuse to start with it instead of answering without the check.

## 3. How time is read from a question: the question date and document versions

**Status:** question date decided 2026-11-15, tightened 2026-11-17; versions decided 2026-11-18, tested on a
synthetic update pack only (the reviewer's is private). These are one decision: both come down to when a
question's date can be trusted.

**What I first thought.** Every question carries an `as_of` date, so answer as of that date: show it in the
prompt, and keep only the document versions in force on it.

**What went wrong.** Temporal was the weakest slice (0.684). The model refused "when was X introduced?"
questions with the right passage at rank 1, because X came after the as-of date, and counted a five-year
requirement from 2020 instead of the dates in the question. In the data, as-of is 2020-01-01 for 94 of 146 dev
questions (16 of 19 temporal) and the gold answers ignore it: it behaves like a placeholder. The same trap
applies to versions: filtering by as-of would hide the current rule from most questions, and a question
asked today can be about the past ("In February 2026...", "Before version 2...").

**Options.**

- Use as-of everywhere. Breaks dev and historical questions asked later.
- Drop the date. Simple, but real point-in-time questions then have nothing to go on.
- A second, small model call to extract the date a question is about. Allowed (budget class, through the
  gateway), but it eats the per-question token budget, adds ~0.5-1 s, and the hard phrasings ("before the
  2019 amendment", "FY 2025-26") are exactly where it would be wrong.
- Read the wording in code, and only act when sure: no time words = a current question; "as of" or
  "currently" = the as-of date is the time asked about; any other time reference (a year, a month, "before",
  "original", "amendment") = keep every version and let the main model choose, using the effective dates
  shown in each document's header.

**The constraint that mattered.** Fix the dev failures without hiding what a real point-in-time question
needs, and never cite a superseded document as current (the freshness rule).

**Evidence.** Question date: labelled "question date" and used only for point-in-time questions, temporal went
0.684 -> 0.789 in both runs (`tfidfk5-t0-question-date-20261114T204306Z` and repeat). The model still leaned
on it sometimes, so code now decides whether the date is shown at all: 103 / 102 correct, temporal 0.895 in
both runs, prompt 27 tokens smaller (`tfidfk5-t0-date-only-20261117T053703Z` and repeat). Versions: on the
synthetic pack (`data/freshness/pack.json`: a superseding version, an amendment and a withdrawal; 8 questions
per corpus version), v1 is all correct, and in every v2 run nothing superseded was cited as current, answers
changed where the rule changed, and historical questions, including ones asked after the change, used the
old version (`tfidf-densek6-t0-fresh*`; EXPERIMENT_LOG 2026-11-18). Dev is untouched: no published document
supersedes another.

**What I picked.** `time_reference()` reads the wording; `date_matters()` decides whether the question date is
shown; `excluded_docs()` drops versions not in force for current and point-in-time questions. Headers say what
a document replaces, and a prompt rule appears only when two versions of a document are both retrieved.

**What still breaks.** The judge marks some right answers wrong because they don't say the rule changed
("09:00-18:00" without "version 2 replaced the standard"), and a withdrawal with no replacement, asked as
"within how many days", comes back as "not in the corpus" instead of "withdrawn". Both come from the quote
rules (state only what the quote says), which hold citation support at ~0.95. A prompt rule for both was in
the prompt and ignored, so I dropped it rather than loosen the quote rules.

**What would make me reverse it.** Questions that depend on a date phrased in a way the cue lists miss ("on 1
April 2025" with no "as of"). The fix is one regex, and the free dev checks show straight away whether it
drags the placeholder date back into questions that don't need it.

## Smaller decisions

- **Model: `gpt-5.4-mini-2026-03-17`, reasoning none, temperature 0.** The reference `gpt-5-mini-2025-08-07`
  shuts down on 11 Dec 2026, during review; `gpt-4.1-mini` is the grader's judge (self-preference bias). On
  identical prompts, low reasoning was inside run-to-run noise (0.798 vs 0.781 / 0.832) for ~55% more output
  tokens and +1 s p95; nano fell below the coverage bar (0.81). Temperature 0 didn't change the level but
  cut the gap between identical runs from 0.059 to 0.016. Medium reasoning, retried at the end over four runs,
  fixed the arithmetic and misread questions (temporal 0.908 on average) but made other answers drop
  conditions. That gave 103.5 correct against 104.3, with p95 up to 10.7 s (EXPERIMENT_LOG 2026-11-14, -15,
  -18).
- **One self-contained quote per answer.** "A short supporting span" gave verbatim 1.0 but support 0.52: the
  support judge sees only the quote, and answers were split across partial quotes. Asking for one contiguous
  span holding every key fact took support to 0.93-0.97 with accuracy flat. The same rule is why some freshness
  answers don't mention what changed (decision 3) (EXPERIMENT_LOG 2026-11-14).
- **Short passage labels, but keep the document name.** Long passage ids pushed input to 994 tokens; `[P1]`..
  labels under one header per document (title, effective date) cut it to 902 without losing which regulation
  a passage came from (EXPERIMENT_LOG 2026-11-15).
- **Prompt changes that didn't ship.** A "give the date or number" rule made answers terse (-12 correct); a
  `working` scratchpad field moved the explanation out of the answer (-1.5); a shorter system prompt cost 3
  answers for 39 tokens. The lesson each time: the judge penalises answers that drop conditions
  (EXPERIMENT_LOG 2026-11-17).
- **Everything runs locally except the answer model.** Embeddings run on CPU (snowflake-arctic-embed-m,
  cached per passage so an update only embeds what changed); no hosted embedding or rerank API, since review
  traffic can only reach the model gateway.

## Coding-agent assistance

I built this with a coding agent (Claude). My split with it, also recorded entry by entry in
EXPERIMENT_LOG:

- **Written by me:** the TF-IDF retriever and the shared role-filtered `top_k`; the dense scorer and RRF fusion;
  the reranking step; the prompt (`build_messages`, schema, `parse_reply` rules, with the agent reviewing and
  later editing parts at my request); `check_access` and the "not permitted" rule; the service handlers
  (`healthz`, `ask`); the first version of `excluded_docs`.
- **Written by the agent, at my direction:** project scaffolding, the model client and pricing, the eval and
  grading commands, BM25, the embedding/reranker plumbing, ColBERT, the mixed retriever, the
  freshness pack and wording-based version logic, the load test, `reproduce.sh`, the manifest builder, and
  most tests. The paraphrase stress set was written by the agent from the question text only, without the
  passages.
- **What I checked myself:** I ran every paid evaluation and grading run on my machine and read the
  per-question results and traces before deciding anything; reviewed the agent's code before it was
  committed; and pushed back where the numbers didn't support a step (keeping m3 parked after re-running it
  twice, the reworded-question risk that led to the mix, the backdated-question gap in version handling).
