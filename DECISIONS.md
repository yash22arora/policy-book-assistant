# Decisions

Three decisions that shaped the results. For each: what I first thought, the options I weighed,
the constraint that mattered, the experiment that changed (or didn't change) my mind, what I
picked, and what would make me go back on it. Run ids point to `results/raw/`.

## 1. Which model writes the answers, and how much it reasons

**Status:** decided 2026-11-14 after six graded dev runs.

**What I first thought.** The obvious move was to use the reference model, `gpt-5-mini-2025-08-07`,
so my numbers line up with theirs. When I went to the OpenAI model pages I found a newer mini,
`gpt-5.4-mini-2026-03-17`, and my first instinct was to run it at high reasoning, since these
questions are about reading regulations carefully.

**What changed my mind before running anything.**

- `gpt-5-mini` shuts down on **11 Dec 2026** (OpenAI deprecations page). That's four days after
  the submission deadline. The reviewer runs my service on hidden questions and an update pack,
  so building on a model that disappears during review felt like a bad bet.
- The cost bar is in **tokens**, not dollars: about 1,005 input and 743 output tokens per question,
  with p95 latency under 10.8 s. Reasoning tokens are billed as output. High reasoning would spend
  the output budget on thinking and push latency up, which is the opposite of what the bar rewards.
- `gpt-4.1-mini` is cheap but it's also the grader's judge. Grading a model with itself invites
  **self-preference bias**, and a reviewer would be right to discount those numbers. It also retires
  on 14 Jan 2027.
- `gpt-6-luna` is cheaper still, but it isn't named mini or nano and only has an alias, while the
  rules ask for an exact dated snapshot. I'd ask Deployment.inc before using it.

**Options I'm testing** (same TF-IDF top-5 retrieval, same prompt, all 146 dev questions):

| Option                                    | Price in / out per 1M | Why it's in                                                      |
| ----------------------------------------- | --------------------- | ---------------------------------------------------------------- |
| `gpt-5.4-mini-2026-03-17`, reasoning none | $0.75 / $4.50         | No thinking tokens, so output should be close to just the answer |
| `gpt-5.4-mini-2026-03-17`, reasoning low  | same                  | Does a little thinking buy accuracy, and at what token cost?     |
| `gpt-5.4-nano-2026-03-17`, reasoning none | $0.20 / $1.25         | Cheap floor. If it's close, the mini isn't earning its price     |

Prices are from the official model pages, read 2026-11-14 (also in `prices.py` and each run's
`run.json`).

**What I'll compare:** answer accuracy (overall, temporal, contradiction), verbatim and support
rates, coverage, output tokens per question, p95 latency, cost per question.

**Result.** Before the prompt fix: mini-none 0.798 accuracy, mini-low 0.815, nano-none 0.714
(temporal 0.58, coverage 0.81, below the bar). After the fix (decision 3): mini-none 0.781 and 0.832 on
two identical runs, mini-low 0.798. Low used ~55% more output tokens (213 vs 139 per question), added a
second at p95 and refused a bit more (coverage 0.891 vs 0.92).
(`...-20261114T161437Z`, `...-162912Z`, `...-163949Z`, `...-171928Z`, `...-172435Z`, `...-172909Z`)

**What changed my mind.** I expected low reasoning to win on the careful-reading questions. It didn't. The
two identical none runs differ by 0.05, so low's edge is inside the noise, while its cost is not.

**What I picked.** `gpt-5.4-mini-2026-03-17` at reasoning effort none, temperature 0. Temperature 0 came
later: it doesn't change the level, but it cut the gap between identical runs from 0.059 to 0.016, which
makes every later comparison easier to trust (EXPERIMENT_LOG, 2026-11-15).

**What would make me reverse it.** If low (or another budget model) beats none by more than the
run-to-run noise on the same prompt across at least two runs each, especially on temporal questions,
and still fits the output and latency bars. Also if the date-handling work needs real multi-step
reasoning that none can't do.

## 2. How the question's date is used

**Status:** decided 2026-11-15, tightened 2026-11-17. Found by reading failures, not by planning.

**What I first thought.** Every question comes with an `as_of` date, so the model should answer as of that
date: show it in the prompt and tell the model to use the version in force then. That felt like the whole
point of the temporal questions.

**What went wrong.** Temporal was my weakest slice (0.684 at temperature 0). Reading the failures, the
model was refusing "when was X introduced?" questions with the right passage at rank 1, because X came
after the as-of date, and in one case it counted a five-year requirement from 2020 instead of the facts
in the question. Then I checked the data: as-of is 2020-01-01 for 94 of 146 dev questions (16 of 19
temporal), and the gold answers mostly ignore it ("introduced 4 July 2023" with as-of 2020). It behaves
like a default value, and my prompt made the model treat it as a hard constraint.

**Options.**

- Drop the date from the prompt. Simplest, but the hidden set may have real point-in-time questions, and
  then the model has nothing to go on.
- Keep it, but change what it's for: call it the question date, use it only when the question asks what
  applied at a particular time ("currently", "before the amendment"), and never let it drive refusals,
  "not yet in force" calls or duration counts otherwise.

**The constraint that mattered.** Fix the dev failures without hiding information a real point-in-time
question would need.

**Evidence.** One prompt change, same size prompt, two runs at temperature 0 against two before it:
temporal 0.684 / 0.684 -> 0.789 / 0.789, accuracy 98-100 -> 101 / 101 of 119, coverage 0.916 -> 0.950 /
0.941. Three of the four target questions now correct in both runs; nothing else regressed
(`...-t0-question-date-20261114T204306Z`, `...-repeat-20261114T204801Z`).

**What I picked.** Keep the date, label it the question date, use it only for point-in-time questions.

**Second round (2026-11-17).** "Ignore it otherwise" wasn't enough: the model still refused `TMP_064`
and counted from 2020 on `NUM_124` in some runs. So now the code decides. The date is shown only when the
question says it's about a point in time (currently, at present, today, now, as of, as on, in force on),
and the prompt says a date is only given in that case. On dev that leaves 4 questions with a date, 3 of
them role-blocked. Two runs: 103 / 102 correct (from ~101), temporal 0.895 in both, prompt 27 tokens
smaller (`...-t0-date-only-20261117T053703Z` and repeat).

**What I picked.** Show the question date only for point-in-time questions, decided by a short cue list
in code (`date_matters()`).

**What would make me reverse it.** Held-out or update-pack questions that depend on the date but are
phrased in a way the cue list misses ("effective for FY 2026-27", "on 1 April 2025"). The fix is to widen
one regex, and the free dev check shows straight away whether that drags the placeholder date back into
questions that don't need it.

## 3. How the model quotes its evidence

**Status:** decided 2026-11-14. This one started as a failure.

**What I first thought.** Ask for "a short span that supports the answer". Short quotes are easier to
copy verbatim, and verbatim was the bar I was worried about.

**What went wrong.** Verbatim came out at 1.0, but citation support was 0.52 against a bar of 0.82. When
I dug into the grader, the support judge only sees the quote, not the passage, and asks whether a reader
could verify the answer's key facts from that quote alone. My prompt made the model split one answer
across two or three partial quotes. First citations supported the answer 65% of the time, second ones
30%, third and later 0%. Even 65 of 132 quotes from the correct passage failed, just for being partial.

**Options.**

- Keep short quotes and change the answer to match one quote. Answers lose detail.
- Ask for one self-contained quote: a contiguous span (one or more consecutive sentences) holding every
  key fact, answer only what the quote says, and add a second citation only if it supports the whole
  answer on its own.
- Merge several quotes in code after the model replies. Breaks verbatim, so no.

**Evidence.** One prompt change, nothing else: support went to 0.930 and 0.965 on two runs (0.964 at
low), with accuracy and coverage flat (`...-171928Z`, `...-172435Z`, `...-172909Z`).

**What I picked.** The self-contained quote.

**What would make me reverse it.** The cost shows up elsewhere: longer quotes push output tokens or
the contradiction slice drops (questions comparing two versions need two quotes, and neither supports
the whole answer alone). It held at 7 of 8 on contradiction here, but that's only 8 questions, so I'm
watching it.

## 4. Where role filtering happens

**Status:** decided 2026-11-13, extended 2026-11-17 for "not permitted" refusals.

**What I first thought.** Filter after retrieval: get the top results, then drop anything the
requester can't see. It felt cleaner to keep the retriever "pure".

**Options.**

- Filter after retrieval. Simple, but a public user whose top 5 includes two legal passages only
  gets three back, and one forgotten check means a leak.
- Filter inside the retriever: skip passages the requester can't see and keep going until there
  are k. Restricted text never comes back at all.

**The constraint that mattered.** A single role violation fails the submission outright. So I want
the fewest places where restricted text could slip through.

**Evidence.** I checked the dev set: none of the 119 answerable questions has its gold passage
above the requester's role. So filtering inside the retriever costs zero recall on dev
(`retrieval-tfidf-20261113T112946Z`).

**What I picked.** Filter inside the retriever.

**What changed for refusals.** To say "you're not allowed to see this" instead of "there's no such
rule", the system has to know a better passage exists and was withheld. So retrieval now scores every
passage once, filters for the prompt as before, and also returns three numbers about what it withheld
(best visible score, best blocked score, rank of the best blocked passage). If the best match in the
whole corpus is blocked, it refuses as not permitted before the model is called. No blocked id, title or
text leaves retrieval, so a leak would need a bug in one small function, not a slip anywhere downstream;
a test checks the answer and trace for it. 19/21 on dev with 0 false alarms, the same as the reference's
0.9048 (`access-tfidf-20261116T185052Z`, answer runs `...-access-20261116T185648Z` and repeat).

**Later tweak (2026-11-18).** The blocked passage has to be clearly the best match, at least 10% above the best
visible one. On the update pack, once a withdrawn document was excluded, two unrelated passages nearly tied
(0.1327 blocked vs 0.1325 visible) and the system refused a public question as "not permitted". On dev any
margin from 1.0 to 1.2 gives the same 19/21 with 0 false alarms, so 1.1 isn't tuned to that case.

**What would make me reverse it.** A held-out set where answerable questions often have a blocked
passage on top (false alarms), or many blocked questions whose best match is visible (misses). The
free `access-eval` command shows both in seconds.

## 5. Whether to rerank retrieved passages (and what shipped instead)

**Status:** decided 2026-11-16. This one failed on latency, and it's the one I'd most like to reverse.

**What I first thought.** Retrieval was the biggest bucket of wrong answers (6 of 18), and all of them had
the right document but the wrong section ranked first. That's the textbook case for a cross-encoder
reranker, which reads the question and each passage together.

**Options.**

- Keep TF-IDF top 5 (recall@5 0.924).
- BM25, dense embeddings, or BM25 + dense with rank fusion: cheap, but none beat TF-IDF. Hybrid topped
  out around 0.91 even with bigger embedders, because rank fusion rewards agreement and the dense side
  kept dragging good keyword hits down.
- Rerank the top 10-20 with a cross-encoder. Tried four: MiniLM-L-6 (0.891) and jina turbo (0.916) are
  fast but no better; bge-reranker-base (0.924) is no better and slow; bge-reranker-v2-m3 int8 is clearly
  better (0.950 with 10 candidates, 0.966 with 20).
- A hosted reranker. Ruled out by the rules: review runs on a CPU-only Linux box whose network only
  reaches the metered model gateway.

**The constraint that mattered.** p95 latency of 10.8 s with 12 questions in flight, on a CPU.

**Evidence.** m3 with 10 candidates scored 0.882 accuracy on two answer runs (TF-IDF: 0.849 twice), with
temporal 0.895 and contradiction 1.0, so it clears three bars TF-IDF misses. But at concurrency 12 its
p95 was 82 s, and still 25.6 s after queueing reranks so they stop fighting over cores, on an idle M1 Air.
It costs ~1.9 s of CPU per question; with 12 in flight that's ~22 s of waiting no matter how it's
scheduled. Runs: `...-m3c10-20261116T083339Z`, `...-m3c10-r2-20261116T145728Z`,
`...-m3c10-serial-20261116T155456Z`.

**What I picked.** No reranker. At the time: TF-IDF top 5 (accuracy 0.849).

**What shipped in the end (2026-11-17).** A reworded-question stress test showed TF-IDF falls from 0.80 to
0.35 recall@5 when questions don't echo the documents, while the snowflake embedder holds 0.70. Fusing the
two (RRF) had failed, so I mix instead of fuse: TF-IDF's top 5 plus the embedder's best passage that TF-IDF
didn't pick, 6 passages in all. It can't lose anything TF-IDF finds, adds ~60 ms, and scored 105 / 104
correct (0.882 / 0.874) with contradiction 1.0 / 0.875. Cost: ~90 more input tokens (896 per question
averaged, 1,030 per model call). A shorter prompt to win those back cost 3 answers, so I kept the prompt.
The not-permitted check stays on TF-IDF's scores.

**What would make me reverse it.** A review box with several times my laptop's CPU, a reranker that keeps
m3's quality at a third of its cost (none found yet), or a rule change that lets a hosted reranker
through the gateway.

## 6. Which version of a document answers a question (freshness)

**Status:** decided 2026-11-18, tested on a synthetic update pack only (the reviewer's is private).

**What I first thought.** Use the question's as_of date: keep whatever was in force on that date.

**What changed my mind.** On dev the as_of date is a placeholder for most questions (decision 2), so it
can't be trusted on its own. And a question asked today can be about the past ("In February 2026...",
"Before version 2..."), which a single date can't express.

**Options.**

- Filter by as_of alone. Breaks dev (placeholder dates) and historical questions asked later.
- A second, small model call to extract the date the question is about. Allowed (budget-class, through the
  gateway), but it spends the per-question token budget, adds ~0.5-1 s, and mis-reads exactly the tricky
  phrasings ("before the 2019 amendment", "FY 2025-26").
- Read the wording, and only exclude when sure. No time words: a current question, superseded documents are
  excluded. "As of" / "currently": use the as_of date. Any other time reference (a year, a month, "before",
  "original", "amendment"): exclude nothing, and let the main model, which already reads the question,
  pick between versions using the effective dates in the headers.

**The constraint that mattered.** The reviewer's rule: a document in another's `supersedes` list must not be
cited as current. Historical questions may cite it.

**Evidence.** Synthetic pack (`data/freshness/pack.json`): a superseding version, an amendment, a withdrawal
notice, 8 questions per corpus version. v1: everything correct. v2: superseded cited as current 0 in every
run; answers changed where the rule changed (call hours, payment window); historical questions ("as of 1 March
2026", "in February 2026", "before version 2") answered from the old version. Dev unaffected: no published
document supersedes another, and the extra prompt rule only appears when two versions are retrieved.

**What I picked.** The wording-based rule (`time_reference()` + `excluded_docs()`), a header that says what a
document replaces, and a prompt rule for when two versions are both retrieved.

**What still breaks.** The judge marks some correct answers wrong because they don't say the rule changed
("09:00-18:00" without "version 2 replaced the old standard"), and a withdrawal with no replacement, asked as
"within how many days", comes back as "not in corpus" instead of "withdrawn". Both trace back to the quote
rules (only state what the quote says), which keep citation support at ~0.95. I tried a prompt rule for both;
the model ignored it, so I dropped it rather than loosen the quote rules.

**What would make me reverse it.** Freshness questions that depend on a date phrased in a way the wording
check misses; the fix is one regex, and the free checks show straight away whether it disturbs dev.

## Other choices worth noting

- **Short passage labels, but keep the document name.** The input token bar was the tightest one (994 per
  question against 1,005). The cheap fix was replacing long passage ids with `[P1]`..`[P5]`, but those
  ids were also the only thing telling the model which regulation a passage came from. So I grouped
  passages under one header per document (title and effective date) instead of dropping that context.
  Input fell to 902 with accuracy flat. It cost some coverage (0.92 -> 0.882), which turned out to be the date wording in the prompt,
  not the grouping: once rule 5 said to use the as-of date only to choose between versions, coverage
  came back to 0.924 / 0.908 over two runs (EXPERIMENT_LOG, 2026-11-15).
- **Local retrieval models only.** Hosted embedding and rerank APIs are out: review runs on a CPU-only box
  whose network only reaches the metered model gateway. I tried four local embedders (bge-small, bge-base,
  snowflake-arctic-embed-m, mxbai-embed-large) and four local rerankers; see decision 5 for where that
  ended (EXPERIMENT_LOG, 2026-11-15 and 2026-11-16).
