# Decisions

Three decisions that shaped the results. For each: what I first thought, the options I weighed,
the constraint that mattered, the experiment that changed (or didn't change) my mind, what I
picked, and what would make me go back on it. Run ids point to `results/raw/`.

## 1. Which model writes the answers, and how much it reasons

**Status:** options and plan written 2026-11-14; experiment pending.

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
  self-preference bias, and a reviewer would be right to discount those numbers. It also retires
  on 14 Jan 2027.
- `gpt-6-luna` is cheaper still, but it isn't named mini or nano and only has an alias, while the
  rules ask for an exact dated snapshot. I'd ask Deployment.inc before using it.

**Options I'm testing** (same TF-IDF top-5 retrieval, same prompt, all 146 dev questions):

| Option | Price in / out per 1M | Why it's in |
| --- | --- | --- |
| `gpt-5.4-mini-2026-03-17`, reasoning none | $0.75 / $4.50 | No thinking tokens, so output should be close to just the answer |
| `gpt-5.4-mini-2026-03-17`, reasoning low | same | Does a little thinking buy accuracy, and at what token cost? |
| `gpt-5.4-nano-2026-03-17`, reasoning none | $0.20 / $1.25 | Cheap floor. If it's close, the mini isn't earning its price |

Prices are from the official model pages, read 2026-11-14 (also in `prices.py` and each run's
`run.json`).

**What I'll compare:** answer accuracy (overall, temporal, contradiction), verbatim and support
rates, coverage, output tokens per question, p95 latency, cost per question.

**Result:** _(fill in from `policybook compare` once the runs are in)_

**What I picked:** _(pending)_

**What would make me reverse it:** _(pending)_

## 2. Where role filtering happens

**Status:** decided for now; revisiting with the refusal work (Nov 20).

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

**What would make me reverse it.** The "not permitted" refusals. To say "you're not allowed to see
this" instead of "there's no such rule", the system has to know a better passage exists and was
withheld. If I can't get that signal cleanly with filtering inside the retriever, I'll score
everything first and filter right after, while still making sure blocked text never reaches the
prompt.

## 3. (to be written)

Likely candidates: how the system decides to refuse (out of corpus vs not permitted), or how it
picks the version of a rule that was in force on the question's date. At least one of these three
has to be about something that failed or didn't settle.
