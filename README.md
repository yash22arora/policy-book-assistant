# Ask the Policy Book (OP-05)

A `POST /ask` service that answers compliance questions from a fixed policy corpus. Every answer quotes the
exact passage it rests on. It says "not in the book" when the answer isn't there, and "you are not permitted
to see this" when the answer exists in a document the requester's role can't see. It answers from the version
of a rule that was in force at the time the question asks about.

Everything runs on a CPU-only laptop. The only network call at answer time is to the model gateway.

## Where it stands

From one dev run through the service at concurrency 12 (`loadtest-dev-c12-20261117T200718Z`), graded by the
published `grader.py` with its judge. I picked this run as the final one before it ran. Two earlier runs of
the same setup scored 105 and 104 correct.

| Bar | Result | Target | |
| --- | --- | --- | --- |
| Coverage | 0.966 | >= 0.87 | passed |
| Answer accuracy | 0.874 (104 / 119) | >= 0.88 | **missed by one question** |
| Contradiction slice (8) | 1.000 | >= 0.88 | passed |
| Temporal slice (19) | 0.789 (15 / 19) | >= 0.88 | **missed** |
| Citations verbatim / supporting | 1.000 / 0.942 | >= 0.92 / >= 0.82 | passed |
| Out-of-corpus refusal / fabricated citations | 1.000 / 0 | >= 0.95 / 0 | passed (6 questions) |
| Role violations (deterministic checks) | 0 | 0 | passed |
| Role-blocked refused as "not permitted" | 0.905 (19 / 21) | >= 0.87 | passed |
| Tokens in / out per question | 896 / 118 | <= 1,005 / <= 743 | passed (1,030 per model call; see limitations) |
| p95 latency, concurrency 12 | 2.8 s dev, 6.8 s held-out | <= 10.8 s | passed |
| Cost | $0.0012 per question | | |

Freshness can't be scored before review, because the update pack is private. On my own synthetic pack,
answers change where the rule changed and nothing superseded is cited as current. The cases that still fail
are covered under [Required analysis](#what-breaks-under-the-update-pack). Total API spend for the whole
project: $9.10 (`results/manifest.json`).

## Reproduce

Needs Linux or macOS, Python 3.13 (installed by `uv` if missing) and an OpenAI-compatible gateway.

```bash
cp .env.example .env                  # set LLM_BASE_URL and LLM_API_KEY; the other defaults are what shipped
./scripts/reproduce.sh setup          # deps from uv.lock, pinned references, embedding model, warm index
./scripts/reproduce.sh test           # unit tests: no network, no API calls
./scripts/reproduce.sh results        # the submission's numbers (below)
```

| Mode | What it does |
| --- | --- |
| `setup` | Installs dependencies, fetches the challenge repo at the pinned commit, downloads the embedding model and embeds the corpus once. This is the only step that needs the internet. |
| `test` | Runs the unit tests (105), all with fake models. |
| `serve` | Starts `POST /ask` and `GET /healthz` on `$PORT` (default 8000), with the corpus from `$CORPUS_DIR`. `healthz` returns 503 until the index is ready. |
| `results` | Starts the service, sends the 146 dev questions at concurrency 12, grades them with the judge, then writes `results/manifest.json`, `results/answers_dev.jsonl` and `results/answers.jsonl` from that run. |
| `load-test [dev\|heldout]` | Same as `results`, but measures only: latency, tokens and cost. Dev runs are also graded. It never writes into `results/`. |
| `eval-dev` | The batch path, without the service: answer the dev set, then grade it. |
| `freshness` | Builds the synthetic update pack (corpus v1 and v2) and runs the same questions before and after. |

Every run writes to `results/raw/<run_id>/`: answers, a per-question trace (hits, tokens, cost, latency, raw
reply), the grade and the settings. Failed runs stay there too. The manifest lists every run. Three early
runs were deleted before I noticed the keep-everything rule, and the manifest says so.

For freshness, stop the service, point `CORPUS_DIR` at the new corpus and start it again. On startup the
index is rebuilt from the bytes in `CORPUS_DIR`. Embeddings are cached per passage text, so only new or
changed passages are embedded (about 1.5–3.5 s with a warm cache, 54 s cold on a 4-core box). Removed text
can't come back from the cache, because lookups only use the current texts.

### Pins

| What | Pinned to |
| --- | --- |
| Answer model | `gpt-5.4-mini-2026-03-17`, reasoning effort none, temperature 0 |
| Retrieval | TF-IDF's top 5, plus the embedder's best passage not already picked (6 passages) |
| Embedder | `snowflake/snowflake-arctic-embed-m` (local, CPU, via fastembed) |
| Challenge references | `d87699bb97de6504b33f681eed66918a4d433ba0` |
| Python dependencies | `uv.lock` |

All of these can be overridden from the environment (see `.env.example`). The values above are what every
claimed number was measured with.

## How a question is answered

1. **Pick the versions that may answer.** A question with no time words uses current documents. "As of" and
   "in force on" use the question's `as_of` date. Any other time reference ("in 2021", "before the
   amendment") keeps every version, and the prompt shows each document's effective date and what it
   replaces. (DECISIONS #3)
2. **Score every passage before any role filter.** TF-IDF scores the whole corpus. If the best match is in a
   document the requester can't see, and beats the best visible match by at least 10%, the service refuses
   as "not permitted" without calling the model. Only three numbers leave this step, never a blocked
   passage's id, title or text. (DECISIONS #2)
3. **Retrieve visible passages.** This is TF-IDF's top 5 plus one passage from the embedder. TF-IDF is hard
   to beat on the dev wording; the embedder covers reworded questions. (DECISIONS #1)
4. **One model call with a strict JSON schema.** Passages are grouped under their document's title and
   effective date. The model returns a status, the answer, and one self-contained verbatim quote per
   citation.
5. **Check before returning.** A quote that isn't verbatim in the passage it cites is dropped. If none
   survive, the answer becomes a refusal. A model failure returns HTTP 502, never a made-up refusal.

A retriever that can't run the access check in step 2 (hybrid fusion, with or without a reranker) is
refused at startup. The service
can't run without the role check.

## Required analysis

### Failure taxonomy: baseline to final

Baseline: `answers-dev-...-none-tfidfk5-20261114T161437Z`, TF-IDF top 5, the first prompt, no access check.
Final: the claimed run. Each dev question is put in exactly one bucket.

| Bucket | Baseline | Final | What moved it |
| --- | --- | --- | --- |
| Correct (of 119 answerable) | 95 | 104 | All of the below |
| Role-blocked question answered "not in corpus" instead of "not permitted" | 21 of 21 | 2 of 21 | Access check on full-corpus scores (DECISIONS #2) |
| Right passage never retrieved | 6 | 4 | Embedder's sixth passage (fixed `CON_069`, `REG_165`) |
| Refused with the right passage in hand | 3 | 0 | Showing the question date only when the question asks about a point in time (the dev set's placeholder dates made the model refuse) |
| Answered wrongly with the right passage in hand | 15 | 11 | Nothing shipped. Medium reasoning fixed most of these and broke as many others (below) |
| Citation doesn't support the answer (rate) | 0.52 | 0.94 | One self-contained quote per answer instead of short spans |
| Out-of-corpus refused | 6 of 6 | 6 of 6 | Already right |

The 11 that are still wrong with the right passage in hand:

- 4 are arithmetic or date counting: `NUM_009`, `NUM_010`, `NUM_124`, `TMP_040`.
- 2 are misreads: `REG_134` gets the exemption for advice to foreign clients backwards, and `TMP_066` says
  the passages don't state a date they do state.
- 5 are wording the judge doesn't accept: extra conditions, a missing date, or "305 clients" instead of
  "305 total clients".

A `working` scratchpad fixed some of the arithmetic but moved the explanation out of the answer, for a net
loss, so it was dropped. Medium reasoning was the second try, over four runs. It fixed most of the
arithmetic and both misreads, and took temporal to 0.908 on average. It also made previously stable answers
drop a condition or the computed number, because the working stays in the hidden reasoning. The result was
103.5 correct on average against 104.3 at none. Routing reasoning to "calculation" questions didn't beat none
either, because the losses fall in the same kind of question as the wins. Identical runs still differ by up to
4 correct answers (0.034) at temperature 0, so a single-run gap smaller than that means nothing.

### Contradiction slice (8 questions): 0.750 to 1.000

The dev contradiction questions ask whether two provisions, or two versions of one, conflict. The system
doesn't resolve contradictions with a rule. It retrieves both sides and labels each with its document's title
and effective date, and the model says what each one says and whether they conflict. Of the baseline's two
misses, `CON_069` was retrieval (one side was missing until the embedder slot added it) and `CON_036` was
the model's reading. Both have been right in all three runs of the shipped setup. One of those runs missed
`CON_062` instead, on wording. Eight questions is a small slice: one question is 12.5 points, and TF-IDF-only
runs of the same prompt got 7/8.

### Temporal slice (19 questions): 0.737 to 0.789, bar missed

The biggest single fix was about dates, not retrieval. The dev set gives `as_of` = 2020-01-01 for 94 of 146
questions, including "when was X introduced?" questions whose answers are from 2023. The model took the date
literally and refused, or counted durations from 2020. Two prompt changes fixed that on TF-IDF and took
temporal from 0.684 to 0.895 in both runs. First the date was relabelled "question date" and allowed to
decide only questions about a point in time. Then it was shown only when the question asks about one.

The shipped mix gives some of that back. Two questions are wrong in every mix run:

- `TMP_040` is a renewal-window calculation.
- `TMP_066` gets distracted by the sixth passage.

`TMP_049` is right on the facts, but the judge rejects the wording. `TMP_038` flips between runs. I kept the
mix anyway because it can't lose any passage TF-IDF finds, and it finds the right passage far more often on
reworded questions (recall@5 0.575 against 0.350). The held-out set is 20% temporal, so this slice is the
one most likely to miss the bar again.

### What breaks under the update pack

I built a synthetic pack in the published format (`data/freshness/pack.json`) with the same three changes
the brief describes: a superseding version, an amendment and a withdrawal. Results:

- **Works:** answers change where the rule changed (call hours 08:00–19:00 to 09:00–18:00, a 60-day window to
  45 days). No superseded document is cited as current. Historical questions ("as of 1 March 2026", "in
  February 2026") are answered from the old version.
- **Breaks:** right answers that don't say the rule changed. The model only states facts that are in the
  quote, and "replaces" lives in the header, not the passage text. A prompt rule asking for it was ignored,
  and loosening the quote rules would cost citation support, so I left it.
- **Breaks:** a withdrawal with no replacement comes back as "not in corpus". That's true of the current
  book, but the user isn't told the rule was withdrawn.
- **Fixed while testing:** once the withdrawn document was excluded, a blocked passage beat a visible one by
  0.0002 and produced a false "not permitted". That's why the 10% margin exists (no change on dev).
- **Depends on metadata:** versions are linked only through the manifest's `supersedes` and
  `effective_date`. An amendment shipped without them looks like a second, unrelated document, and the
  model would see two dated rules with nothing saying one replaced the other.

Six answerable questions can't give a score, only behaviour. Which one fails moves between runs.

### A document type it has never seen

The system has no parser of its own. It reads passages that are already split, from `passages.jsonl`. A new
document type therefore only works if it arrives as clean text passages with a title, a role and an
effective date. A scanned PDF, a spreadsheet or a slide deck would need OCR or extraction first, and nothing
here does that. A table flattened into text keeps its numbers but loses which column a number belongs to.
TF-IDF would still match the numbers and the verbatim check would still pass, so the answer can quote a
real cell and attach it to the wrong heading. That is the most likely way it would be confidently wrong. An
FAQ or question-and-answer document would be retrieved very well, since its wording is close to the
questions. But the model could quote an answer that depends on context in a neighbouring passage it never
sees. What protects against the worst outcome is structural. Each passage needs a role label to load at all,
because an unknown role fails validation and the service won't start. The access check works on scores, not
on document type. A question the new document can't answer cleanly is more likely to come back as "not in
corpus" than as a fabricated rule. I haven't tested any of this on a real new document type.

## Known limitations

- Accuracy and temporal miss their bars on dev. Both stall at the same remaining failures: arithmetic,
  misreads, and wording the judge won't accept.
- **Tokens.** Averaged over all questions, input is 896 tokens, because role-blocked questions skip the model.
  Per model call it's about 1,030, just over the 1,005 reference. It depends on how the ledger is divided.
- `detected_role_violations: 0` comes from the deterministic checks. It doesn't prove there's no semantic leak.
  The design is meant to make one impossible: the model never sees a blocked passage, and refusals don't name
  documents. But that is an argument, not a measurement.
- **Two role-blocked misses.**
  - `NUM_136`: a shared phrase lets a visible passage win.
  - `TMP_013`: the ops user can answer from passages they're allowed to see, and does, correctly.
- Out-of-corpus refusal rests on 6 dev questions.
- The service doesn't refresh live. A corpus change needs a restart, which the freshness contract allows.

## Layout

| Path | What |
| --- | --- |
| `src/policybook/service.py` | `POST /ask`, `GET /healthz` |
| `src/policybook/pipeline.py` | One question: versions, access check, retrieve, prompt, call, parse, trace |
| `src/policybook/access.py` | The not-permitted decision (three numbers, no ids) |
| `src/policybook/freshness.py` | Which document versions may answer a question |
| `src/policybook/generate.py` | Prompt, answer schema, reply parsing and quote checks |
| `src/policybook/retrieval/` | TF-IDF, BM25, dense, hybrid, rerankers, ColBERT, and the shipped `tfidf+dense` mix |
| `src/policybook/llm.py`, `prices.py` | Model client (retries, tokens, cost) and pinned list prices |
| `src/policybook/answer_eval.py`, `loadtest.py`, `manifest.py` | Batch eval, grading, load test, manifest |
| `data/freshness/`, `data/stress/` | Synthetic update pack; 40 reworded dev questions (never graded, never tuned on) |
| `results/` | `manifest.json`, `answers_dev.jsonl`, `answers.jsonl`, and every run in `raw/` |
| `client-cli/` | Optional terminal chat for demos (below) |

## Documents

- `EXPERIMENT_LOG.md`: every run in order, including the dead ends.
- `DECISIONS.md`: three decisions (reranking, role filtering, time) and the smaller ones, plus which parts a
  coding agent (Claude) wrote.
- `LANDSCAPE.md`: what else exists and what I tried.
- `MEMO.md`: the note to the head of compliance.

## Chat client (optional)

`client-cli/` is a small terminal chat that runs on top of the running service. It's for demos only:
setup doesn't install it, and it isn't part of the evaluated pipeline. The answer appears a few words at a
time, but that's only for show. The service sends back the whole answer, already checked, and the client
prints it gradually. See [`client-cli/README.md`](client-cli/README.md).

```bash
./scripts/reproduce.sh serve                              # terminal 1
cd client-cli && uv sync && uv run policybook-chat        # terminal 2
```

![The chat answering as public, refusing a legal-only question for public, then answering it as legal](client-cli/docs/chat.png)
