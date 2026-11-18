# Memo to the head of compliance

**Re:** the policy-book assistant: what it does, where it goes wrong, and how to keep it right

**What it answers.** Questions about the 34 documents it was given: the SEBI and RBI regulations, plus
Harbour's internal servicing policy. Every answer shows the sentence it is based on, copied word for word,
with the document's name and the date it took effect.

On our 119 test questions that have an answer in the documents, it answered 97% and got 87% right. Every
quote was a real, word-for-word quote. Most answers take about 2 seconds, and almost all take under 7 seconds,
even with 12 people asking at once. Each answer costs about a tenth of a US cent.

**What it refuses.** If the documents don't cover a question, it says so. It did that on all 6 such test
questions and never made up a rule or a citation. If the answer is in a document the person isn't allowed to
see, it says "you are not permitted to see this", without naming or hinting at the document. That worked on
19 of 21 test questions. Our checks found no case of a restricted document being shown to the wrong person.
The system is built so restricted text never reaches the AI model at all, but that is a design argument, not
proof.

**What a wrong answer looks like, and what it would cost.** It almost never makes up a rule. Its mistakes
are quieter, which makes them easier to miss:

- **Working out a date or an amount.** Ask "by what date must this be done?" and it may repeat the rule
  instead of giving the date, or get the count wrong by a few days. A branch that trusts that date misses
  the deadline.
- **Leaving out part of a rule.** The quote is right, but the answer drops a condition such as "whichever is
  later". Now and then it adds a condition that isn't there. Either way, someone ends up acting on half a
  rule.
- **Not saying a rule changed.** After an update it gives the new rule, but doesn't mention the old one was
  replaced. If a rule is withdrawn with nothing in its place, it says "not in the documents" instead of
  "this was withdrawn".
- **Saying "not there" when it's off-limits.** In 2 of 21 tests, a rule the person wasn't allowed to see came
  back as "not in the documents" instead of "you are not permitted to see this". This is the most serious
  one. Someone told a rule doesn't exist will act as if it doesn't.

These numbers come from our own test questions. The reviewers will score it separately on questions we
haven't seen.

**How you would know it has gone stale.** It can't tell on its own. It only knows the documents it was
given, and it doesn't follow RBI or SEBI announcements. If nobody adds a new circular, it will keep quoting
the old one, confidently. That is how your 2019-circular incident would happen here. Three things make it
visible:

1. Every answer shows the effective date of the document it quotes, so an old date is right on screen.
2. The system reports how many passages it has loaded. If you add a document and the number doesn't change,
   the update didn't go in.
3. A fixed list of test questions, with answers your team has agreed, is run after every update. Any wrong
   answer on that list means something broke.

**What keeping it current for a year takes.**

- **Adding documents.** Each new circular, amendment or withdrawal goes in with three facts: when it takes
  effect, which document it replaces, and who may see it. Without them, a new version looks like a second,
  unrelated rule. This is the one step that can't be skipped.
- **After each update.** Restart the assistant so it reads the new documents, which takes under a minute.
  Then run the test list. That costs about 30 cents.
- **Once a month.** Someone reads about 20 real answers and checks each one against its quote.
- **When the AI model is retired.** The provider will retire this model at some point. Test the replacement
  on the same list before switching. That's about a day of engineering work.
- **Cost.** At 500 questions a week, the AI model costs about $30 a year, plus one small server.

**Residual risk and who carries it.** The person who acts on an answer carries the risk if it is wrong. That
is why the quote is shown: to be read, not skipped. Compliance owns whether the documents are complete and
correctly labelled. Engineering owns the assistant answering faithfully from them.

**When to pause it, or send a question to a person.** Some of these checks run today. The rest are small
additions to the same pipeline.

Pause it when:

- **A restricted document shows up in an answer.** Today the AI model is never shown restricted text. Next
  step: compare every answer, before it is sent, against the restricted documents the asker can't see, and
  block it on any match. The test grader already uses this kind of check, so it can run on live traffic too.
- **A quote doesn't match its document.** This runs on every answer today: a quote that isn't word for word
  in its document is dropped, and an answer left with no valid quote becomes a refusal. If that starts
  happening often, the documents or the model have changed underneath it.
- **An update fails the test list.** Next step: make the test list a gate. After a restart, the assistant
  stays offline (it already reports "not ready" until loading finishes) until the list passes, so a bad
  update never reaches users.
- **The AI model has changed.** The assistant's log records the exact model version behind every answer.
  Next step: compare that with the version that passed the tests, and stop answering on any mismatch.

Send to a person when:

- **The answer needs a date or amount worked out.** These questions are easy to spot from their wording ("by
  what date", "how many", a number with days or months). Next step: label those answers "check the
  calculation" and copy them to a review queue.
- **The answer will be repeated to a customer.** The person asking makes that call. The answer screen should
  make the quote easy to check before anything is said.
- **"Not in the documents" on a topic you know is covered.** The same log already records every question
  and how it was answered. Next step:
  count refusals by topic each week. A rise usually means a missing or wrongly labelled document, which is
  also the most likely cause of the "not there when it's off-limits" mistake above.
