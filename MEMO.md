# Memo to the head of compliance

**Re:** the policy-book assistant: what it does, where it goes wrong, and how to keep it right

**What it answers.** Questions about the 34 documents it was given: the SEBI and RBI regulations and
Harbour's internal servicing policy. Every answer shows the sentence it is based on, copied word for word,
with the document's name and effective date. Of our test questions that the documents can answer, it answered 97%
and got 87% right. Most answers take about 2 seconds, and each costs about a tenth of a US cent.

**What it refuses.** If the documents don't cover a question, it says so. It did that on all 6 such test
questions, with no made-up rules or citations. If the answer is in a document the person may not see, it
says "you are not permitted to see this" without naming the document. That worked on 19 of 21 tests.
Our checks found no leaks, and restricted text never reaches the AI model at all.

**What a wrong answer looks like, and what it would cost.** It almost never makes up a rule. Its mistakes
are quieter, which makes them easier to miss:

- **Working out a date or an amount.** It may repeat the rule instead of giving the date, or count wrong. A
  branch that trusts that date misses the deadline.
- **Leaving out part of a rule.** The quote is right, but the answer drops a condition such as "whichever is
  later". Someone ends up acting on half a rule.
- **Not saying a rule changed.** It gives the new rule without mentioning that it replaced an old one. A
  withdrawn rule comes back as "not in the documents" instead of "withdrawn".
- **Saying "not there" when it's not permitted.** It did this in 2 of 21 tests. It's the most serious mistake:
  someone told a rule doesn't exist will act as if it doesn't.

These numbers come from our own tests. The reviewers will score it on questions we haven't seen.

**How you would know it has gone stale.** It can't tell on its own. It only knows the documents it was
given, so a circular nobody adds never reaches it, and the old one keeps being quoted. Three signs:

- Every answer shows the effective date of what it quotes.
- It reports how many passages it has loaded. If that doesn't change after an update, the update didn't go
  in.
- A list of test questions with agreed answers is run after every update. A wrong answer means something
  broke.

**What keeping it current for a year takes.**

- **Adding documents.** Each change goes in with when it takes effect, what it replaces and who may see it.
  This is the one step that can't be skipped.
- **After each update.** Restart it (under a minute) and run the test list (about 30 cents).
- **Once a month.** Someone checks about 20 real answers against their quotes.
- **When the AI model is retired.** Test the replacement on the same list first. About a day of work.
- **Cost.** About $30 a year at 500 questions a week, plus one small server.

**Who carries the risk.** The person acting on an answer, which is why the quote is shown. Compliance owns
the documents and their labels. Engineering owns answering faithfully from them.

**When to pause it, or send a question to a person.** "Today" is built. "Next" is a small addition to the
same pipeline.

| Pause when                           | How                                                                                                        |
| ------------------------------------ | ---------------------------------------------------------------------------------------------------------- |
| Restricted text appears in an answer | Next: check each answer against the asker's restricted documents before sending, and block on a match      |
| Quotes stop matching their documents | Today: bad quotes are dropped, and an answer with none left becomes a refusal. Next: alert when this rises |
| An update fails the test list        | Next: stay "not ready" after a restart until the list passes                                               |
| The AI model version changes         | Today: every answer logs its model version. Next: stop on any version that wasn't tested                   |

| Send to a person when                                 | How                                                                                                                          |
| ----------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| A date or amount must be worked out                   | Next: spot "by what date" or "how many" questions, label them "check the calculation", copy them to a review queue           |
| The answer will be repeated to a customer             | The asker decides. The quote is on screen to check first                                                                     |
| "Not in the documents" on a topic you know is covered | Today: every outcome is logged. Next: count refusals by topic weekly. A rise usually means a missing or mislabelled document |
