# Memo to the head of compliance

**Re:** the policy-book assistant: what it does, where it goes wrong, and what it takes to keep it right

**What it answers.** Questions about the 34 documents it was given: the SEBI and RBI regulations, plus
Harbour's internal servicing policy. Every answer comes with the exact sentence it relies on, copied
word for word from the document, along with the document's name and effective date. On our 119 test
questions that have an answer in the book, it answered 97% and got 87% right. Every quote it gave was a
real, word-for-word quote. A typical answer takes about 2 seconds, and 95% take under 7 seconds even with
12 people asking at once. Each costs about a tenth of a US cent.

**What it refuses.** It says "not in the book" when the documents don't cover the question. It did that on
all 6 such test questions and never invented a regulation or a citation. When the answer is in a document
the person asking isn't allowed to see, it says "you are not permitted to see this" without naming or hinting
at that document. That worked on 19 of 21 test questions. Our checks found no case of a restricted
document being shown to someone who shouldn't see it. The system is built so restricted passages never
reach the AI model, but that is a design argument, not proof.

**What a wrong answer looks like, and what it would cost.** The mistakes are rarely invented rules. They
are subtler, which is why they matter:

- **Calculations and deadlines.** Asked for the last date by which something must happen, it can restate
  the rule instead of working out the date, or get the count wrong. A branch acting on a miscounted date
  misses a regulatory deadline.
- **Dropped or added conditions.** The rule is quoted correctly, but the answer leaves out a qualifier
  such as "whichever is later", or adds one that isn't there. Someone could act on half a rule.
- **Changes not announced.** After an amendment, the answer gives the new rule but doesn't say it changed.
  If a rule is withdrawn with no replacement, it says "not in the book" instead of "this was withdrawn".
- **A missed restriction.** In 2 of 21 tests, a restricted rule came back as "not in the book". This is the
  worst kind of error, because someone told a rule doesn't exist will act as if it doesn't.

These figures come from our own test set. The independent held-out scoring will be done by the reviewers.

**How you would know it has gone stale.** It can't tell by itself. It only knows the documents it has been
given, and it doesn't watch the RBI or SEBI. If a new circular isn't added, it will keep quoting the old one
confidently. That is exactly the 2019-circular incident. Three things make staleness visible:

1. Every answer shows the effective date of the document it quotes, so an old date is on screen.
2. The service reports how many passages it has loaded. A change you expected but didn't see is a signal.
3. A fixed set of test questions, with answers your team agrees on, is re-run after every update. Wrong
   answers on that set mean something broke.

**What keeping it current for a year takes.**

- **People.** Someone in compliance adds each new circular, amendment or withdrawal with three facts: the
  date it takes effect, which document it replaces, and who may see it. If those three facts are missing, a
  new version looks like a second, unrelated rule. That is the one step that can't be skipped.
- **Each update.** The service restarts and re-reads the documents, which takes seconds to a minute. Then
  the test set re-runs, at about 30 cents per run.
- **A monthly sample.** Someone reads about 20 real answers against their quotes.
- **Model changes.** When the AI model it uses is retired, it has to be re-tested on the replacement. That's
  about a day of engineering work, and the test results decide whether the replacement is used.
- **Running cost.** At 500 questions a week, model costs are about $30 a year, plus one small server.

**Residual risk and who carries it.** The person who acts on an answer carries the risk of a wrong one, so
the quote is there to be read, not skipped. Compliance owns whether the document set is complete and
correctly labelled. Engineering owns the system answering faithfully from that set.

**When to pause it or send a question to a person:**

- **Pause** on any report of a restricted document being shown or hinted at, any invented citation, a
  failed test-set run, or a model change that hasn't been re-tested.
- **Send to a person** any question that needs a calculated date or amount, any answer that will be repeated
  to a customer, and any "not in the book" on a topic you know the book covers.
