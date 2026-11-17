# Paraphrase stress set

40 answerable dev questions reworded so they keep their meaning but drop the documents' exact wording
(regulation numbers, defined terms), the way a user who hasn't read the rules might ask. Same ids, roles,
as-of dates and gold citations as the dev originals (`original_question` keeps the original text).

Purpose: check whether a retriever only works when the question echoes the document. Not graded, never
used for tuning. Picked: the 6 known retrieval misses, 8 questions MiniLM reranking pushed down, and a
seeded random sample per slice (8 temporal, 5 contradiction, 6 numerical, 6 regulatory, 1 internal).

Reworded by the coding agent (Claude) from the question text only, without looking at the passages, so
the rewording can't be steered toward the right passage.
