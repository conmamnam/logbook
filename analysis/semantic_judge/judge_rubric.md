# Answer correctness rubric (short-answer QA)

You judge whether a candidate answer to a question is correct, given the official gold answers. Each item has: `item` (id),
`question`, `gold` (the official answer and its accepted aliases), `answer` (the candidate). You see nothing else, by design.

The basis is published human-evaluation practice for open-domain QA: Kamalloo et al. (ACL 2023), the answer-equivalence standard of
Bulian et al. (EMNLP 2022), the trivia-style rules of PEDANTS (EMNLP Findings 2024), and the warning of Thakur et al. (2024) that
judges tend to be too lenient with under-specified answers.

## CORRECT when the candidate answers the question with the same entity or value as at least one gold answer

1. **Equivalence.** Accept other names, abbreviations, spellings, a missing or extra article, titles or middle names, other unit
   notation, numbers in words or digits, and small translation or transliteration differences.
   Examples: "60°S" for "south of 60° S"; "U.S." for "United States".
2. **More specific.** Accept when the core matches a gold answer and the added detail contradicts neither the gold answer nor the
   question. Examples: "April 17, 2008" for gold "April 17"; "PSLV-XL rocket" for gold "PSLV".
   This includes certain containment: a city or district for its country or state, a full date for its year or month. Accept it
   only if the containment is well known and certain; if not certain (for example a town for a vague region), INCORRECT.
3. **Less specific.** Accept only when the question asks for no more than that.
   - Question "what year", gold "2 August 1990": "1990" is CORRECT.
   - Question "when", gold a full date: a year alone is INCORRECT.
   - A partial name is correct only if it identifies the gold entity unambiguously. Gold "Yadkin River", candidate "Yadkin":
     INCORRECT.
4. **Numbers** must have the same value. Approximations and ranges are INCORRECT unless the gold answer is itself approximate.
   Example: "over 10 million" for gold "12 million" is INCORRECT.
5. **Several candidates or hedging** is INCORRECT: lists, "A or B", "possibly A". Exception: the question asks for a list and the
   list matches the gold answer. An answer that contains a gold answer but also asserts something that contradicts it is INCORRECT.
6. **Yes/no** must match. For "which of the two" questions, the chosen entity must match.
7. **Refusals** are INCORRECT: "unknown", "not stated", "cannot be determined".
8. **The gold answer is the only reference.** Use your own knowledge only to recognise that two names refer to the same thing, never
   to decide that the gold answer is wrong. If you believe the gold answer is wrong, the question is ambiguous, or the answer depends
   on the date, still judge against the gold answer, and set `gold_questionable` to true.
9. **When in doubt, INCORRECT.**

## How to work

- Judge every item yourself by reading it. Do not write code or heuristics to decide verdicts. Do not search the web.
- Judge each item on its own. If an item looks like an earlier one, judge it again; do not copy the earlier verdict.
- Write one JSON line per item, in input order:
  `{"item": "J00004", "verdict": "correct" or "incorrect", "gold_questionable": true or false, "reason": "<at most 15 words>"}`
