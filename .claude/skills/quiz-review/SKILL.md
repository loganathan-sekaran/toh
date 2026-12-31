---
name: quiz-review
description: Review multiple-choice questions so that only one choice can be right, the wording is clear, and the lesson explains what is asked. Use when somebody disputes an answer, says a question is unclear or ambiguous, or wants a quiz, a test, an exam or a whole question bank checked and mended.
---

# Questions that nobody can rightly dispute

When a learner argues with a question, look for the fault in the question first. Three faults are common, and the usual checks see none of them:

| Fault | Example | Mend it |
|---|---|---|
| **A second choice can be defended** | "A broken model" for a model that learned nothing | Replace the choice by one that is false in fact |
| **The page behind it does not explain it** | The link leads to a page that never names the idea | Teach it there, or link to the page that does |
| **The scene is missing** | "Misses by 60 thousand": who, what, on average? | Say who does what, and what the number measures |

## How to go about it

1. **Bring all questions into one form**: `{ ideas: [{ term, say }], quiz: [{ idea, ask, options: [{ text, right, why }] }] }`, see
   `assets/quiz.json`. A question bank in code is written out by a short script. Do not forget the ones for other ages and levels, and the harder rounds.
2. `node scripts/review-quiz.js FILE.json --sheet=all.txt` says where to look first and writes the reading sheet:
   - `DOUBT`: the reason of a wrong choice admits something ("True, but", "helps a little", "not the main reason"), or the choice is a verdict
     (good, broken, useless) where the question asks what a result means.
   - `GAP`: the page behind the question shares hardly a word with it. The emptiest come first.
3. **Read the whole sheet.** Of about 1,000 questions, 13 had a second choice that could be defended. The script points to some of them, and only reading
   finds the rest. For each wrong choice, take its side: under which reading, in which case, for which expert would it be right?
4. **Mend, and read again as the learner.** Then write a test for what a script can hold on to: this question leads to a page that says this,
   and no reason of a wrong choice begins with "True, but".
5. **Tell the person which ones you changed**, not only how many.

## Where a second right answer hides

- **A verdict**: good, bad, broken, best. Ask what follows from the facts, and offer facts.
- **"Helps most"**, when another choice helps too. A leg count does tell an ant from an elephant. Take a choice that does not help at all.
- **True, but not the reason.** It is true, so somebody will choose it with good cause.
- **True in one field, false in another.** "You cannot tell without the position" is what a chess player would say. Put the condition into the question.
- **True in the small case** that the lesson is about, false in general. Say in the question which case is meant.
- **"Most models cannot"**: then some can. Name the model in the question.
- **Feelings**: a broken toy makes sad, and angry too.
- **Numbers that are drawn anew** for each learner. If the model may be 1 better than the guess, "it is better" is right in one draw of four. `everyDraw`
  in the script tries a claim with many draws.
- **Something the learner has to know, and nobody said**: that a model has never met a word, that an attempt did succeed in the end.

## What stays as it is

A wrong choice may be tempting. It should be the mistake that people really make, with a reason that shows why it is one. Do not replace good mistakes by
nonsense. If a choice can only be saved by a long explanation, it is not a mistake but another opinion.

How questions are written in the first place is in `teaching-lessons`.
