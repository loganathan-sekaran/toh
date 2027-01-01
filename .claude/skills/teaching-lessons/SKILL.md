---
name: teaching-lessons
description: Write lessons, quizzes and hands-on exercises that people understand, for any subject and for several ages or levels at once, and check them by script. Use when somebody wants a course, a lesson, a tutorial, an explainer series, quiz questions, or wants existing teaching texts reviewed for a certain age or level.
---

# Lessons that people understand

## Before writing: who, and what do they know

Ask for the stage of life, not for a school grade: grades are counted differently in every country. A small child, primary
school (ask for the age), secondary school (ask for the age), college, or finished with studies. Ask grown-ups what they know
already, and leave out what they do not need. Being new to a subject is not the same as being new to everything.

## The shape of a lesson

1. **An introduction** of 3 or 4 sentences: what it is about, why it comes now, why it matters.
2. **Five to eight ideas.** Each has a short name, 3 to 5 spoken sentences (60 to 330 characters), one picture, and a pointer to
   where it can be tried. One idea, one thing to understand. Example first, then the name for it.
3. **Something to do**: a model to train, a graph to read, cards to sort, steps to put in order, a threshold to set. The best
   ones let the learner set something and see what follows, and give new cases at the end.
4. **A quiz** of 6 or more questions, at least one for each idea, and five harder ones that ask to apply it to a new case.
5. **Deeper ideas** for those who want the maths, one with numbers and one with formulas, each with its own question.

What fits a subject well: what to do before, during and after; what can go wrong; how to tell good from bad; who may be hurt.

## Explain the thing before you show it at work

An animation of something nobody has introduced "comes from nowhere", as one learner put it. In front of it goes one page for each question,
each with a drawing in which only that part is lit:

1. **What is it?** A plain definition with an example from life (spam and good mail, a box of buttons, a dog and a treat).
2. **What is it for?** Three uses, and what it has to do with the thing before it: what is the same, what is new.
3. **Its parts, one page each.** For a model: input, what it learns, output, right answer, error, how the error goes back, learning rate, one
   round. Carry the example of the first page through all of them. Where there is no such thing, say what takes its place.
4. Only then the thing at work, slowly at first: the first round piece by piece, with time to read (about 4 to 5 seconds a sentence).

It is shown once, can be skipped, and comes back with one button. A word of the trade gets its meaning on the page where it comes up first, in
small print below the text, because people open lessons in any order. `node scripts/check-explanation.js assets/explanation.json` checks pages like
these and lists where each word comes up first. `assets/diagram.js` finds parts of a drawing that lie on each other (`crowded`).

## No number without its sum

- A learner stopped at "62 off" and asked: of what, compared with what? A number, a score or a rate explains nothing until the
  learner has seen where it comes from. Show the two values first, then what is done with them, then the result:
  sold for 390 thousand, guessed 330 thousand, the difference is 60 thousand, so the guess is 60 thousand off.
- Do it once with one case, then with three, and only then with the average. Only after that compare two models by it.
- Every page that names a measure, a rule or a process ("the weights are adjusted", "the error shrinks", "it looks where it fits")
  gets one tiny example with numbers a person can work out in the head: guess 7, right is 10, after the turn 8.
- Write the unit into the picture too: `390,000`, not `390`, and `60,000 off`, not `60 off`.
- To find such pages in a finished course, print all texts one below the other and ask at each: could I draw this with real values?
  If not, the learner is guessing. Then let a test work out every sum in the texts, and take values that the app really uses
  (settings, costs, sizes) from its code, so that text and app cannot drift apart.

## Words

- Short main clauses. Words that are used every day. One new term at a time, explained in the sentence where it comes up.
- Nothing that only one country knows: no school systems, brands, currencies, holidays or units without need.
- Terms that belong together (batch, iteration, epoch) still get a page each, all with the same example, so that the numbers of one page lead to the next.
  One page for three new words is read, and not learned.
- One phrase, one meaning, and one judgement. If "learns by heart" is the fault in the lesson, it cannot be a step to tick off in the exercise, even where
  an expert would say so. Name the step by its purpose ("check on ten photos that learning works"). Search all texts for the phrase before you reuse it.
- No dash chains, no brackets, no symbols in what is read aloud. Numbers as words in spoken text.
- For ages 8 to 11: at most 24 words in a sentence. For 5 to 7: at most 16, three ideas, large pictures.
- Never call the learner's group by a school grade, and never explain to grown-ups what a percent is if they said they know.

## Questions

- Four choices. Each wrong one is a mistake that people really make, and says in a sentence why it is wrong.
- **Only one choice may be true.** Read each wrong one and ask whether somebody could defend it. "A broken model" for a model that learned nothing
  can be defended, and so can everything whose explanation begins with "True, but". A verdict (good, broken, bad) is open to debate. A statement
  about the facts in the question is not.
- **The idea behind the question must teach what is asked.** Read the two side by side. If the link "see where this is explained" leads to a page
  without the answer, the lesson has a gap. Set the scene in the question as well: who guesses, what the number measures, for which cases.
- To check a whole question bank for these two faults, or when somebody disputes an answer, use `quiz-review`.
- The right answer must not stand out: by chance it is the longest in one of four questions. Writers make it the longest in
  most. Check it with the script, and lengthen wrong answers or shorten right ones.
- Shuffle the choices when the question is shown. Never write "all of these" or "none of these".
- A question asks about an idea of the lesson, with an example that the lesson did not use.
- Questions with numbers can be made by a function, so that they differ each time. Test hundreds of them.

## Facts

- Look up what can change. Say what is common knowledge plainly, and leave out names of products, versions and prices.
- Measure numbers yourself where you can (several runs, the middle and the worst), and say how they were measured.
- Work out every sum in a test, not in the head.

## Check by script, then as a reader

`node scripts/check-lesson.js lesson.json` checks lengths, sentences, symbols, that each idea has a question, that the right
answers do not stand out, and lists long words. `assets/lesson.json` shows the form. Then read it once as each kind of learner:
where is the first word that nobody explained, and where would this person stop?
