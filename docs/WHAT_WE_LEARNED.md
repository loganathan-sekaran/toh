# What we learned while building Easy Learn AI

Written for the next project, whatever it is about. The skills in `.claude/skills/` hold the parts that can be run.

## About teaching

- **Ask for the stage of life, not for the school grade.** Grades mean something else in every country. Age, and what somebody
  knows already, decide much better.
- **New to the subject is not new to everything.** A developer of 39 who is new to AI needs no lesson about percent. Asking what is
  known, and leaving it out, was worth more than any extra lesson.
- **One sentence, one picture, at the right word.** Pictures that come in while the word is spoken explain more than one large
  picture beside a paragraph.
- **Let the learner break it.** Settings that fail, with a plain explanation of why, teach more than those that work.
- **Right answers give themselves away.** Written without care, the right choice is the longest in most questions. Only counting
  shows it.
- **Say what it is before you show it at work.** A training that ran perfectly told a beginner nothing: "it is coming from nowhere". Each model now
  begins with what it is, an example from life, what it is for, and what it has to do with the one before. Then its parts, then the training.
- **People enter in the middle.** Whoever skips lessons meets words that were explained three lessons ago. A short meaning under the text, where a
  word comes up first in each lesson, costs those who know it nothing.
- **Show the thing that learns, not only its result.** A line that gets better is the result. People asked to see the network: which numbers go in, which
  lines are strong, where the error goes. Keep that in view from the first correction to the last.
- **One round slowly beats a hundred quickly.** A single correction in seven parts, with sums one can check, explained more than the whole curve.
- **A learner who argues with a wrong answer may be right.** One question offered "a broken model" for a model that had learned nothing. Reading all 976
  questions for the same fault found twelve more, and eight that pointed to a page which did not explain them.
- **Say how a thing is measured, and what can go wrong with it.** The questions people asked next were nearly always: how do I know
  that it is good, what do I look at in the graph, and when do I stop?
- **Sections fill up unevenly.** What is fun to build gets more lessons. Count them from time to time, for each age as well.
- **A number needs its sum.** "62 off" said nothing until the page showed what a house was sold for, what was guessed, and the difference.
  We then read all 47 lessons for the same fault and gave 81 pages a small worked example, each checked by a test.

## About finding faults

- **Tests, a walk and a reader find different things.** Tests found missing texts, pictures and links. The walk in a browser found tabs
  off the screen, cut titles and a lab that could not be won. Reading as a child or as an expert found words nobody had explained.
- **Ask for their first thought.** "What is this, and why do I see it?" is a question that neither a test nor a walk asks. Read each new screen as each person
  and write down the thought, not only the fault.
- **Think of the one who comes back.** New lessons put behind somebody who had learned for weeks locked those after them. Nothing
  but the question "and what about somebody in the middle of it?" finds that.
- **One complaint stands for a kind of fault.** "This question is not clear" was three faults in one: the wording, a page that was missing, and a second answer
  that was right too. Looking for the same kind everywhere mended twenty more questions that nobody had complained about.
- **Counting does not find what is ambiguous.** Tests had passed for all questions: four choices, one marked right, each with a reason. Only taking the side of
  each wrong choice showed which of them were right as well. A script helps by saying where to look first.
- **The smallest screen and the one on its side find the most.** What fits there fits everywhere. Give each kind of person another screen.
- **Show it on a page of its own first.** A page with only the new part, sent before it went into the app, brought the most useful answers of the whole project.
- **Prove a fault before reporting it.** A drag that is too fast, or a look while things still move, is a fault of the tester. Do it
  once by hand.
- **Check data like code.** Every sentence, link, sum, cue and length can be tested by a loop. With thousands of texts nothing else
  keeps them right.
- **A browser is not a phone.** Touch, sound, speed and the bars of the system need a real one. Say so each time.

## About pictures

- **A script beats a tool with a mouse** when there are many pictures that have to fit together, and when they change often. One
  function for each film, looked at small before it is rendered large.
- **Look at everything at once.** Sixty scenes on one page show in a minute what clicking shows in an hour.
- **Mind who is shown as what.** The stranger, the forger and the one who is wrong should not always look like the same people.

## About models

- **Try it small and in the terminal first.** What does not learn there will not learn on a screen.
- **The middle and the worst of several runs**, never the best. Settings that win by a hair in one run are luck.
- **Fix the seed.** A run that cannot be repeated cannot be tested or explained.

## About working and shipping

- **A rule holds when a script enforces it.** "Tests with every change" became true when the check counted the new lines.
- **Build from a commit, not from the folder.** Then nobody gets half-finished work.
- **Raise the version for every build that leaves the house**, keep the signature, and compare checksums after each copy.
- **Reuse the slow part.** The first Android build takes by far the longest. Each later one took four minutes, because the folder was kept.
- **What needs a certain computer may not need it.** Blender runs in a container as a Python package. That took the Mac out of the way.
- **Small steps that are finished** were easier to follow than large ones: one version, one list of changes, one link.
