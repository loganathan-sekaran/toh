# Skills from building Easy Learn AI

What was worked out while this app was made, written so that it can be used again in another project. Each folder is a skill for
Claude Code: `SKILL.md` says when to use it and how, `scripts/` runs as it is, `assets/` is there to be copied.

| Skill | What it gives you |
|---|---|
| [teaching-lessons](teaching-lessons/SKILL.md) | Lessons and quizzes for several ages, explanations page by page, and scripts that check them |
| [quiz-review](quiz-review/SKILL.md) | Questions with choices of which only one can be right, and a script that says where to look |
| [narrated-scenes](narrated-scenes/SKILL.md) | Pictures that come in at the word that names them |
| [blender-films](blender-films/SKILL.md) | Small looping 3D animations from a Python script, on a Mac or in a container |
| [tiny-models-js](tiny-models-js/SKILL.md) | Models that really learn, in plain JavaScript, and an honest way to measure them |
| [persona-walk](persona-walk/SKILL.md) | An app tried by a script as many different people, with every screen checked |
| [coverage-gate](coverage-gate/SKILL.md) | Tests with every change, enforced for the whole project and for the new lines |
| [expo-apk](expo-apk/SKILL.md) | An Android build without a build service, checked and handed over |
| [add-lesson](add-lesson/SKILL.md) | Only for this repository: everything a new lesson needs |

**In this repository** Claude Code finds them by itself. **In every project on a computer:** copy the folders (all but `add-lesson`) to
`~/.claude/skills/`. **In one other project:** copy them to its `.claude/skills/`. Then ask in plain words, such as "make a small
animation of a key that opens a lock", or call one by its name, such as `/blender-films`.

The scripts are tested in `app/test/skills.test.js`. What we learned beyond the scripts is in `docs/WHAT_WE_LEARNED.md`.
