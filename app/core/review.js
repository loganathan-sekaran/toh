// The last quiz of a lesson, kept so that it can be looked at again: every question as it was asked,
// with the answer that was given. Questions made with fresh numbers are kept with the numbers they had.

// What is kept of a round that is over. `answers` holds the place of the choice given to each question at
// last, and `before` the one at the first try: `first` says so where it was another one.
const kept = (round, answers, day, before = answers) => {
  const items = round.map((question, i) => ({ ask: question.ask, idea: question.idea || null, picked: answers[i], ...(before[i] !== answers[i] ? { first: before[i] } : {}), options: question.options.map((o) => ({ text: o.text, why: o.why, ...(o.right ? { right: true } : {}) })) }));
  return { day, of: items.length, right: items.filter(wasRight).length, items };
};
const wasRight = (item) => !!(item.options[item.picked] && item.options[item.picked].right);

// Whether what was stored is a quiz that can be shown. Anything else is treated as no quiz at all.
const sound = (quiz) => !!quiz && Array.isArray(quiz.items) && quiz.items.length > 0
  && quiz.items.every((item) => item && typeof item.ask === 'string' && Array.isArray(item.options) && Number.isInteger(item.picked) && !!item.options[item.picked] && item.options.some((o) => o.right));

// The places of the questions that were missed, and the ideas to go back to for them.
const missed = (quiz) => quiz.items.map((item, i) => i).filter((i) => !wasRight(quiz.items[i]));
// Where a review opens: at the first question that is still missed, or else that was missed at first.
const opensAt = (quiz) => { const at = missed(quiz)[0] ?? quiz.items.findIndex((item) => item.first !== undefined); return Math.max(0, at); };
const ideasToRead = (quiz) => [...new Set(missed(quiz).map((i) => quiz.items[i].idea).filter(Boolean))];

// The day as it is shown: "27 December 2026".
const MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'];
const dayText = (day) => { const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(day || ''); return m ? `${Number(m[3])} ${MONTHS[Number(m[2]) - 1]} ${m[1]}` : ''; };

module.exports = { dayText, ideasToRead, kept, missed, opensAt, sound, wasRight };
