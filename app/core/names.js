// How the learner is addressed. The name and the title are both optional.
const TITLES = ['Mr', 'Ms', 'Mrs', 'Dr', 'Prof.'], LONGEST = 30;
const tidy = (name) => (name || '').replace(/\s+/g, ' ').trim().slice(0, LONGEST).trim();
const calledOf = ({ name, title }) => { const n = tidy(name); return n ? `${title ? `${title} ` : ''}${n}` : ''; };
// Puts the name at the end of the first sentence: "Correct. Well done." becomes "Correct, Asha. Well done."
const withName = (text, called) => (called ? text.replace(/^([^.!?]*)([.!?])/, (all, start, end) => `${start}, ${called}${end}`) : text);

module.exports = { LONGEST, TITLES, calledOf, tidy, withName };
