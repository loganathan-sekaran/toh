// How the learner is addressed. The name and the title are both optional.
// Offered in two rows. Junior is for any child.
const TITLES = { 'For kids': ['Master', 'Miss', 'Junior'], 'For grown-ups': ['Mr', 'Ms', 'Mrs', 'Dr', 'Prof.'] }, LONGEST = 30;
const tidy = (name) => (name || '').replace(/\s+/g, ' ').trim().slice(0, LONGEST).trim();
const calledOf = ({ name, title }) => { const n = tidy(name); return n ? `${title ? `${title} ` : ''}${n}` : ''; };
// Puts the name at the end of the first sentence: "Correct. Well done." becomes "Correct, Asha. Well done."
const withName = (text, called) => (called ? text.replace(/^([^.!?]*)([.!?])/, (all, start, end) => `${start}, ${called}${end}`) : text);

const APP = 'Easy Learn AI'; // the name of the app, as people see it

module.exports = { APP, LONGEST, TITLES, calledOf, tidy, withName };
