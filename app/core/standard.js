// The settings that each lesson begins with. Those of the digits and the two puzzles stand here, as these have screens of their own.
const { BY_KEY } = require('../lessons');

const DIGITS = { model: 'conv', rate: 0.1, examples: 1200, moved: false, steps: 600, batch: 16 };
const PUZZLE = { model: 'reader', rate: 0.01, curiosity: 0.1, practiceMoves: 120, notes: 16, studySteps: 40, batch: 64 };
const standardOf = (lesson) => (BY_KEY[lesson] ? BY_KEY[lesson].defaults : lesson === 'digits' ? DIGITS : { game: lesson, ...PUZZLE });

module.exports = { DIGITS, PUZZLE, standardOf };
