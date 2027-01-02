// The values each slider offers. Kept in one place so the screens, the "try it" buttons in
// the design notes, and the tests cannot drift apart.
module.exports = {
  puzzles: {
    rate: [0.001, 0.003, 0.01, 0.03, 0.1, 0.3],
    curiosity: [0, 0.05, 0.1, 0.3, 0.6, 1],
    practiceMoves: [15, 30, 60, 120, 240, 480],
    notes: [4, 6, 8, 12, 16, 24],
    studySteps: [10, 20, 40, 80, 160],
    batch: [8, 32, 64, 128],
  },
  digits: {
    rate: [0.003, 0.01, 0.03, 0.1, 0.3, 1],
    examples: [20, 50, 100, 300, 1200],
    steps: [150, 300, 600, 1200, 2400],
    batch: [1, 4, 16, 64],
  },
};
