// Plain-language readings of the scores, kept apart from the screens so they can be tested.

// Digits. `scores` are shares from 0 to 1 on the training pictures, on unseen pictures, and
// on unseen pictures moved by a pixel. `settings` says what has already been tried, so the
// advice never suggests something that is already switched on.
const GAP = 0.05; // training better than unseen by more than this counts as memorising
const DROP = 0.2; // unseen better than moved by more than this counts as thrown by position

function diagnose({ training, unseen, moved }, settings = {}) {
  if (training < 0.7) {
    return { name: 'Not learned yet', text: 'It still gets many of its own training pictures wrong. Train for longer. If the scores have stopped moving, the learning rate may be too small, or too big.' };
  }
  const memorising = training - unseen > GAP, thrown = unseen - moved > DROP;
  const morePictures = settings.examples !== undefined && settings.examples >= 1200
    ? 'It already has every picture, so the next thing to try is moved copies, which add variety.'
    : 'Give it more pictures to learn from, in Design.';
  const position = settings.moved
    ? 'Moved copies are already on, so it is still learning positions. Train for longer.'
    : 'Turn on moved copies in Design, so that it sees pictures in different positions while it trains.';
  if (memorising && thrown) {
    return { name: 'Overfitting, and easily thrown', text: `It does better on the pictures it trained on than on new ones, so it has learned some by heart. ${morePictures} It also fails when a picture is moved by one pixel. ${position}` };
  }
  if (memorising) {
    return { name: 'Overfitting', text: `It does better on the pictures it trained on than on new ones, so it has learned some of them by heart. ${morePictures}` };
  }
  if (thrown) {
    return { name: 'Easily thrown', text: `It reads new pictures well, but not when they are moved by one pixel. ${position}` };
  }
  return { name: 'Healthy', text: 'It scores about the same on its training pictures and on new ones, and copes when a picture is moved. This is what a working model looks like.' };
}

// Puzzles. `history` is every attempt so far, oldest first. `done` and `gaveUp` say how the
// run ended, if it has. `model` is 'reader', 'dense' or 'table'.
function puzzleVerdict({ history, done, gaveUp, model, sizeLabel }) {
  const tries = history.length, last = history[tries - 1];
  if (done) return { name: 'Finished', text: 'It has mastered every size. Where the puzzle has bigger sizes that nobody practised, the test on those says whether it learned a rule.' };
  const here = last ? history.filter((h) => h.size === last.size).length : 0;
  if (gaveUp || here > 40) {
    const why = model === 'table' ? 'A lookup table has to practise every position of every size, and the number of positions grows quickly. It is not broken. It simply cannot carry anything over to a bigger size.'
      : model === 'dense' ? 'This model does not carry what it learned to a bigger size, so each size has to be learned again from scratch.'
        : 'The model may be too small to hold the rule, or the learning rate may not suit it. Compare settings in Design.';
    return { name: 'Stuck', text: `It has spent ${here} attempts on ${sizeLabel(last.size)}. ${why}` };
  }
  if (tries < 3) return { name: 'Just starting', text: 'Too few attempts to judge yet. Press Play in Watch and come back.' };
  const recent = history.slice(-6), solved = recent.filter((h) => h.solved).length;
  return { name: 'Learning', text: `It solved ${solved} of its last ${recent.length} attempts. Failed attempts are expected: each one is followed by practice and study, and that is where the learning happens.` };
}

module.exports = { diagnose, puzzleVerdict, GAP, DROP };
