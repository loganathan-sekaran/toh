// What is said when something that was missed comes back in the same quiz or lab, so that nobody takes it for
// a new question. `kind` is 'question', 'card' or 'pairs', `many` how many pairs come back, and `easy` is for
// the younger classes. Returns { title, note }: the title is also read aloud.
function retakeOf(kind, { many = 1, easy = false } = {}) {
  if (kind === 'pairs') return { title: many === 1 ? 'You missed one pair. Here it is again.' : `You missed ${many} pairs. Here they are again.`, note: 'The pairs you got right stay joined.' };
  return {
    title: easy ? 'You missed this one before. Here it is again!' : `You missed this ${kind} before. Here it is again.`,
    note: easy ? 'Try it once more. It still counts!' : 'Get it right now, and it counts in full.',
  };
}

module.exports = { retakeOf };
