// What a lesson still asks for besides its quiz before the next lesson opens:
//   'train'  its model was not trained to the end yet, in a lesson that has one
//   'lab'    none of its labs has two stars, in a lesson that has labs
//   null     nothing
const { ready } = require('./labs');

// Whether the model of a lesson was trained to its end, ever. A finished training pays points under the key of
// its lesson, and the journey keeps everything that has paid. So it also knows of trainings from before they were asked for.
const wasTrained = (journey, lesson) => !!(journey && journey.ever && journey.ever[lesson]);

function owedOf({ trains = false, trained = false, labs = [], best = {} }) {
  if (trains && !trained) return 'train';
  return ready(best, labs) ? null : 'lab';
}

// In words: on the card of the lesson, on the card of a lesson that waits for it, and after its quiz.
const OWED = {
  train: { here: 'needs its model trained', there: (name) => `train the model in "${name}"`, then: 'Opens when the model of this lesson is trained to the end.', now: 'Now the training: the next lesson opens when the model of this lesson is trained to the end.' },
  lab: { here: 'needs 2 stars in a lab', there: (name) => `needs 2 stars in a lab of "${name}"`, then: 'Opens when one lab of this lesson has two stars.', now: 'Now the lab: the next lesson opens when one lab of this lesson has two stars.' },
};

module.exports = { OWED, owedOf, wasTrained };
