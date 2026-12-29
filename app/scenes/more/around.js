// AI around you: one scene for each sentence of the lesson, of its deeper ideas and of its easy words.
const { arrow, bars, chip, chips, loop, model, models, pico, text } = require('../kit');

module.exports = {
  // AI is already here
  'You used AI today, probably without noticing.': [model('phone', 30, 28, 36), model('child', 66, 30, 36, { on: 'you' }), model('question', 86, 14, 14, { on: 'without' })],
  'It chose the videos you were offered, and it caught the spam before you saw it.': [loop('machine', 20, 30, 32), ...chips([['video', 'videos', { tone: 'teal' }], ['video', 'videos', { tone: 'orange' }]], 50, 14, 20), model('envelope', 54, 38, 20, { on: 'spam' }), model('trash', 82, 38, 22, { on: 'caught' })],
  'AI is not one robot, but many small helpers inside ordinary things.': [pico('think', 16, 30, 30, { off: 'many' }), ...models([['phone', 'many'], ['car', 'helpers'], ['shop', 'ordinary']], 44, 30, 22, 22)],
  // In your phone
  'A phone is full of AI.': [model('phone', 50, 28, 44), model('bulb', 76, 14, 16, { on: 'full' })],
  'The camera finds faces and sharpens the picture.': [model('camera', 22, 28, 32), model('happy', 58, 26, 26, { on: 'faces' }), model('glass', 82, 28, 22, { on: 'sharpens' })],
  'The keyboard guesses your next word, and the phone unlocks when it knows your face.': [chip('see you', 24, 18, { tone: 'navy' }), chip('soon', 48, 18, { tone: 'orange', on: 'next' }), model('phone', 32, 40, 24, { on: 'phone' }), model('happy', 62, 40, 20, { on: 'face' }), model('key', 84, 38, 20, { on: 'unlocks' })],
  // Finding and suggesting
  'Shops, music and video services watch what people choose.': [model('shop', 18, 28, 30), model('speaker', 46, 28, 24, { on: 'music' }), model('eye', 74, 18, 20, { on: 'watch' }), model('shopper', 80, 38, 26, { on: 'people' })],
  'From that they suggest what you may like next.': [model('notebook', 18, 28, 28), arrow(42, 28, 12, { tone: 'orange', on: 'suggest' }), model('gold_star', 68, 26, 28, { on: 'like' })],
  'A map uses the speed of many phones to find the quickest way.': [model('world_map', 50, 28, 60), ...models([['phone', 'phones'], ['phone', 'phones']], 24, 44, 52, 14), model('flag', 82, 16, 18, { on: 'quickest' })],
  // Reading, hearing, translating
  'A voice assistant turns your speech into words, and the words into an answer.': [model('speaker', 16, 28, 26), arrow(34, 28, 9, { tone: 'grey', on: 'speech' }), chip('what time is it', 54, 28, { tone: 'navy', on: 'words' }), arrow(74, 28, 8, { tone: 'grey', on: 'answer' }), model('clock', 88, 28, 20, { on: 'answer' })],
  'A translator turns a sign in a foreign language into your own.': [chip('Ausgang', 24, 28, { tone: 'orange', size: 6 }), arrow(48, 28, 12, { tone: 'grey', on: 'turns' }), chip('Exit', 74, 28, { tone: 'teal', size: 6, on: 'own' })],
  'Both learned from very many examples.': [...models([['notebook'], ['notebook'], ['notebook']], 14, 24, 14, 20), arrow(58, 28, 10, { tone: 'orange', on: 'learned' }), loop('machine', 82, 30, 30, { on: 'learned' })],
  // Helping experts
  'Doctors use AI to look for illness on scans.': [model('doctor', 20, 30, 38), model('glass', 52, 26, 24, { on: 'look' }), model('layers', 80, 28, 30, { on: 'scans' })],
  'Banks use it to notice a payment that does not fit your habits.': [...models([['coin'], ['coin'], ['coin']], 16, 20, 14, 14), model('coin', 62, 40, 18, { on: 'payment' }), model('stop', 84, 38, 22, { on: 'not' })],
  'Farmers use it to see from photos which plants are thirsty.': [model('camera', 18, 26, 26), model('tree', 50, 28, 32, { on: 'plants' }), model('drop', 80, 24, 22, { on: 'thirsty' })],
  // AI or just a program?
  'Not everything clever is AI.': [model('calculator', 28, 28, 34), model('question', 62, 26, 26, { on: 'clever' })],
  'A calculator follows fixed rules that a person wrote.': [model('writer', 18, 30, 34, { on: 'person' }), model('rules', 50, 28, 28, { on: 'rules' }), arrow(68, 28, 8, { tone: 'grey', on: 'follows' }), model('calculator', 84, 28, 26)],
  'A program is AI when it learned what to do from examples, so nobody wrote down the rule.': [...models([['photo_cat'], ['photo_dog']], 14, 20, 20, 20), arrow(48, 28, 10, { tone: 'orange', on: 'learned' }), loop('machine', 70, 30, 30, { on: 'learned' }), model('rules', 90, 14, 14, { on: 'rule', go: [['rule', { o: 0.3 }]] })],
  // What it cannot do
  'Each of these helpers does one job.': [...models([['camera'], ['speaker'], ['world_map']], 20, 26, 30, 24), chip('one job each', 50, 50, { tone: 'purple', on: 'one', how: 'up' })],
  'The one that finds faces cannot translate, and none of them understands the world as you do.': [model('camera', 18, 26, 26), model('happy', 40, 24, 16, { on: 'faces' }), model('cross', 60, 26, 16, { on: 'cannot' }), chip('Exit', 60, 44, { tone: 'grey', on: 'translate' }), model('globe', 84, 28, 26, { on: 'world' })],
  'Knowing that helps you to trust them the right amount.': [model('scales', 50, 28, 44), chip('trust', 50, 52, { tone: 'teal', on: 'trust', how: 'up' })],
  // easy words
  'AI is all around you.': [model('child', 50, 30, 34), model('phone', 20, 26, 22, { on: 'around' }), model('car', 80, 30, 26, { on: 'around' })],
  'It hides inside phones, shops and cars.': [...models([['phone', 'phones'], ['shop', 'shops'], ['car', 'cars']], 20, 28, 30, 26)],
  'It is not one big robot.': [pico('wave', 40, 28, 40), model('cross', 74, 24, 22, { on: 'not' })],
  'It is many little helpers.': [...models([['camera'], ['speaker'], ['phone'], ['calculator']], 14, 28, 24, 20, { on: 'many' })],
  'A phone camera can find a face.': [model('phone', 24, 28, 34), model('happy', 66, 28, 30, { on: 'face' })],
  'The keyboard guesses your next word.': [chip('good', 28, 28, { tone: 'navy', size: 6 }), chip('night', 62, 28, { tone: 'orange', size: 6, on: 'next' })],
  'Both learned that from many examples.': [...models([['book'], ['book'], ['book']], 16, 26, 14, 20), arrow(60, 28, 10, { tone: 'orange', on: 'learned' }), model('bulb', 82, 26, 24, { on: 'learned' })],
  'A music app sees what you choose.': [model('speaker', 24, 28, 32), model('eye', 56, 22, 20, { on: 'sees' }), model('child', 82, 30, 30, { on: 'you' })],
  'Then it guesses what you may like next.': [model('question', 26, 28, 28), arrow(48, 28, 10, { tone: 'orange', on: 'like' }), model('gold_star', 74, 28, 28, { on: 'like' })],
  'It learned from many listeners.': [...models([['child'], ['girl'], ['shopper']], 18, 30, 24, 28), model('speaker', 86, 28, 20, { on: 'listeners' })],
  'Each helper can do one job.': [model('camera', 30, 28, 32), chip('one job', 68, 28, { tone: 'purple', size: 6, on: 'one' })],
  'The one that finds faces cannot sing.': [model('camera', 22, 28, 28), model('happy', 48, 26, 18, { on: 'faces' }), model('speaker', 76, 28, 24, { on: 'sing' }), model('cross', 76, 28, 16, { id: 'no', on: 'cannot' })],
  'People still decide the big things.': [model('doctor', 28, 30, 36), model('girl', 56, 30, 32, { on: 'people' }), model('check', 84, 26, 20, { on: 'decide' })],
  // deeper
  'Every AI in use today is narrow, which means that it does one kind of task.': [loop('machine', 24, 30, 34), chip('one task', 64, 28, { tone: 'teal', size: 6, on: 'one' })],
  'A general AI would learn any task that a person can, and nobody has built one.': [model('girl', 20, 30, 32, { on: 'person' }), ...chips([['read', 'any'], ['draw', 'any'], ['plan', 'any']], 46, 18, 17, { tone: 'grey' }), model('question', 70, 40, 22, { on: 'nobody' })],
  'Large language models do many tasks with words, so people argue about how narrow they still are.': [model('server', 18, 28, 30), ...chips([['translate', 'many'], ['summarise', 'tasks'], ['answer', 'words']], 50, 14, 0, { tone: 'teal' }).map((c, i) => ({ ...c, y: 14 + 14 * i })), model('scales', 84, 30, 26, { on: 'argue' })],
  'The ideas behind neural networks are decades old.': [model('book', 30, 28, 34), model('hourglass', 68, 28, 30, { on: 'decades' })],
  'They began to work well when three things came together: huge amounts of data from the internet, graphics cards that do many sums at once, and better ways to train deep networks.': [model('globe', 18, 28, 28, { on: 'data' }), model('graphics_card', 50, 28, 30, { on: 'graphics' }), model('layers', 82, 28, 28, { on: 'train' })],
  'Take one away and progress slows.': [...bars([['data', 0.9, 0, 'teal'], ['cards', 0.9, 0, 'orange'], ['methods', 0.15, 'away', 'grey']], 30, 22, 20), model('snail', 84, 40, 20, { on: 'slows' })],
  // the smallest children
  'Some machines can help you.': [loop('machine', 34, 30, 42), model('child', 74, 30, 40, { on: 'you' })],
  'They are in phones and in cars.': [model('phone', 28, 28, 36, { on: 'phones' }), model('car', 72, 32, 38, { on: 'cars' })],
  'Look at the phone.': [model('phone', 50, 29, 46)],
  'It finds your face!': [model('phone', 30, 29, 42), model('happy', 70, 28, 34, { on: 'face' })],
  'It has seen many faces before.': [...models([['happy', 'many'], ['calm', 'faces'], ['sad', 'before']], 20, 28, 30, 26)],
  'This helper finds faces.': [model('camera', 30, 28, 36), model('happy', 72, 28, 32, { on: 'faces' })],
  'That helper plays songs.': [model('speaker', 34, 29, 36), text('♪', 72, 26, { on: 'songs' })],
  'Each one can do one thing.': [model('camera', 26, 26, 28), model('speaker', 72, 26, 28), chip('one thing each', 50, 49, { tone: 'purple', on: 'thing' })],
};
