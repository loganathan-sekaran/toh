// The tour: one scene for each sentence that Professor Pico says on its pages (see core/tour.js).
const { arrow, bars, chip, chips, loop, model, models, pico, text } = require('./kit');

module.exports = {
  // I am Professor Pico
  'I am your teacher here.': [pico('wave', 34, 30, 44), model('book', 74, 32, 26, { on: 'teacher' })],
  'I explain every lesson, I read the quiz to you, and I cheer when you get it right.': [pico('read', 20, 30, 34), model('bulb', 46, 22, 18, { on: 'explain' }), model('question', 64, 32, 20, { on: 'quiz' }), loop('trophy', 86, 28, 26, { on: 'cheer' })],
  'Come along, I will show you around.': [pico('point', 26, 30, 40), arrow(52, 30, 14, { tone: 'orange', on: 'show' }), model('compass', 80, 30, 28, { on: 'around' })],
  // Lessons, layer by layer
  'On the Network page I show every lesson as a neuron in a network.': [loop('neuron', 24, 30, 36, { on: 'neuron' }), ...models([['ball_teal', 'lesson'], ['ball_orange', 'neuron'], ['ball_purple', 'network']], 56, 30, 16, 12), arrow(64, 30, 6, { tone: 'grey', on: 'network' }), arrow(80, 30, 6, { tone: 'grey', on: 'network' })],
  'A lesson opens when the one before it has its star.': [model('ball_teal', 18, 30, 16), model('gold_star', 18, 14, 14, { on: 'star' }), arrow(36, 30, 12, { tone: 'orange', on: 'opens' }), model('padlock', 62, 30, 22, { off: 'star' }), model('ball_orange', 62, 30, 18, { on: 'star' }), loop('unlocking', 86, 30, 22, { on: 'star' })],
  'On the Today page I show you the lesson to go on with.': [chip('Today', 22, 16, { tone: 'navy', size: 5.6 }), pico('point', 22, 38, 26), arrow(44, 30, 10, { tone: 'orange', on: 'show' }), model('book', 72, 30, 30, { on: 'lesson' }), chip('Up next', 72, 52, { tone: 'teal', on: 'go' })],
  // Inside a lesson
  'I explain each idea with a moving scene.': [pico('read', 20, 30, 34), model('bulb', 46, 22, 18, { on: 'idea' }), loop('gears', 78, 30, 34, { on: 'moving' })],
  'You can pause me, go back and change my speed.': [...chips([['pause', 'pause', { tone: 'navy' }], ['back', 'back', { tone: 'teal' }], ['1.5×', 'speed', { tone: 'orange' }]], 20, 22, 30, { size: 5.6 }), model('snail', 36, 44, 16, { on: 'speed' }), loop('rocket', 66, 44, 18, { on: 'speed' })],
  'In many lessons a small model trains on your phone while you watch, and you can try it yourself.': [model('phone', 22, 30, 32, { on: 'phone' }), loop('fitting', 54, 28, 30, { on: 'trains' }), model('eye', 54, 50, 12, { on: 'watch' }), model('gamepad', 84, 30, 24, { on: 'try' })],
  // Quiz, stars and the deep dive
  'I end each lesson with a quiz.': [model('book', 22, 30, 28), arrow(42, 30, 10, { tone: 'grey', on: 'quiz' }), model('exam', 70, 30, 32, { on: 'quiz' })],
  'It earns up to three stars, and you can take it again for more.': [...models([['gold_star', 'earns'], ['gold_star', 'three'], ['gold_star', 'stars']], 18, 26, 18, 16), model('round_again', 80, 30, 24, { on: 'again' })],
  'In the deep dive quiz I ask harder questions, and it pays double points.': [model('stairs', 22, 32, 30, { on: 'deep' }), model('question', 50, 24, 20, { on: 'harder' }), model('coin', 74, 30, 18, { id: 'pay', on: 'pays' }), model('coin', 88, 30, 18, { id: 'twice', on: 'double' })],
  // Your counters at the top
  'I count your days in a row, your points, stars and badges at the top of the home screen.': [...chips([['days', 'days', { tone: 'navy' }], ['points', 'points', { tone: 'orange' }], ['stars', 'stars', { tone: 'yellow' }], ['badges', 'badges', { tone: 'purple' }]], 14, 16, 24, { size: 4.8 }), model('bolt', 14, 36, 14, { on: 'days' }), model('coin', 38, 36, 14, { on: 'points' }), model('gold_star', 62, 36, 14, { on: 'stars' }), model('crown', 86, 36, 14, { on: 'badges' })],
  'Points fly in as you earn them.': [model('coin', 20, 46, 16, { go: [['fly', { x: 74, y: 18, hop: 10 }]] }), chip('+10', 36, 46, { tone: 'orange', size: 5.6, go: [['fly', { x: 74, y: 30, o: 0 }]] }), chip('830', 80, 18, { tone: 'navy', size: 6, go: [['earn', { text: '840', beat: 1 }]] })],
  'Tap the counters to see all your progress and your certificates.': [pico('point', 20, 30, 34), ...bars([['progress', 0.75, 'progress', 'teal']], 52, 24, 0, 30, 12), model('rules', 82, 30, 28, { on: 'certificates' })],
  // Coming back each day
  'In Fine-tuning I bring back the questions you missed.': [model('cards', 26, 30, 32), model('round_again', 56, 30, 22, { on: 'back' }), model('question', 82, 30, 22, { on: 'missed' })],
  'Bookmarks keep ideas you want to see again.': [model('bulb', 26, 30, 26, { on: 'ideas' }), model('flag', 52, 26, 20, { on: 'Bookmarks' }), model('eye', 80, 30, 22, { on: 'see' })],
  'A daily goal and a reminder from me help you keep your streak.': [model('target', 20, 30, 28, { on: 'goal' }), loop('bell', 50, 30, 26, { on: 'reminder' }), ...models([['bolt', 'streak'], ['bolt', 'streak'], ['bolt', 'streak']], 70, 30, 11, 12)],
  // Voice, sound and captions
  'The speaker button on the home screen mutes me and every sound with one press, and the next press brings us back.': [model('speaker', 26, 30, 34, { go: [['mutes', { o: 0.35 }], ['back', { o: 1 }]] }), model('cross', 26, 30, 22, { on: 'mutes', off: 'back' }), pico('point', 74, 30, 34, { go: [['mutes', { o: 0.4 }], ['back', { o: 1 }]] })],
  'Captions show every word I say.': [pico('read', 24, 26, 34), chip('every word I say', 62, 44, { tone: 'navy', size: 5.2, on: 'word' }), chip('CC', 78, 18, { tone: 'teal', size: 6, on: 'Captions' })],
  'In a quiz, tap Read aloud and I read the question to you.': [model('exam', 20, 30, 28), chip('Read aloud', 52, 18, { tone: 'teal', on: 'Read' }), model('speaker', 52, 40, 20, { on: 'aloud' }), pico('read', 84, 30, 30, { on: 'question' })],
  // Make it yours
  'In Settings you tell me your name and level, and choose themes, colours and my voice.': [model('gear', 16, 30, 24), ...chips([['name', 'name', { tone: 'navy' }], ['level', 'level', { tone: 'teal' }]], 44, 16, 22, { size: 4.8 }), ...models([['ball_pink', 'themes'], ['ball_blue', 'colours'], ['ball_yellow', 'colours']], 40, 40, 11, 10), model('speaker', 86, 38, 18, { on: 'voice' })],
  'Others who share this phone get profiles of their own.': [model('phone', 50, 30, 28), model('child', 18, 32, 26, { on: 'Others' }), model('girl', 82, 32, 26, { on: 'profiles' })],
  'Sign in with Google there to keep your progress safe in your Drive.': [model('key', 18, 30, 22, { on: 'Sign' }), arrow(38, 30, 10, { tone: 'grey', on: 'keep' }), model('safe', 62, 32, 30, { on: 'safe' }), model('shield', 88, 28, 20, { on: 'Drive' })],
  // You are ready
  'That is all from me for now.': [pico('wave', 50, 30, 46)],
  'You can take my tour again at any time: Settings, You, Tour of the app.': [model('round_again', 18, 30, 24, { on: 'again' }), ...chips([['Settings', 'Settings', { tone: 'navy' }], ['You', 'You', { tone: 'teal' }], ['Tour of the app', 'Tour', { tone: 'orange' }]], 62, 14, 0, { size: 4.8 }).map((c, i) => ({ ...c, y: 14 + 15 * i }))],
};
