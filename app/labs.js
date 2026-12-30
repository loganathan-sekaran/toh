// The labs: hands-on tasks for the lessons that have nothing to train. A lesson has several labs of
// different kinds (its `tasks`), each done and scored by itself.
//   fix     a table is cleaned by hand: find what is wrong, correct a value or remove a row
//   line    a line is moved between two groups of dots, and then meets new dots
//   tune    a learning rate is set, and a real descent shows what it does
//   pairs   things that belong together are joined
//   build   something is put together from parts, and what comes back depends on the parts
//   teach   sentences are labelled, and a small model really learns from those labels
//   balance ten examples are taken from two groups, and a model is tried on both
//   sort    cards are put into bins, one after the other
//   read    a graph is touched to find the places that are asked for
//   gate    a threshold is set on the scores of a model, and both error rates move with it
//   order   steps are put into their order, by dragging them, and checked at once
// All but the cards are done by hand and worked out, not picked from answers (see core/handsOn.js).
// Each card says where it belongs (`bin`, a number) and why, which is shown after the answer.
// The score of a lab is its accuracy: the share that is right, also when what was missed is tried again. See core/labs.js.
// A lab is known by its lesson and its number there: `cleaning:0`. A lab marked `hard` is an advanced one:
// harder cases for those who want to leap ahead. It pays double and has badges of its own.
const sort = (title, ask, bins, cards, more = {}) => ({ kind: 'sort', title, ask, bins, cards: cards.map(([text, bin, why]) => (Array.isArray(text) ? { cells: text, bin, why } : { text, bin, why })), ...more });
const order = (title, ask, steps, why) => ({ kind: 'order', title, ask, steps, why });
// A table to clean by hand. A row is [cells, what to do, why, column, right value]: the last two for a row
// whose value in that column is to be corrected, and after them other values that are as good, and the unit the
// value is in when it is not that of the column: it is shown beside the value. `facts`, which any lab can
// have, says what else has to be known, and what words mean that the lesson did not explain: nothing may come up
// only in the result. `model` names two columns and some true pairs: then a
// line is fitted to the cleaned table, and how far it is off says how good the cleaning was.
const fix = (title, ask, columns, rows, more = {}) => ({ kind: 'fix', title, ask, columns, cards: rows.map(([cells, bin, why, at, to, also, unit]) => ({ cells, bin, why, ...(bin === FIX ? { at, to, ...(also ? { also } : {}), ...(unit ? { unit } : {}) } : {}) })), ...more });
// Two groups of dots to part with a line: [x, y, group], x and y from 0 to 1. The line is set on the
// `train` dots and then meets the `test` dots.
const line = (title, ask, axes, groups, train, test, why, more = {}) => ({ kind: 'line', title, ask, axes, groups, train: train.map(([x, y, group]) => ({ x, y, group })), test: test.map(([x, y, group]) => ({ x, y, group })), why, ...more });
const tune = (title, ask, why, more = {}) => ({ kind: 'tune', title, ask, why, ...more });
// Things that belong together, to be joined: [left, right, why].
const pairs = (title, ask, list, more = {}) => ({ kind: 'pairs', title, ask, pairs: list.map(([left, right, why]) => ({ left, right, why })), ...more });
// Something to put together from `slots` parts: [text, whether it belongs, why]. `replies` are what comes
// back for a poor, a middling and a good result.
const build = (title, ask, slots, parts, replies, more = {}) => ({ kind: 'build', title, ask, slots, parts: parts.map(([text, good, why]) => ({ text, good, why })), replies, ...more });
// Sentences to label, and then a small model learns from those labels: [text, label]. It is tried on `test`.
const teach = (title, ask, groups, items, test, why, more = {}) => ({ kind: 'teach', title, ask, groups, items: items.map(([text, label]) => ({ text, label })), test: test.map(([text, label]) => ({ text, label })), why, ...more });
// Ten examples to take from two groups of people, for a model that is then tried on both: dots are [x, y, answer].
const balance = (title, ask, names, a, b, testA, testB, why, more = {}) => ({ kind: 'balance', title, ask, names, budget: 10, a, b, testA, testB, why, ...more });
// The scores a model gave to cases where no is right and to cases where yes is right. The learner sets the threshold
// so that no more than `limit` of the first get a yes, with as few misses as possible. `test` are new cases.
const gate = (title, ask, names, limit, no, yes, test, why, more = {}) => ({ kind: 'gate', title, ask, names, limit, no, yes, test, why, ...more });
// A graph to read: `xs` along the bottom, `lines` as [name, values], and the places to find in it, each as [question, from,
// to, why].
const read = (title, ask, graph, x, y, xs, lines, asks, more = {}) => ({ kind: 'read', title, ask, graph, x, y, xs, lines: lines.map(([name, values]) => ({ name, values })), asks: asks.map(([question, from, to, why]) => ({ ask: question, from, to, why })), ...more });
const KEEP = 0, FIX = 1, REMOVE = 2, ACTS = ['Keep', 'Fix', 'Remove'];

const LABS = {
  basics: { title: 'Is it AI, and how does it learn?', intro: 'Teach a model with a line, then sort machines and ways of learning.', tasks: [
    line('Teach it to tell ripe from unripe', 'A model parts two groups with a line. Move the line so that the ripe fruit is above it and the unripe fruit below.', ['Softness', 'Sweetness'], ['Unripe', 'Ripe'],
      [[0.31, 0.48, 0], [0.58, 0.81, 1], [0.27, 0.29, 0], [0.95, 0.7, 1], [0.29, 0.41, 0], [0.85, 0.68, 1], [0.38, 0.19, 0], [0.65, 0.62, 1], [0.13, 0.12, 0], [0.49, 0.65, 1], [0.28, 0.28, 0], [0.71, 0.51, 1], [0.29, 0.35, 0], [0.8, 0.57, 1]],
      [[0.46, 0.3, 0], [0.65, 0.44, 1], [0.31, 0.38, 0], [0.64, 0.63, 1], [0.07, 0.53, 0], [0.75, 0.63, 1], [0.39, 0.37, 0], [0.72, 0.65, 1], [0.31, 0.39, 0], [0.83, 0.81, 1]],
      'That is what training does: it moves a line until the examples are on the right sides. The real test is fruit it has not seen.'),
    sort('Learned or programmed?', 'Did this machine learn from examples, or does it follow fixed steps?', ['Learned from examples', 'Follows fixed steps'], [
      ['A phone that unlocks when it sees your face', 0, 'It learned your face from pictures of it. Nobody wrote a rule for your nose.'],
      ['A calculator adding two numbers', 1, 'Adding is one exact rule. Nothing has to be learned.'],
      ['A mail filter that spots new kinds of spam', 0, 'It learned from mails that people marked as spam, so it catches new ones too.'],
      ['A traffic light on a timer', 1, 'It changes after a fixed number of seconds, whatever happens on the road.'],
      ['An app that names the bird in your photo', 0, 'It learned from many labelled bird photos.'],
      ['A washing machine running its programme', 1, 'The steps are fixed at the factory: fill, wash, rinse, spin.'],
      ['A keyboard that suggests your next word', 0, 'It learned from text which word often follows which.'],
      ['An alarm clock ringing at seven', 1, 'One rule: ring when the time is seven.'],
    ]),
    sort('Three ways to learn', 'Which way of learning is this?', ['Supervised', 'Unsupervised', 'Reinforcement'], [
      ['Photos with the name of the animal on each', 0, 'Each example comes with its right answer, the label.'],
      ['Grouping shoppers who buy alike, with no groups given', 1, 'There are no labels. The model finds the groups itself.'],
      ['A robot that gets a point each time it stays upright', 2, 'It tries, and a reward tells it how well that went.'],
      ['House prices learned from sold houses, each with its price', 0, 'The price of each sold house is the right answer to learn from.'],
      ['A program that learns a game by playing it a million times', 2, 'Winning and losing are the reward. Nobody shows it the best move.'],
      ['Sorting news stories into topics nobody named', 1, 'No story has a label. Similar stories end up together.'],
    ], { facts: ['Supervised: the examples come with their right answers.', 'Unsupervised: there are no answers, and the model looks for groups.', 'Reinforcement: it tries things, and a reward tells it how well that went.'] }),
  ] },
  around: { title: 'Spot the AI around you', intro: 'Join things you use with the AI in them, then name its job.', tasks: [
    pairs('Which AI is behind it?', 'Join each thing you use with what the AI in it does.', [
      ['A map app', 'Predicts when you will arrive', 'It estimates the time from the traffic so far.'],
      ['A camera', 'Finds the faces in the picture', 'It recognises what is in the picture, to focus on it.'],
      ['A video app', 'Picks what you may like next', 'It recommends from what you and others like you watched.'],
      ['A keyboard', 'Guesses your next word', 'It learned which word often follows which.'],
      ['A mail app', 'Sorts out the spam', 'It learned from mails that people marked as spam.'],
      ['A translator', 'Turns one language into another', 'It learned from many texts that exist in both languages.'],
    ]),
    sort('What is it doing?', 'Which job is the AI doing here?', ['Recognising', 'Predicting', 'Recommending', 'Creating'], [
      ['A camera that finds the faces in a picture', 0, 'It says what is in the picture: that is recognising.'],
      ['A weather app saying rain is likely tomorrow', 1, 'It estimates something that has not happened yet.'],
      ['A video app choosing what to show you next', 2, 'It picks from many things the ones you may like.'],
      ['A chatbot writing a poem', 3, 'It makes something new that was not there before.'],
      ['A phone turning your speech into text', 0, 'It recognises the words in the sound.'],
      ['A map estimating when you will arrive', 1, 'The arrival time is a prediction from traffic so far.'],
      ['A shop showing "others also bought"', 2, 'It suggests items from what similar shoppers chose.'],
      ['A tool that draws a picture from a sentence', 3, 'The picture is new. It is generated, not found.'],
      ['A bank noticing a strange payment', 0, 'It recognises a pattern that does not look like your usual payments.'],
    ], { facts: ['Recognising: saying what something is.', 'Predicting: estimating what will happen.', 'Recommending: picking what you may like.', 'Creating: making something new.'] }),
    order('How a suggestion is made', 'A video app suggests what to watch. Put what happens in order.', ['You watch some videos and skip others', 'The app records what you chose', 'A model compares you with viewers like you', 'It scores the videos you have not seen', 'The highest scores are shown to you'],
      'Your choices are the data. The model finds people with similar choices and suggests what they liked.'),
  ] },
  rules: { title: 'Rules or learning?', intro: 'Let examples draw the line, then decide where rules are enough.', tasks: [
    line('Spam or not: draw the line', 'No rule was written here. Move the line so that the spam is above it and the normal mail below.', ['Links in the mail', 'Words in capitals'], ['Normal mail', 'Spam'],
      [[0.33, 0.73, 0], [0.8, 0.86, 1], [0.36, 0.45, 0], [0.75, 0.72, 1], [0.19, 0.29, 0], [0.51, 0.76, 1], [0.37, 0.63, 0], [0.74, 0.77, 1], [0.38, 0.41, 0], [0.43, 0.87, 1], [0.23, 0.44, 0], [0.64, 0.95, 1], [0.45, 0.47, 0], [0.52, 0.85, 1]],
      [[0.47, 0.6, 0], [0.77, 0.62, 1], [0.26, 0.5, 0], [0.75, 0.77, 1], [0.37, 0.68, 0], [0.7, 0.81, 1], [0.58, 0.25, 0], [0.77, 0.8, 1], [0.43, 0.39, 0], [0.5, 0.72, 1]],
      'Nobody wrote "more than three links is spam". The line came from the examples, and a mail that lies close to it can still land on the wrong side.'),
    sort('Which fits the job?', 'Would you write rules for this, or let a model learn it?', ['Write rules', 'Let it learn'], [
      ['Working out the tax on a bill', 0, 'The law gives the exact rule. A model could only get it wrong.'],
      ['Telling a cat from a dog in a photo', 1, 'Nobody can write down what makes a cat in pixels. Examples can show it.'],
      ['Checking that a password has eight characters', 0, 'One clear rule, always right.'],
      ['Understanding spoken words', 1, 'Voices differ too much for rules. It has to be learned from many speakers.'],
      ['Sorting numbers from small to large', 0, 'A short exact procedure does it perfectly.'],
      ['Guessing whether a review is happy or angry', 1, 'Mood hides in many wordings. Examples teach it better than a word list.'],
      ['Opening a gate when a valid ticket is scanned', 0, 'Valid or not is a lookup, not a judgement.'],
      ['Finding a tumour in an X-ray', 1, 'The signs are subtle and varied. A model learns them from marked scans.'],
      ['Converting kilometres to miles', 0, 'One multiplication. Learning would be a waste.'],
      ['Recommending a song you may like', 1, 'Taste has no formula. It is learned from what people listened to.'],
    ]),
    order('Make a learned spam filter', 'A filter shall learn what spam is. Put the steps in order.', ['Collect mails that people marked as spam or not', 'Keep a part of them back for testing', 'Train the model on the rest', 'Test it on the mails it has not seen', 'Use it, and keep collecting what people mark'],
      'Examples first, a test part kept back, then training, then an honest test, and learning goes on while it is used.'),
  ] },
  numbers: { title: 'Read the numbers', intro: 'Set a learning rate by hand, then read results like a model builder.', tasks: [
    tune('Set the learning rate', 'A model walks downhill to make its loss small. Set the learning rate so that the loss is under 0.01 as soon as you can: two steps earn full marks.',
      'Too small, and it crawls. Too large, and it jumps over the lowest point, further each time. In between there is a rate that arrives quickly.', { facts: ['The loss says how wrong the model is.', 'The learning rate says how far the model moves in each step.'] }),
    sort('Good sign or warning sign?', 'What does this number tell you?', ['Good sign', 'Warning sign'], [
      ['The loss falls with every round of training', 0, 'A falling loss means the mistakes are getting smaller.'],
      ['99 percent right on training data, 60 percent on new data', 1, 'It memorised its examples. That gap is overfitting.'],
      ['The model says 55 percent sure and is right about half the time', 0, 'Its confidence matches how often it is right. That is honest.'],
      ['95 percent accuracy, where 95 of 100 examples are "no" anyway', 1, 'Always answering "no" gives the same score. The number says little.'],
      ['The loss jumps up and down wildly', 1, 'The learning rate is probably too large.'],
      ['Scores on training and on new data are close', 0, 'What it learned carries over to examples it has not seen.'],
      ['The average is pulled up by one huge value', 1, 'One outlier can make an average mislead. Look at the middle value too.'],
      ['Accuracy on the test set was measured once, at the end', 0, 'A test that is used only once stays a fair test.'],
    ], { facts: ['The loss says how wrong a model is. Smaller is better.', 'Training data is what it learned from. New data and the test set are examples it has not seen.'] }),
    sort('Which number answers it?', 'Which kind of number do you need here?', ['Average', 'Percent', 'Probability'], [
      ['How tall is a typical pupil of this class?', 0, 'One number that stands for many: the average.'],
      ['What share of the test answers were right?', 1, 'A share of a whole is a percent.'],
      ['How likely is rain tomorrow?', 2, 'How sure something is that has not happened: a probability.'],
      ['How sure is the model that this photo shows a cat?', 2, 'A model gives its answer with a probability.'],
      ['How many of every hundred mails are spam?', 1, 'Out of a hundred is exactly what percent means.'],
      ['What is the usual error of the price guesses?', 0, 'The errors of all guesses, summed up in one typical value.'],
      ['Which word is most likely to come next?', 2, 'A language model gives every word a probability.'],
      ['How much of the data is kept for testing?', 1, 'A part of the whole, such as twenty percent.'],
    ], { facts: ['Average: one number that stands for many values.', 'Percent: a share of things that were counted.', 'Probability: how likely or how sure something is.'] }),
    sort('Read a test result', 'Of 100 mails, 10 are spam. The model flags 8, and 6 of those are spam. True or false?', ['True', 'False'], [
      ['It caught 6 of the 10 spam mails', 0, 'Six of the flagged mails were spam.'],
      ['It missed 4 spam mails', 0, 'Ten were spam and six were caught.'],
      ['It wrongly flagged 2 good mails', 0, 'Eight were flagged, and only six of them were spam.'],
      ['Its accuracy is 60 percent', 1, 'It was right on 6 spam and 88 good mails: 94 percent.'],
      ['Of the mails it flagged, three quarters were spam', 0, 'Six of eight is three quarters.'],
      ['Flagging nothing at all would be 90 percent accurate', 0, 'Ninety mails are good. That is why accuracy alone says little here.'],
      ['It called most good mails spam', 1, 'Only 2 of 90 good mails were flagged.'],
      ['It caught every spam mail', 1, 'Four spam mails got through.'],
      ['Flagging all 100 mails would make a better filter', 1, 'It would catch all spam and bury 90 good mails with it.'],
    ], { hard: true, facts: ['To flag a mail means to call it spam.', 'Accuracy is the share of all 100 mails that it got right, spam or not.'] }),
  ] },
  prompts: { title: 'Write a better prompt', intro: 'Build a prompt from parts and see what comes back, then judge prompts.', tasks: [
    build('Build a prompt', 'You want a birthday message for your grandmother, who grows roses in her garden. Put a prompt together from four parts.', 4, [
      ['Write a birthday message', true, 'It says what you want done.'],
      ['for my grandmother, who loves her garden', true, 'It says who it is for, and something to make it hers.'],
      ['in four warm sentences', true, 'It says how long, and in what tone.'],
      ['and end with a wish for her roses', true, 'A detail only you can give makes the answer yours.'],
      ['Make it good', false, 'Good in what way? It has to guess.'],
      ['You know what I mean', false, 'It does not. It has only the words you type.'],
      ['Write something nice', false, 'Something about what, and for whom?'],
      ['Quickly please', false, 'A chatbot is as fast as it is. This tells it nothing.'],
    ], [
      'Happy birthday! I hope you have a great day and that all your wishes come true.',
      'Happy birthday, Grandma! I hope your day is as lovely as you are. Have a wonderful time.',
      'Happy birthday, dear Grandma! Your garden shows how much love you put into everything. Thank you for all you have grown, flowers and family alike. May your roses bloom brighter than ever this year.',
    ]),
    sort('Clear or vague?', 'Will a chatbot know what you want? Where a prompt says "this", the text is sent along with it.', ['Clear', 'Too vague'], [
      ['"Tell me about animals."', 1, 'Which animals, how much, and for whom? It has to guess.'],
      ['"Explain photosynthesis to a ten-year-old in five sentences."', 0, 'It names the topic, the reader and the length.'],
      ['"Make it better."', 1, 'Better in what way? Shorter, friendlier, more exact?'],
      ['"List three risks of this plan, each in one line."', 0, 'A clear task and a clear shape for the answer.'],
      ['"Write something about my trip."', 1, 'It knows nothing about the trip or what you need the text for.'],
      ['"Translate this into Tamil and keep the polite tone."', 0, 'The task and the thing to keep are both said.'],
      ['"Is it good?"', 1, 'What "it" is and what "good" means are both missing.'],
      ['"Check this sum step by step and say where I went wrong."', 0, 'It says what to do and how to show the answer.'],
    ]),
    order('A prompt in good order', 'Put the parts of a good prompt in order. Begin with the reader, and hand over the material before you say how the answer shall look.', ['Who the answer is for', 'What you want done', 'The text or facts to work with', 'The shape of the answer', 'What to do when unsure'],
      'Start with the reader and the task, give the material, then say how the answer should look and what to do when it does not know.'),
    sort('Repair the prompt', 'What does this prompt need first? Check the material, then the reader, then the shape.', ['Say who it is for', 'Say the shape', 'Give the material', 'Good as it is'], [
      ['"Explain how vaccines work."', 0, 'For a child or for a nurse? The answer differs completely.'],
      ['"Summarise the report." (Nothing is attached.)', 2, 'No report was given. It can only invent one.'],
      ['"Tell a ten-year-old about volcanoes."', 1, 'How long, and as a story or a list? The shape is open.'],
      ['"For a ten-year-old, list five facts about volcanoes, one line each."', 3, 'Reader, task and shape are all there.'],
      ['"Is my answer right?" (Nothing is attached.)', 2, 'It has seen neither the question nor your answer.'],
      ['"Describe our solar system."', 0, 'Without a reader it cannot choose the level.'],
      ['"Give ideas for a class trip for twelve-year-olds near Chennai."', 1, 'How many ideas, and how much about each?'],
      ['"Decline this invitation in three polite sentences." (It is attached.)', 3, 'Task, tone, length and material are all given.'],
    ], { hard: true, facts: ['The material is the text or the facts that the prompt speaks of.', 'The shape is how long the answer is, and in what form.'] }),
  ] },
  data: { title: 'Look at a dataset', intro: 'Label data and teach a model with it, then look closer at datasets.', tasks: [
    teach('Label the data, then teach', 'Label each review as happy or unhappy. A small model learns from your labels and is tried on new reviews.', ['Unhappy', 'Happy'], [
      ['I love this phone, it is great', 1], ['Terrible battery, I want my money back', 0], ['Great camera and a lovely screen', 1], ['It broke after a week, very bad', 0],
      ['Fast delivery and it works great', 1], ['Bad sound and a terrible screen', 0], ['Lovely colour, I love it', 1], ['The worst phone, it broke twice', 0],
    ], [
      ['A great phone, I love the camera', 1], ['Very bad, it broke', 0], ['Lovely and fast', 1], ['Terrible, the worst battery', 0], ['It works great', 1], ['Bad screen, I want my money back', 0],
    ], 'The model only counted which words came with which label. Good labels gave it good counts. A wrong label teaches it a wrong word, and it cannot know.'),
    sort('What kind of data?', 'What kind of data is this?', ['Table', 'Text', 'Picture', 'Sound'], [
      ['Heights and weights of a class, one row per child', 0, 'Rows and columns of values: a table.'],
      ['Ten thousand customer reviews', 1, 'Words in sentences.'],
      ['Scans of handwritten digits', 2, 'Each scan is a grid of pixels.'],
      ['Recordings of bird calls', 3, 'Air pressure over time: sound.'],
      ['Sales of every shop for each day of the year', 0, 'One row per shop and day, with numbers in columns.'],
      ['Chat messages between friends', 1, 'Text, even when it is short.'],
      ['Photos of leaves, healthy and sick', 2, 'Pictures, with a label for each.'],
      ['Voice messages', 3, 'Speech is sound before it is words.'],
    ]),
    sort('Feature or label?', 'A model shall predict the price of a house. What is this?', ['Feature', 'Label'], [
      ['The number of rooms', 0, 'Something the model is given to work from.'],
      ['The price the house sold for', 1, 'The answer the model should learn to give.'],
      ['The distance to the station', 0, 'Another thing known about the house.'],
      ['The age of the house', 0, 'Known before the sale, so the model may use it.'],
    ]),
    sort('Which split?', 'Which part of the data is used for this?', ['Training', 'Validation', 'Test'], [
      ['The examples the model learns from', 0, 'Training data is what changes the weights.'],
      ['Comparing two settings while you still build', 1, 'Validation data helps you choose, without touching the test.'],
      ['The one final score you report', 2, 'The test set is used once, at the end.'],
      ['Deciding when to stop training', 1, 'You watch the validation score and stop when it no longer improves.'],
    ]),
    sort('Leak or fair feature?', 'A model shall tell on arrival whether a patient has flu. May it use this?', ['Fair feature', 'A leak'], [
      ['Body temperature measured on arrival', 0, 'Known at the moment the model is asked.'],
      ['Whether flu medicine was prescribed afterwards', 1, 'That is decided after the diagnosis. It gives the answer away.'],
      ['The age of the patient', 0, 'Known beforehand, and it may matter.'],
      ['The final diagnosis code of the doctor', 1, 'This is the answer itself under another name.'],
      ['For how many days the patient has been coughing', 0, 'Something the patient can say on arrival.'],
      ['The number of the flu ward the patient was sent to afterwards', 1, 'Only flu patients go there. The ward is known because of the answer.'],
      ['The month of the year', 0, 'Flu has seasons, and the date is known.'],
      ['A copy of the same patient in the test set', 1, 'Then the test checks memory, not learning.'],
    ], { hard: true, facts: ['A leak gives the answer away, but is not known yet when the model is asked.', 'A test example that the model has seen before is a leak too.'] }),
  ] },
  cleaning: { title: 'Clean a dataset', intro: 'Clean small tables by hand: find what is wrong, correct what can be corrected, and remove what cannot be used.', tasks: [
    fix('Pupils of a class', 'This table shall teach a model to predict height from age. Find what is wrong in it and put it right.', ['Name', 'Age', 'Height (cm)', 'Sex'], [
      [['Asha', '11', '142', 'girl'], KEEP, 'Every value is there and looks sensible.'],
      [['Ravi', '12', '1.50', 'boy'], FIX, 'The height is in metres, the others are in centimetres. It is 150.', 2, '150', null, 'm'],
      [['Meena', '11', '', 'girl'], REMOVE, 'The height is what the model shall learn, and it is missing. This row cannot teach that.'],
      [['Asha', '11', '142', 'girl'], REMOVE, 'The same pupil a second time. A duplicate counts her twice.'],
      [['Karthik', '112', '148', 'boy'], FIX, 'An age of 112 is a typing slip. The school register says 12.', 1, '12'],
      [['Divya', '12', '151', 'Girl'], FIX, 'It has a capital G, and the other rows say girl. A computer would count Girl and girl as two different groups.', 3, 'girl'],
      [['Arun', '13', '171', 'boy'], KEEP, 'Tall for his age, but possible, and measured twice. A true outlier stays.'],
      [['Priya', '12', '15', 'girl'], REMOVE, 'Fifteen centimetres is impossible, and she cannot be measured again.'],
      [['Sanjay', '11', '139', 'boy'], KEEP, 'Nothing wrong here.'],
    ], { model: { x: 1, y: 2, unit: 'cm', truth: [[11, 141], [12, 149], [13, 158]] }, facts: ['1 metre (m) is 100 centimetres (cm).', 'No two pupils have the same name.', 'To a computer, a word with a capital letter is another word than the same one without.', 'The school register says that Karthik is 12.', 'Arun was measured twice: 171 cm both times.', 'Meena and Priya have moved away and cannot be measured again. A guessed height would teach something false.'] }),
    fix('Fruit photos with labels', 'This table lists photos for a model that names fruit. Find what is wrong in it and put it right.', ['File', 'What it shows', 'Label'], [
      [['001.jpg', 'a red apple', 'apple'], KEEP, 'The label fits the photo.'],
      [['002.jpg', 'a yellow banana', 'apple'], FIX, 'A wrong label. The photo shows a banana.', 2, 'banana'],
      [['003.jpg', 'a green apple', 'apple'], KEEP, 'Green apples are apples. Variety in the examples is good.'],
      [['004.jpg', 'too dark to see anything', 'orange'], REMOVE, 'Nobody can tell what it shows, so the model cannot learn from it.'],
      [['005.jpg', 'an orange', 'Orange '], FIX, 'The capital letter and the space after it make it another label than orange for a computer.', 2, 'orange'],
      [['006.jpg', 'an apple and a banana together', 'apple'], REMOVE, 'One label cannot be right for two fruits. It would teach something false.'],
      [['001.jpg', 'a red apple', 'apple'], REMOVE, 'The same file again: a duplicate.'],
      [['007.jpg', 'a banana, cut in slices', 'banana'], KEEP, 'Unusual but correct. The model should see such cases too.'],
    ], { facts: ['Each photo gets one label, and only one.', 'Labels are written in small letters, with no space after them (shown as ␣). To a computer, any difference makes another label.', 'None of these photos can be taken again.'] }),
    sort('Before you train', 'Is this a good habit when cleaning data?', ['Good habit', 'Bad habit'], [
      ['Clean a copy and keep the original untouched', 0, 'Then every step can be checked and done again.'],
      ['Delete every unusual value without looking', 1, 'Some unusual values are true, and the most interesting ones.'],
      ['Write down each cleaning step', 0, 'New data must be cleaned in exactly the same way.'],
      ['Fill gaps with a guess and tell nobody', 1, 'Guesses hide in the data and are believed like real values.'],
      ['Count how many examples each label has', 0, 'It shows whether the mix is fair before training starts.'],
      ['Use the answer column as one of the features', 1, 'That is a leak. The model looks perfect and learns nothing.'],
    ]),
    fix('Weather records', 'This table shall teach a model to predict rain. Find what is wrong in it and put it right.', ['Date', 'City', 'Temp (°C)', 'Rain (mm)'], [
      [['2024-03-01', 'Chennai', '31', '0'], KEEP, 'Complete and sensible.'],
      [['01/03/2024', 'Madurai', '33', '0'], FIX, 'The day comes first here. In the form of the others it is 2024-03-01.', 0, '2024-03-01'],
      [['2024-03-02', 'chennai', '30', '2'], FIX, 'For a computer, chennai and Chennai are two cities. One spelling for all.', 1, 'Chennai'],
      [['2024-03-02', 'Madurai', '86', '0'], FIX, 'The temperature is in Fahrenheit, the others are in Celsius. It is 30.', 2, '30', null, '°F'],
      [['2024-03-03', 'Chennai', '32', '-5'], REMOVE, 'Rain cannot be negative, and rain is what the model shall learn. Nobody knows the true value.'],
      [['2024-03-03', 'Ooty', '14', '12'], KEEP, 'Cool and wet, but Ooty is a hill town. A true outlier stays.'],
      [['2024-02-30', 'Madurai', '34', '0'], REMOVE, 'The thirtieth of February does not exist, so nobody knows which day this was.'],
      [['2024-03-04', 'Chennai', '31', '0.0'], KEEP, 'Read as numbers, 0.0 and 0 are the same value.'],
      [['2024-03-01', 'Chennai', '31', '0'], REMOVE, 'The first row once more: a duplicate.'],
      [['2024-03-05', 'Madurai', '', '4'], FIX, 'A feature is missing but the rain is there. The usual value for that city and day goes in, with a note.', 2, '33', ['34', '33.5']],
    ], { hard: true, facts: ['From °F to °C: take away 32, times 5, divided by 9.', 'To a computer, a name with a small first letter is another city.', 'In row 2, the date was written with the day first, then the month.', 'The rain gauge was broken when it wrote -5. For rain, 0 and 0.0 are the same.', 'Ooty is a hill town, much cooler than the other two.', 'Early March in Madurai is usually 33 to 34 °C. It may fill in a missing temperature. Missing rain is never filled in.'] }),
  ] },
  phases: { title: 'Run a training', intro: 'Put one training in order, then decide what to do when the numbers speak.', tasks: [
    order('One training, start to end', 'You have a set of labelled photos. Put the steps of one training in order.', [
      'Split the photos into three sets', 'Check that it can learn ten photos by heart', 'Choose a learning rate in short trials', 'Train, epoch after epoch', 'Stop when validation no longer improves', 'Open the test set once',
    ], 'Split first, try small, then train. Validation says when to stop, and the test comes once, at the end.'),
    sort('Which word is meant?', 'Which word fits?', ['Batch', 'Iteration', 'Epoch'], [
      ['The 32 photos that are shown together', 0, 'A batch is the handful of examples for one correction.'],
      ['Every photo of the training set was used once', 2, 'One round through all of them is an epoch.'],
      ['One guess, one loss and one correction', 1, 'That is one iteration. An epoch has many of them.'],
      ['After it, one looks at the validation loss', 2, 'The usual moment to look is at the end of an epoch.'],
      ['1,000 photos in groups of 50: there are 20 of these in each epoch', 1, 'Each group gives one correction, and 1,000 divided by 50 is 20.'],
      ['If the memory of the computer is too small, make this smaller', 0, 'All examples of a batch have to fit into the memory at once.'],
    ]),
    sort('What would you do now?', 'You look at the losses. What is the next step?', ['Go on training', 'Stop, keep the best', 'Smaller learning rate', 'A stronger model'], [
      ['Both losses have fallen in every one of the last epochs', 0, 'It still improves on new examples, so there is no reason to stop.'],
      ['Validation was best eight epochs ago and has risen since', 1, 'It only learns by heart now. The best epoch is the one to keep.'],
      ['The loss jumps from 0.5 to 3 and then to 40', 2, 'The steps are too large and leap over the lowest point.'],
      ['Both losses are high and have not moved for a long time', 3, 'It learns too little. More units or better features may help.'],
      ['Validation rose once by a hair, and then fell again', 0, 'One small jump is normal. The direction counts.'],
      ['Training falls towards zero, and validation climbs', 1, 'That is overfitting. Go back to the epoch where validation was lowest.'],
      ['The loss grows with every single iteration', 2, 'Each correction overshoots, and the next one overshoots further.'],
    ], { facts: ['The loss says how wrong the model is. Smaller is better.', 'Overfitting: the model learns its examples by heart, and does worse on new ones.'] }),
    sort('Read the numbers', 'Training loss first, then validation loss. What do they say?', ['Learns well', 'Learns by heart', 'Learns too little'], [
      ['0.30 and 0.34, both falling', 0, 'Both are low and close together, and still getting better.'],
      ['0.02 and 0.95', 1, 'Nearly perfect on its own examples and poor on new ones.'],
      ['0.88 and 0.90, after 50 epochs', 2, 'The gap is small, but both are high: it has hardly learned.'],
      ['0.10 and 0.12, both falling', 0, 'Low, close together and improving.'],
      ['Epoch 10: 0.4 and 0.5. Epoch 30: 0.1 and 0.8', 1, 'Training improved while validation got worse.'],
      ['0.70 and 0.71. Always guessing the average gives 0.72', 2, 'It is hardly better than the simplest guess there is.'],
      ['0.25 and 0.29. Always guessing the average gives 0.90', 0, 'Far better than the simplest guess, on new examples too.'],
      ['Epoch 5: 0.6 and 0.6. Epoch 40: 0.6 and 0.6', 2, 'Nothing moves any more, and the loss is still high.'],
    ], { hard: true, facts: ['The loss says how wrong the model is. Smaller is better.', 'Validation examples are ones the model does not learn from.'] }),
  ] },
  outcomes: { title: 'Count the outcomes', intro: 'Name each outcome, choose the right measure, then work it out.', tasks: [
    pairs('Name and question', 'Join each measure with the question it answers.', [
      ['Accuracy', 'How much of everything was right?', 'All right answers, divided by all cases.'],
      ['Precision', 'How many of the alarms were right?', 'It looks only at the cases where the model said yes.'],
      ['Recall', 'How much of what was there was found?', 'It looks only at the cases where yes is right.'],
      ['F1 score', 'Are the alarms and the finds both good?', 'It is high only when precision and recall are both high.'],
      ['Average miss', 'How far off are the guessed numbers?', 'For models that give a number and not a yes or no.'],
    ]),
    sort('Which outcome is it?', 'A model answers yes or no. Which of the four outcomes is this?', ['True positive', 'True negative', 'False positive', 'False negative'], [
      ['Is it spam? It says yes, and it is an advert for fake pills', 0, 'It said yes, and yes was right.'],
      ['Is it spam? It says yes, and it is a mail from your friend', 2, 'It said yes, and it was wrong: a false alarm.'],
      ['Is the plant sick? It says no, and the plant dies a week later', 3, 'It said no, and it was wrong: a miss.'],
      ['Is the plant sick? It says no, and the plant is in full bloom', 1, 'It said no, and no was right.'],
      ['Is there a dog? It says yes about a photo of a brown teddy bear', 2, 'There is no dog, so the yes was a false alarm.'],
      ['Is there a dog? It says yes, and a small dog hides in the grass', 0, 'It found what was there.'],
      ['Is the payment a fraud? It says no, and the money was stolen', 3, 'The fraud was there, and it was missed.'],
      ['Is the payment a fraud? It says no, and you bought some bread', 1, 'All was well, and it said so.'],
    ], { facts: ['Positive: the model said yes. Negative: it said no.', 'True: it was right. False: it was wrong.'] }),
    sort('Which measure fits?', 'What matters most for this model?', ['Precision', 'Recall', 'Average miss'], [
      ['It looks for a dangerous illness, and a doctor checks each alarm', 1, 'A miss is the worst that can happen. Alarms are checked anyway.'],
      ['It deletes mails for good, without asking', 0, 'A wrong alarm destroys a good mail.'],
      ['It guesses how many minutes a bus will be late', 2, 'The answer is a number, so what counts is how far off it is.'],
      ['It looks for cracks in the wings of an aeroplane', 1, 'No crack may be missed, even if it costs a second look.'],
      ['It picks three songs that you will surely like', 0, 'Its few picks should be right. Nobody misses the others.'],
      ['It guesses the price of a used car', 2, 'A price is close or far off, not simply right or wrong.'],
    ]),
    sort('Work it out', 'Of 100 photos, 20 show a cat. The model says "cat" 25 times, and 15 of those are cats. True or false?', ['True', 'False'], [
      ['There are 15 true positives', 0, 'It said cat, and it was one, 15 times.'],
      ['There are 5 false positives', 1, 'It said cat 25 times and was right 15 times, so there are 10.'],
      ['There are 5 false negatives', 0, 'There are 20 cats, and 15 were found.'],
      ['Its precision is 60 percent', 0, '15 of its 25 alarms were right.'],
      ['Its recall is 60 percent', 1, 'It found 15 of 20 cats: 75 percent.'],
      ['There are 70 true negatives', 0, '80 photos show no cat, and 10 of them were flagged.'],
      ['Its accuracy is 85 percent', 0, '15 cats and 70 others were right: 85 of 100.'],
      ['Never saying "cat" would be 80 percent accurate', 0, '80 of the 100 photos show no cat.'],
    ], { hard: true, facts: ['Precision: right alarms, divided by all alarms.', 'Recall: what was found, divided by what was there.'] }),
  ] },
  thresholds: { title: 'Set the threshold', intro: 'Move a threshold on real scores, and see one mistake turn into the other.', tasks: [
    gate('A filter for spam', 'Set the threshold so that at most 5 percent of the good mails are flagged. Miss as little spam as you can.', ['Good mail', 'Spam'], 0.05,
      [0.02, 0.05, 0.08, 0.1, 0.12, 0.15, 0.17, 0.2, 0.22, 0.24, 0.27, 0.3, 0.32, 0.36, 0.38, 0.42, 0.44, 0.48, 0.58, 0.78],
      [0.28, 0.43, 0.52, 0.57, 0.62, 0.66, 0.68, 0.71, 0.74, 0.77, 0.81, 0.83, 0.86, 0.88, 0.9, 0.92, 0.94, 0.96, 0.97, 0.99],
      { no: [0.04, 0.09, 0.11, 0.16, 0.19, 0.21, 0.26, 0.29, 0.31, 0.34, 0.37, 0.4, 0.43, 0.46, 0.49, 0.52, 0.13, 0.07, 0.23, 0.66], yes: [0.35, 0.51, 0.56, 0.63, 0.67, 0.69, 0.73, 0.76, 0.79, 0.82, 0.84, 0.87, 0.89, 0.91, 0.93, 0.95, 0.72, 0.64, 0.98, 0.85] },
      'The limit decided where the threshold had to be. The misses that are left can only be lowered by a better model.', { facts: ['A score above the threshold is a yes.', 'Dots with a thick edge are mistakes.'] }),
    sort('Raise or lower?', 'Which way should the threshold go?', ['Raise it', 'Lower it', 'Leave it, mend the model'], [
      ['The alarm goes off ten times a night, and nothing is ever wrong', 0, 'Fewer cases will then be called a yes.'],
      ['A check for an illness misses too many people, and alarms are harmless', 1, 'More cases become a yes, so fewer are missed.'],
      ['Both error rates are far too high', 2, 'Moving the threshold only trades one for the other.'],
      ['Good mails keep landing in the spam folder', 0, 'Only the surest cases should be called spam.'],
      ['Sick plants are found too late, and a second look costs nothing', 1, 'Better too many second looks than a plant that is missed.'],
      ['Its scores for yes and for no look exactly alike', 2, 'No threshold can part what the scores do not.'],
    ]),
    sort('Before, during or after?', 'When do you do this?', ['Before training', 'During training', 'After training', 'In real use'], [
      ['Decide how many false alarms are acceptable', 0, 'The limit comes first, before any result can tempt you.'],
      ['Collect enough cases where yes is right', 0, 'With three yes cases no rate can be trusted.'],
      ['Follow the loss and the AUC on the validation set', 1, 'They show from epoch to epoch whether it still gets better.'],
      ['Choose the threshold on the validation set', 2, 'The model has to be finished before its scores can be cut.'],
      ['Measure both error rates once on the test set', 2, 'With the threshold fixed, this is the honest result.'],
      ['Notice that the error rates slowly rise from month to month', 3, 'The world changes, and only watching shows it.'],
    ]),
    gate('A rare and costly alarm', 'Each false alarm stops a factory. Allow at most 2 percent of them, and still find as many faults as you can.', ['Good part', 'Faulty part'], 0.02,
      Array.from({ length: 50 }, (_, k) => Math.round((0.03 + 0.0125 * k + (k > 47 ? 0.1 : 0)) * 100) / 100),
      [0.36, 0.45, 0.53, 0.59, 0.64, 0.69, 0.73, 0.76, 0.78, 0.81, 0.84, 0.86, 0.89, 0.92, 0.95, 0.98],
      { no: Array.from({ length: 50 }, (_, k) => Math.round((0.04 + 0.0125 * k) * 100) / 100), yes: [0.41, 0.5, 0.57, 0.62, 0.67, 0.71, 0.75, 0.77, 0.8, 0.83, 0.85, 0.88, 0.9, 0.93, 0.96, 0.99] },
      'A strict limit costs misses. Whether that is worth it depends on what a stopped factory and a missed fault cost.', { hard: true, facts: ['One of 50 good parts is 2 percent.', 'A score above the threshold is a yes.'] }),
  ] },
  graphs: { title: 'Read the graphs', intro: 'Touch a graph, read its values, and find the place that matters.', tasks: [
    read('A loss curve', 'Touch the graph to read it. Find the place each question asks for.', 'Loss of a photo model', { name: 'epoch', unit: 'epoch' }, { name: 'loss', to: 1 },
      [1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30],
      [['training', [0.95, 0.74, 0.6, 0.51, 0.45, 0.4, 0.34, 0.29, 0.25, 0.22, 0.19, 0.16, 0.14, 0.12, 0.1, 0.08, 0.07, 0.06]], ['validation', [0.97, 0.78, 0.65, 0.57, 0.52, 0.48, 0.43, 0.4, 0.38, 0.37, 0.39, 0.42, 0.45, 0.49, 0.53, 0.57, 0.61, 0.65]]],
      [['Where does it learn fastest?', 1, 3, 'In the first epochs both lines fall steeply.'],
        ['Which epoch would you keep?', 14, 14, 'There the validation loss has its lowest value, 0.37.'],
        ['Where is the gap between the lines widest?', 28, 30, 'At the end the training loss is lowest and the validation loss has risen most.'],
        ['Where has it clearly begun to learn by heart?', 18, 30, 'The validation line rises while the training line goes on falling.']], { facts: ['The loss says how wrong the model is. Smaller is better.', 'Tap a name below the graph to hide or show its line.'] }),
    read('Two rates that cross', 'Along the bottom runs the threshold. Find the place each question asks for.', 'Error rates of a face match', { name: 'threshold', unit: 'threshold' }, { name: 'error rate', to: 1 },
      [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1],
      [['false positive rate', [1, 0.82, 0.58, 0.34, 0.18, 0.1, 0.04, 0.02, 0.01, 0, 0]], ['false negative rate', [0, 0, 0.01, 0.02, 0.05, 0.1, 0.18, 0.3, 0.48, 0.75, 1]]],
      [['Where is the equal error rate?', 0.5, 0.5, 'The two lines cross there: both rates are 0.1.'],
        ['Where does the model say yes to everything?', 0, 0, 'Every case lies above a threshold of 0, so each no case is a false alarm.'],
        ['At most 5% false positives, and as few misses as possible: where?', 0.6, 0.6, 'It is the first place with 0.05 or less. Further right there are more misses.'],
        ['Where does it say no to everything?', 1, 1, 'No score lies above 1, so every yes case is missed.']]),
    pairs('What do you look for?', 'Join each graph with the question you ask it.', [
      ['Loss curve', 'Do both lines fall and stay close?', 'A gap that widens means that it learns by heart.'],
      ['Table in colours', 'Is the diagonal the darkest?', 'The right answers lie there. Dark fields beside it are mix-ups.'],
      ['Two hills', 'How much do they overlap?', 'In the overlap the model cannot tell yes from no.'],
      ['ROC curve', 'How near is the top left corner?', 'There it finds everything without any false alarm.'],
      ['Any graph', 'Where does the side axis begin?', 'A cut axis makes a small change look large.'],
    ]),
    read('Precision, recall and F1', 'Along the bottom runs the threshold. Find the place each question asks for.', 'A filter for spam', { name: 'threshold', unit: 'threshold' }, { name: 'share', to: 1 },
      [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95],
      [['precision', [0.12, 0.2, 0.32, 0.48, 0.62, 0.74, 0.84, 0.92, 0.97, 1]], ['recall', [1, 0.99, 0.97, 0.94, 0.9, 0.84, 0.72, 0.55, 0.32, 0.1]], ['F1', [0.21, 0.33, 0.48, 0.64, 0.73, 0.79, 0.78, 0.69, 0.48, 0.18]]],
      [['Where is the F1 score highest?', 0.55, 0.55, 'It reaches 0.79 there. It is high where both others are high.'],
        ['Which threshold finds nearly all spam, whatever it costs?', 0.05, 0.25, 'On the left the recall is highest, and the precision is poor.'],
        ['It deletes mails for good. Precision of at least 0.9, with the best recall: where?', 0.75, 0.75, 'It is the first place where precision passes 0.9. Further right the recall falls.'],
        ['Where do precision and recall cross?', 0.55, 0.65, 'Between these two places they change sides, near 0.8.']], { hard: true, facts: ['Precision: right alarms, divided by all alarms.', 'Recall: what was found, divided by what was there.'] }),
  ] },
  faces: { title: 'Check a face', intro: 'Set the threshold of a face match, then name what went wrong.', tasks: [
    gate('How alike must two faces be?', 'Set the threshold so that no stranger is accepted. Refuse the right person as seldom as you can.', ['Two different people', 'The same person'], 0.01,
      [0.04, 0.07, 0.1, 0.12, 0.14, 0.16, 0.18, 0.2, 0.22, 0.24, 0.26, 0.28, 0.3, 0.32, 0.34, 0.37, 0.4, 0.44, 0.49, 0.57],
      [0.42, 0.54, 0.61, 0.66, 0.69, 0.71, 0.74, 0.76, 0.78, 0.8, 0.82, 0.84, 0.86, 0.88, 0.9, 0.91, 0.93, 0.95, 0.97, 0.99],
      { no: [0.05, 0.09, 0.11, 0.15, 0.17, 0.19, 0.21, 0.25, 0.27, 0.29, 0.31, 0.33, 0.35, 0.36, 0.38, 0.41, 0.43, 0.46, 0.51, 0.55], yes: [0.5, 0.58, 0.63, 0.67, 0.7, 0.72, 0.75, 0.77, 0.79, 0.81, 0.83, 0.85, 0.87, 0.89, 0.92, 0.94, 0.96, 0.98, 0.73, 0.68] },
      'Here a false positive is a false accept, and a false negative is a false reject.', { facts: ['The score says how alike two pictures are.', 'With 20 pairs of strangers, one accepted stranger is already 5 percent.'] }),
    sort('What went wrong?', 'Name the mistake.', ['False accept', 'False reject', 'Spoof taken for real', 'Real taken for spoof'], [
      ['Your sister opens your phone with her own face', 0, 'A real, living face of somebody else was matched with yours.'],
      ['Your phone does not know you with your new glasses', 1, 'You are the right person, and you were refused.'],
      ['A printed photo of you opens the door', 2, 'The match is right. Liveness should have stopped the paper.'],
      ['The app says "please show a real face", and you are standing there', 3, 'A living person was taken for a fake.'],
      ['A video of the owner on a tablet is let in', 2, 'The screen was not noticed: a spoof that passed as real.'],
      ['A stranger who looks like you is let in', 0, 'Two people were taken for one.'],
      ['In poor light you have to try three times until it knows you', 1, 'Each refusal of the right person is a false reject.'],
    ], { facts: ['The match asks who it is. Liveness asks whether it is a living person.', 'A spoof is a fake face, such as a photo, a screen or a mask.'] }),
    pairs('Short names', 'Join each short name with what it counts.', [
      ['FAR', 'Strangers who were accepted', 'The false accept rate, measured with pairs of different people.'],
      ['FRR', 'The right people who were refused', 'The false reject rate, measured with two pictures of one person.'],
      ['EER', 'The value where both rates are equal', 'The equal error rate, used to compare models.'],
      ['APCER', 'Spoofs that passed as real', 'The dangerous error of liveness, measured for each kind of spoof.'],
      ['BPCER', 'Real people taken for spoofs', 'The annoying error of liveness.'],
    ]),
    sort('Read the report', 'A face check was tested. What does each line tell you?', ['Good news', 'A problem', 'Says too little'], [
      ['1 false accept in a million, with 2 percent false rejects', 0, 'Both rates are named together, and both are low.'],
      ['"Our model is 99.9 percent accurate"', 2, 'Which mistake, at which threshold, on which people? It does not say.'],
      ['Photos pass in 0 percent of all tries, masks in 45 percent', 1, 'Whoever wants to deceive will bring a mask.'],
      ['The false reject rate is alike in all age groups', 0, 'The check serves young and old equally well.'],
      ['"No spoof got through", tested with printed photos only', 2, 'Nothing is known about screens and masks.'],
      ['The people of the test were in the training set too', 1, 'It knows these faces, so the score is too good.'],
      ['Tested with 5,000 new people and six kinds of spoof', 0, 'New people and many kinds of spoof make an honest test.'],
      ['People with dark skin are refused four times as often', 1, 'That is unfair, and the total rate can hide it.'],
    ], { hard: true }),
  ] },
  networks: { title: 'Which network for which data?', intro: 'Match networks to jobs, then choose one for many different cases.', tasks: [
    pairs('Match the network to its job', 'Join each kind of network with the job it suits best.', [
      ['Dense', 'A price from ten numbers', 'A few numbers with no order or neighbours.'],
      ['Convolutional', 'Cracks in photos of a bridge', 'One filter finds the same shape anywhere in a picture.'],
      ['Recurrent', 'Tomorrow from the last thirty days', 'A sequence in time, read step by step with a memory.'],
      ['Transformer', 'A summary of a long report', 'Attention links words that are far apart.'],
      ['Autoencoder', 'Pictures squeezed into a few numbers', 'It learns a small code, and how to unpack it.'],
      ['Generative', 'New faces that belong to nobody', 'It makes new examples that look like its data.'],
    ]),
    sort('Pick the network', 'Which kind of network suits this best?', ['Dense', 'Convolutional', 'Recurrent', 'Transformer'], [
      ['Predict a house price from ten numbers about the house', 0, 'A few numbers with no order or neighbours: a dense network is enough.'],
      ['Tell ripe from unripe fruit in photos', 1, 'Pictures have neighbouring pixels. Filters find edges and colours anywhere.'],
      ['Predict tomorrow\'s temperature from the last thirty days', 2, 'A sequence in time, read step by step with a memory.'],
      ['Translate a long paragraph into another language', 3, 'Attention links words that are far apart, which long text needs.'],
      ['Decide from age, income and savings whether a loan is repaid', 0, 'A row of a table. Dense layers weigh the columns against each other.'],
      ['Find cracks in photos of a bridge', 1, 'A crack looks the same wherever it is. Convolution reuses one filter everywhere.'],
      ['Spot a wrong beat in a heart signal', 2, 'A signal over time. What came before matters for what comes now.'],
      ['Answer questions about a long document', 3, 'The answer may depend on a sentence far away. Attention can look there.'],
      ['Read a number plate from a camera', 1, 'Letters are shapes in a picture, wherever the plate is.'],
      ['Sort flowers by four measurements', 0, 'Four numbers per flower: small and dense.'],
      ['Continue a melody, note after note', 2, 'Notes come in order. A short memory of the last ones is needed.'],
      ['Summarise a chat of a hundred messages', 3, 'It has to weigh all messages against each other at once.'],
    ], { facts: ['Take a recurrent network for signals, notes and values over time, and a transformer for language.'] }),
    sort('More special cases', 'Which fits here?', ['Autoencoder', 'Generative network', 'No network needed'], [
      ['Squeeze pictures into a few numbers and rebuild them', 0, 'An autoencoder learns a small code and how to unpack it.'],
      ['Draw new faces that belong to nobody', 1, 'A generative network makes new examples that look like its data.'],
      ['Add up the prices in a basket', 2, 'Exact arithmetic. A rule is right every time.'],
      ['Find card payments that look unlike all the usual ones', 0, 'What it rebuilds badly is unusual. That finds odd cases without labels.'],
      ['Make a photo of a horse look like a painting', 1, 'It creates a new picture in another style.'],
      ['Decide with 40 examples and three clear columns', 2, 'Too little data for a network. A simple rule or a small tree does better.'],
      ['Remove noise from old recordings', 0, 'It learns what clean sound looks like and rebuilds without the noise.'],
      ['Check whether a date is a weekend', 2, 'A calendar rule. Nothing to learn.'],
    ]),
    sort('Harder cases', 'Which suits this best? Some jobs need two kinds together.', ['Convolutional', 'Recurrent', 'Transformer', 'Two together'], [
      ['Describe in one sentence what a photo shows', 3, 'One part reads the picture, another writes the sentence.'],
      ['Find the moments in a video where a goal is scored', 3, 'Each frame is a picture, and the frames form a sequence.'],
      ['Predict electricity demand hour by hour', 1, 'A sequence in time with daily rhythm.'],
      ['Tell sick cells from healthy ones under a microscope', 0, 'Shapes and textures in a picture.'],
      ['Write code from a description in words', 2, 'Long text in, long text out, with links across far distances.'],
      ['Read handwriting from a scanned page, line by line', 3, 'Filters see the strokes, and a sequence model reads them in order.'],
      ['Spot a pedestrian in a single camera image', 0, 'One picture, and the person can be anywhere in it.'],
      ['Predict where a bus is next from its route so far', 1, 'Positions over time, each depending on the ones before.'],
      ['Answer a question using three long articles', 2, 'Attention finds the few sentences that matter among thousands.'],
      ['Watch a sensor, reading by reading, for a slow drift', 1, 'A stream of values where the trend over time is the signal.'],
      ['Compare two contracts and list what differs', 2, 'It has to relate each clause of one text to the other.'],
    ], { hard: true, facts: ['Take a recurrent network for signals, notes and values over time, and a transformer for language.', 'Two together: when a job needs a picture network and one for sequences or language.'] }),
  ] },
  project: { title: 'Run a project', intro: 'Pack what a project needs, put its steps in order, and catch mistakes.', tasks: [
    build('Pack for a project', 'You start a project to sort customer mails. Choose the five things it needs.', 5, [
      ['A clear question the model shall answer', true, 'Without it, nobody knows which data or which score matters.'],
      ['Mails that people have sorted already', true, 'These are the examples it learns from.'],
      ['A test set that stays locked away', true, 'It gives the one honest score at the end.'],
      ['A simple baseline to beat', true, 'It shows whether the clever model is worth it.'],
      ['A plan to watch it after it goes to work', true, 'Mails change, and a model goes stale.'],
      ['The biggest model there is', false, 'Bigger is not better with little data. Start small.'],
      ['Only the best of twenty runs', false, 'That is luck presented as skill.'],
      ['The test set, to tune the settings', false, 'A test set that was used for choosing no longer tells the truth.'],
      ['Data that nobody has looked at', false, 'A model believes its data completely, wrong labels and all.'],
    ], [
      'The project looks finished after a week, and fails with the first real mails.',
      'The model works, but nobody can say how well, or whether it still works next month.',
      'The model beats the baseline on mails it has never seen, and somebody will notice when it slips.',
    ]),
    order('From idea to working model', 'Put the steps of a real project in order.', ['Say exactly what question the model shall answer', 'Find or collect the data', 'Clean the data and split it', 'Build a simple baseline', 'Train a real model and compare', 'Look at the mistakes it makes', 'Run the final test once', 'Put it to work and keep watch'],
      'The question comes before the data, a baseline before the big model, and the final test only once, just before it goes to work.'),
    sort('Sound step or mistake?', 'Is this a sound way to work?', ['Sound', 'A mistake'], [
      ['Trying many settings and checking each on the test set', 1, 'Then the test set has been used for choosing and no longer tells the truth.'],
      ['Starting with a model so simple it is almost a rule', 0, 'A baseline shows whether the complicated model is worth it.'],
      ['Reading fifty wrong answers one by one', 0, 'The mistakes show what the score hides.'],
      ['Collecting data before knowing the question', 1, 'Without the question, nobody knows which data is needed.'],
      ['Checking the model again months after it went to work', 0, 'The world changes, and a model that was good can go stale.'],
      ['Reporting only the best of twenty runs', 1, 'That is luck presented as skill.'],
    ]),
    sort('What went wrong?', 'A project failed. Which mistake was it?', ['A leak', 'Overfitting', 'The wrong question', 'A stale model'], [
      ['Perfect in testing, useless in use: one column held the answer', 0, 'The model read the answer instead of learning.'],
      ['Excellent on its training examples, poor on everything new', 1, 'It memorised the examples.'],
      ['It predicts clicks very well, but the shop wanted more sales', 2, 'A good model for a question nobody asked.'],
      ['Good last year, worse each month since prices changed', 3, 'The world moved on and the model did not.'],
      ['The rows of the test set were also in the training data', 0, 'The test could be answered from memory.'],
      ['A huge network was trained on two hundred examples', 1, 'Far too many weights for so little data.'],
      ['It sorts tickets by length, but the team needed urgency', 2, 'What was measured is not what was wanted.'],
      ['A fashion model that still suggests the styles of ten years ago', 3, 'Its data is old, and taste has changed.'],
    ], { hard: true, facts: ['A leak: the model could see the answer, or had seen the test.', 'Overfitting: it learned its examples by heart.', 'Stale: the world changed after the training.'] }),
  ] },
  tools: { title: 'Pick the tool', intro: 'Join each tool with its job, then pick tools for tasks.', tasks: [
    pairs('The right tool for the job', 'Join each tool with what it is made for.', [
      ['pandas', 'Tables: load, filter, clean', 'pandas is the tool for data in rows and columns.'],
      ['scikit-learn', 'Classic models in a few lines', 'It has trees, lines and neighbours, and the scores to judge them.'],
      ['PyTorch', 'Deep networks on a graphics card', 'It computes the gradients that training a network needs.'],
      ['A notebook', 'Code, results and notes together', 'Each piece of code shows its result right under it.'],
      ['Git', 'Every version of your work', 'It remembers what changed, when, and by whom.'],
      ['NumPy', 'Fast arithmetic on grids of numbers', 'Nearly every other tool is built on it.'],
    ]),
    sort('Which tool?', 'Which tool would you reach for?', ['pandas', 'scikit-learn', 'PyTorch or Keras', 'Git'], [
      ['Load a spreadsheet and drop the empty rows', 0, 'pandas is made for tables: loading, filtering and cleaning.'],
      ['Train a decision tree on a small table', 1, 'scikit-learn has the classic models, each in a few lines.'],
      ['Build a network with twenty layers for pictures', 2, 'Deep networks need a library that computes gradients on a graphics card.'],
      ['Go back to the version of your code from last week', 3, 'Git remembers every version.'],
      ['Work out the average of each column', 0, 'One line in pandas.'],
      ['Split data into training and test, and measure accuracy', 1, 'scikit-learn has the splits and the scores ready.'],
      ['Fine-tune a ready-made language model', 2, 'Large models are trained and adjusted with these libraries.'],
      ['Work on the same project with two friends', 3, 'Git merges everybody\'s changes and shows who changed what.'],
    ], { facts: ['scikit-learn also has ready tools to split data and to measure accuracy, the share of right answers.'] }),
    order('A first project in Python', 'You want to train your first model on a table, and to save the version that worked. Put the steps in order.', ['Open a notebook', 'Load the table with pandas', 'Look at the data and clean it', 'Split it into training and test', 'Train a model with scikit-learn', 'Measure how often it is right on the test part', 'Save your work with Git'],
      'Load, look and clean before any training. Split before training, measure on the test part, and save the version that worked.'),
  ] },
  trust: { title: 'Fair, safe and honest', intro: 'Mix data fairly for two groups, then name problems and judge what to do.', tasks: [
    balance('A fair mix', 'A voice model can learn from ten recordings. Choose how many come from each of two accents, so that it works for both.', ['Accent A', 'Accent B'],
      [[0.16, 0.31, 0], [0.32, 0.67, 1], [0.16, 0.27, 0], [0.28, 0.82, 1], [0.16, 0.16, 0], [0.3, 0.76, 1], [0.36, 0.37, 0], [0.24, 0.7, 1], [0.43, 0.25, 0], [0.2, 0.62, 1]],
      [[0.76, 0.73, 0], [0.73, 0.27, 1], [0.77, 0.78, 0], [0.83, 0.3, 1], [0.62, 0.78, 0], [0.65, 0.26, 1], [0.65, 0.72, 0], [0.7, 0.3, 1], [0.98, 0.72, 0], [0.81, 0.16, 1]],
      [[0.23, 0.34, 0], [0.24, 0.75, 1], [0.26, 0.19, 0], [0.29, 0.65, 1], [0.38, 0.23, 0], [0.3, 0.72, 1], [0.32, 0.23, 0], [0.32, 0.71, 1], [0.34, 0.34, 0], [0.26, 0.65, 1]],
      [[0.8, 0.76, 0], [0.86, 0.25, 1], [0.79, 0.77, 0], [0.77, 0.3, 1], [0.76, 0.67, 0], [0.68, 0.24, 1], [0.79, 0.86, 0], [0.82, 0.37, 1], [0.8, 0.78, 0], [0.76, 0.35, 1]],
      'A model can only know the people it has heard. Trained on one accent alone, it fails the other completely, and its overall score still looks fine.'),
    sort('What went wrong?', 'What is the problem here?', ['Bias', 'Privacy', 'Made-up answer', 'Fake'], [
      ['A hiring model prefers men because past hires were mostly men', 0, 'It learned an unfair habit from its data.'],
      ['An app keeps recordings of children without asking', 1, 'Data about people needs their consent, and children need extra care.'],
      ['A chatbot names a book that does not exist', 2, 'It wrote something that sounds right without knowing.'],
      ['A video shows a minister saying words she never said', 3, 'The picture and voice were generated to deceive.'],
      ['A face unlock works worse on dark skin', 0, 'Too few such faces were in its training data.'],
      ['A health dataset is shared with names still in it', 1, 'Names must be removed before such data leaves the clinic.'],
      ['A chatbot gives a confident, wrong dose of a medicine', 2, 'Confident wording is no proof. This must be checked with a pharmacist.'],
      ['A voice message copies a relative to ask for money', 3, 'A cloned voice. Call back on a number you know.'],
    ], { facts: ['Made-up answer: the model itself is wrong and does not know it.', 'Fake: someone made it to deceive people.'] }),
    sort('What should you do?', 'Is this the responsible thing to do?', ['Responsible', 'Not responsible'], [
      ['Saying clearly what the model cannot do', 0, 'People can only use a tool well when they know its limits.'],
      ['Testing it on groups of people that were rare in the data', 0, 'That is where unfair mistakes hide.'],
      ['Letting the model decide alone who gets a loan', 1, 'A person must be able to check and to answer for such a decision.'],
      ['Hiding that a text was written by a machine', 1, 'People have a right to know what they are reading.'],
      ['Checking an important answer against a second source', 0, 'A chatbot can be wrong in a very convincing voice.'],
    ]),
    sort('Who should decide?', 'May the model decide this alone?', ['The model alone is fine', 'A person must check'], [
      ['Suggesting the next song', 0, 'A wrong guess costs a skip.'],
      ['Refusing someone a loan', 1, 'It changes a life, and the person has a right to a reason.'],
      ['Sorting holiday photos into albums', 0, 'A mistake is easy to see and to undo.'],
      ['Choosing which patient is treated first', 1, 'Health is at stake. A doctor has to answer for it.'],
      ['Correcting spelling as you type', 0, 'You see each change and can take it back.'],
      ['Marking an exam that decides a place at college', 1, 'Too much depends on it to leave an error unseen.'],
      ['Picking the fastest route on a map', 0, 'A slower route is a small loss.'],
      ['Reporting a person to the police from a camera picture', 1, 'A wrong match can harm an innocent person.'],
    ], { hard: true }),
  ] },
};

const hasLab = (lesson) => !!LABS[lesson];
// The labs of a lesson, each with the name its score is kept under.
const labsOf = (lesson) => (LABS[lesson] ? LABS[lesson].tasks.map((task, k) => ({ ...task, id: `${lesson}:${k}` })) : []);

module.exports = { ACTS, LABS, hasLab, labsOf };
