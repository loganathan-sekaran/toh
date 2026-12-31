// The lessons in simple words, for the younger classes. `small` is for KG to class 2: three
// short ideas with big pictures. `young` is for classes 3 to 5. Older classes read the full text
// in concepts.js and lessons/. `watch` says what to look at while the model learns.
const { q } = require('../quiz-tools');

const show = (name, note) => ({ kind: 'prop', name, note });      // one of the moving props
const row = (items, note) => ({ kind: 'row', items, note });       // big pictures, one after another
const flow = (boxes, note) => ({ kind: 'flow', boxes, note });
const bars = (labels, from, to, note) => ({ kind: 'bars', labels, from, to, note });
const idea = (term, say, picture) => ({ term, say, picture });

const EASY = {
  data: {
    name: 'Good examples', about: 'What a machine learns from, and why it must be right.',
    young: {
      ideas: [
        idea('Examples to learn from', 'A machine learns from examples. Photos, words and numbers can all be examples. Many examples together are called a dataset.', row(['📷', '🔤', '🔢', '📚'], 'many examples: a dataset')),
        idea('Examples with answers', 'Often each example comes with its answer. A photo of a cat has the word cat with it. That answer is called a label.', row(['🐱', '🏷️', '🐶', '🏷️'], 'a label for each')),
        idea('Wrong examples teach wrong things', 'If a photo of a dog is marked as a cat, the machine learns it wrong. So people check the examples and fix the mistakes. That is called cleaning the data.', flow(['check', 'fix', 'learn'], 'clean first, then learn')),
        idea('Many kinds, not just many', 'A machine needs different examples. Big dogs, small dogs, and dogs in the dark. If it only ever sees white dogs, it may not know a brown one.', row(['🐕', '🐩', '🐶', '🦮'], 'all kinds of dogs')),
      ],
      quiz: [
        q('Examples to learn from', 'What is a dataset?', '📚 Many examples together', 'Yes! A machine learns from them.', ['🤖 A robot', 'A robot can use one, but it is not one.'], ['🔌 A cable', 'A cable carries power, not examples.'], ['📄 Only one example', 'One is not enough. A dataset is many examples together.']),
        q('Examples with answers', 'What is a label?', '🏷️ The answer that comes with an example', 'Yes! Like the word cat with a photo of a cat.', ['📷 A camera', 'A camera takes the photo. The label says what is on it.'], ['🔋 A battery', 'That gives power.'], ['❓ The question that is asked, without its answer', 'The label is the answer, not the question.']),
        q('Wrong examples teach wrong things', 'A photo of a dog is marked as a cat. What happens?', '😕 The machine learns it wrong', 'Yes. It believes what it is shown.', ['😀 Nothing at all', 'It learns from every example, the wrong ones too.'], ['🧹 The machine fixes it', 'It cannot know. People have to check.'], ['🛑 The machine stops learning', 'It keeps learning. But it learns the wrong thing.']),
        q('Wrong examples teach wrong things', 'What is cleaning the data?', '🔎 Checking the examples and fixing mistakes', 'Yes! Clean examples teach the right things.', ['🧼 Washing the computer', 'No water is needed!'], ['🗑️ Throwing all examples away and starting again', 'Then nothing is left to learn from.'], ['➕ Adding more mistakes', 'Cleaning takes mistakes away. It does not add them.']),
        q('Many kinds, not just many', 'Which examples teach the most about dogs?', '🐕 Many different dogs', 'Yes! Then it knows what all dogs share.', ['🐩 The same dog a hundred times', 'It would only know that one dog.'], ['🐱 Photos of cats', 'Those teach it about cats.'], ['🐕 One dog, very big', 'One dog cannot show how different dogs look.']),
      ],
    },
  },
  basics: {
    name: 'What is AI?', about: 'Meet a machine that learns.',
    small: {
      ideas: [
        idea('A machine that learns', 'AI is a machine that can learn, a bit like you.', row(['🤖', '💡', '😀'], 'a learning machine')),
        idea('It learns from pictures', 'We show it many cats. Then it knows a cat when it sees one!', row(['🐱', '🐈', '🐱', '🤖'], 'many cats')),
        idea('It makes mistakes', 'First it gets things wrong. Then it tries again and gets better. Just like you!', row(['❌', '🔁', '✅'], 'try again')),
      ],
      quiz: [
        q('A machine that learns', 'What can AI do?', '💡 Learn', 'Yes! It is a machine that learns.', ['🍎 Eat apples', 'A machine does not eat.'], ['😴 Get sleepy', 'A machine does not sleep.'], ['🏃 Run fast', 'It has no legs. But it can learn.']),
        q('It learns from pictures', 'How does it learn what a cat is?', '🐱 It sees many cats', 'Yes! Many pictures help it learn.', ['🐟 It eats a fish', 'Eating does not teach it.'], ['🎩 By magic', 'It is not magic. It is practice.'], ['🐶 It sees many dogs', 'Dogs show it dogs. For cats it must see cats.']),
        q('It makes mistakes', 'It got one wrong. What now?', '🔁 It tries again', 'Yes! Trying again makes it better.', ['😭 It cries', 'It just tries once more.'], ['🛑 It stops for ever', 'It does not give up.'], ['🙈 It hides', 'It does not hide. It tries once more.']),
      ],
    },
    young: {
      ideas: [
        idea('What is AI?', 'Most machines only do what a person has told them, step by step. AI is different. It can learn how to do something by itself.', flow(['examples', 'learning', 'answers'], 'it learns by itself')),
        idea('Learning from examples', 'You learned what a dog is by seeing many dogs. A machine learns in the same way. We show it lots of examples, and it finds out what they have in common.', row(['🐶', '🐕', '🐩', '🐶', '🤖'], 'many examples')),
        idea('Guess, check, fix', 'The machine makes a guess. We check it. If the guess is wrong, the machine changes itself a little. It does this thousands of times, and the guesses get better.', flow(['guess', 'check', 'fix', 'guess'], 'again and again')),
        idea('A fair test', 'If you see the answers before a test, the test is not fair. So we test the machine with new pictures that it has never seen.', bars(['old pictures', 'new pictures'], [0.2, 0.2], [0.98, 0.9], 'new pictures count')),
      ],
      quiz: [
        q('What is AI?', 'What is special about AI?', 'It can learn how to do something', 'Nobody has to tell it every single step.', ['It is made of metal and has a face', 'Many machines are. That does not make them AI.'], ['It is always right', 'It makes mistakes too, above all at the start.'], ['It can only do sums', 'It can learn many things, not only sums.']),
        q('Learning from examples', 'You want a machine to know mangoes. What do you give it?', 'Many pictures of mangoes', 'It finds out what they have in common.', ['One very big mango', 'One example is not enough to learn from.'], ['A map of India', 'That does not show what a mango looks like.'], ['Many pictures of apples', 'Apples teach it apples. It must see mangoes.']),
        q('Guess, check, fix', 'What happens after a wrong guess?', 'The machine changes itself a little', 'Small changes, many times, make it better.', ['It forgets everything', 'It keeps what it has learned.'], ['Nothing at all', 'Then it would never get better.'], ['It changes everything at once', 'It only changes a little each time. That is how it gets better step by step.']),
        q('A fair test', 'Why do we test it with new pictures?', 'To see if it has really learned', 'It could know the old pictures by heart.', ['Because old pictures are ugly', 'How they look does not matter.'], ['To make it angry', 'A machine does not get angry.'], ['To teach it the old pictures again', 'A test does not teach. It shows what was learned.']),
      ],
    },
  },
  networks: {
    name: 'Which robot brain?', about: 'Different jobs need different brains.',
    young: {
      ideas: [
        idea('A network', 'Inside many AI machines is a network. It has many small parts joined together, a little like the cells in your brain. Each part does one tiny sum and passes it on.', show('networks', 'many small parts')),
        idea('One for pictures', 'Some networks are good at pictures. They look through a small window and slide it over the picture to find lines and corners.', { kind: 'grid', mode: 'window', note: 'a small window slides along' }),
        idea('One for words', 'Other networks read words in a row and remember what came before. That is good for stories, songs and talking.', flow(['once', 'upon', 'a', 'time'], 'one after another')),
        idea('Pick the right one', 'You eat soup with a spoon, not a fork. It is the same here. First look at the job, then pick the network that fits.', row(['🥣', '🥄', '👍'], 'the right tool')),
      ],
      quiz: [
        q('A network', 'What is a network made of?', 'Many small parts joined together', 'Each part does a tiny sum and passes it on.', ['One big stone', 'It has many parts, not one.'], ['Fishing rope', 'That is another kind of net!'], ['Only two big parts, one for in and one for out', 'A network has very many small parts, not just two.']),
        q('One for pictures', 'How does a picture network look at a picture?', 'Through a small window that slides', 'So it finds a line wherever it is.', ['With its eyes shut', 'It has to see the numbers of the picture.'], ['It only looks at the corner', 'It looks everywhere, bit by bit.'], ['It sees the whole picture at once', 'It moves a small window over the picture, bit by bit.']),
        q('One for words', 'Why must a word network remember?', 'What came before helps with what comes next', 'After "once upon a" you expect "time".', ['Because words are heavy and it must not drop one of them', 'Words have no weight.'], ['It does not have to', 'Without memory it could not follow a story.'], ['To say every word twice', 'It does not repeat words. It uses what came before.']),
        q('Pick the right one', 'You have photos of birds to sort. What do you pick?', 'The network for pictures', 'Photos are pictures, so that one fits.', ['The network for words', 'There are no words in a photo.'], ['A spoon', 'That is for soup!'], ['The network for games', 'That one learns to play. Photos need the picture network.']),
      ],
    },
  },
  clusters: {
    name: 'Make groups', about: 'Put things together that belong together.',
    watch: 'The big marks look for the middle of their group. The dots take the colour of the nearest big mark.',
    small: {
      ideas: [
        idea('Things that belong together', 'Look at your toys. Cars go with cars. Balls go with balls. That makes groups!', row(['🚗', '🚙', '⚽', '🏀'], 'cars and balls')),
        idea('The machine makes groups', 'The machine looks at all the dots. Dots that are close go in one group.', show('clusters', 'close dots, one group')),
        idea('Nobody helps', 'We do not tell it the groups. It finds them all alone. Clever!', row(['🤖', '🔵', '🟠', '🟣'], 'all by itself')),
      ],
      quiz: [
        q('Things that belong together', 'Which one goes with 🐶?', '🐱 Cat', 'Yes! Both are animals.', ['🚗 Car', 'A car is not an animal.'], ['🍌 Banana', 'A banana is fruit.'], ['🏠 House', 'A house is not an animal. The cat is.']),
        q('The machine makes groups', 'Which dots go in one group?', '🔵🔵 Dots that are close', 'Yes! Close dots belong together.', ['🔵 ... 🟠 Dots far away', 'Far away dots go in other groups.'], ['🙈 No dots', 'Every dot gets a group.'], ['🟠 One dot alone', 'One dot is not a group. A group has dots that are close.']),
        q('Nobody helps', 'Who finds the groups?', '🤖 The machine', 'Yes! All by itself.', ['🐘 An elephant', 'No elephant here!'], ['🌙 The moon', 'The moon only shines.'], ['👩‍🏫 The teacher', 'Nobody tells it. The machine finds the groups itself.']),
      ],
    },
    young: {
      ideas: [
        idea('Finding groups', 'Tip out a box of buttons. You can sort them into groups, though nobody told you which groups there are. A machine can do that too.', show('clusters', 'groups in the dots')),
        idea('A mark for each group', 'The machine puts a few big marks between the dots. At first the marks are just anywhere.', row(['📍', '📍', '📍'], 'three marks, three groups')),
        idea('Join and move', 'Each dot joins the nearest mark. Then each mark moves to the middle of its dots. Join, move, join, move, until nothing changes.', flow(['join', 'move', 'join', 'move'], 'until it is quiet')),
        idea('Sometimes it gets stuck', 'If two marks begin in the same group, they share it, and another group gets no mark of its own. Then it helps to start again from new places.', row(['📍', '📍', '🤔', '🔁'], 'start again')),
      ],
      quiz: [
        q('Finding groups', 'Who tells the machine which groups there are?', 'Nobody', 'It finds the groups by itself.', ['The teacher', 'Here there is no teacher.'], ['The dots', 'Dots cannot talk.'], ['The computer shop', 'Nobody tells it, not even the shop. It finds them alone.']),
        q('A mark for each group', 'You want four groups. How many marks do you need?', '4', 'One mark for each group.', ['1', 'Then all dots would be in one group.'], ['40', 'That would make far too many groups.'], ['3', 'Three marks make three groups. Four groups need four.']),
        q('Join and move', 'Where does a mark move to?', 'To the middle of its dots', 'So it stands in the centre of its group.', ['Out of the picture', 'There are no dots out there.'], ['To the biggest dot', 'All dots are the same size.'], ['To the corner of the picture', 'It goes where its own dots are, to their middle.']),
        q('Sometimes it gets stuck', 'It got stuck. What helps?', 'Start again from new places', 'With another start it often works.', ['Shout at it', 'It cannot hear you.'], ['Take away all dots', 'Then there is nothing to group.'], ['Wait a very long time', 'Waiting changes nothing. A new start does.']),
      ],
    },
  },
  mood: {
    name: 'Happy or sad?', about: 'Find happy words and sad words.',
    watch: 'Strong colours show the words that count most. It learns which words are happy and which are sad.',
    small: {
      ideas: [
        idea('Happy words', 'Yay! Yummy! Fun! These words sound happy.', row(['😀', '🎉', '🍦'], 'happy words')),
        idea('Sad words', 'Ouch. Broken. Bad. These words sound sad.', row(['😢', '💔', '🌧️'], 'sad words')),
        idea('The machine listens', 'The machine looks for happy words and sad words. Then it says how you feel.', show('mood', 'happy or sad?')),
      ],
      quiz: [
        q('Happy words', '"What a fun day!" How is that?', '😀 Happy', 'Yes! Fun is a happy word.', ['😢 Sad', 'Fun is not a sad word.'], ['😡 Angry', 'Nobody is angry here.'], ['😴 Sleepy', 'A fun day does not sound sleepy. It sounds happy.']),
        q('Sad words', '"My toy is broken." How is that?', '😢 Sad', 'Yes. A broken toy makes us sad.', ['😀 Happy', 'A broken toy is not happy.'], ['😴 Sleepy', 'It says nothing about sleep.'], ['😂 Funny', 'Nobody laughs about a broken toy.']),
        q('The machine listens', 'What does the machine look for?', '💬 Words', 'Yes! Words show how we feel.', ['🧦 Socks', 'Socks do not talk.'], ['🍕 Pizza', 'Yummy, but no.'], ['🎵 Songs', 'It reads words. It does not listen to songs.']),
      ],
    },
    young: {
      ideas: [
        idea('Words have feelings', 'Great, lovely and fun sound happy. Awful, broken and boring sound sad. A machine can learn which is which.', show('mood', 'happy or sad')),
        idea('Points for words', 'Every word gets points. Great gets two plus points. Broken gets two minus points. A word like the gets none.', bars(['great', 'the', 'broken'], [0.5, 0.5, 0.5], [1, 0.5, 0.05], 'more is happier')),
        idea('Add them up', 'Now add all the points of a sentence. If the plus points win, the machine says happy. If the minus points win, it says sad.', { kind: 'words', words: ['the', 'film', 'was', 'great'], weights: [0, 0.1, 0, 1], note: 'great counts most' }),
        idea('The tricky word not', 'The film was not good. The machine sees good and thinks you are happy. The little word not turns it around, and that is hard for a machine.', { kind: 'words', words: ['not', 'good'], weights: [0.3, 1], note: 'oh no, it sees "good"' }),
      ],
      quiz: [
        q('Words have feelings', 'Which word sounds sad?', 'Awful', 'It gets minus points.', ['Lovely', 'That is a happy word.'], ['Fun', 'That is a happy word too.'], ['Nice', 'Nice sounds happy. Awful sounds sad.']),
        q('Points for words', 'How many points does the word "the" get?', 'None, or nearly none', 'It is in happy and in sad sentences.', ['Very many', '"The" does not tell us how you feel.'], ['A hundred minus points', '"The" is not a sad word.'], ['Ten plus points', 'It is in happy and in sad sentences, so it tells nothing.']),
        q('Add them up', 'A sentence has 5 plus points and 2 minus points. What does the machine say?', 'Happy', '5 is more than 2, so plus wins.', ['Sad', 'Then the minus points would have to win.'], ['Nothing', 'It always adds up and answers.'], ['Angry', 'There are more plus points than minus points, so it is happy.']),
        q('The tricky word not', '"This is not fun." Why is that hard?', '"Fun" is happy, but "not" turns it around', 'The machine must look at both words together.', ['The sentence is too long', 'It has only four words.'], ['Machines cannot read the word "this" at the start', 'It can. That word is easy.'], ['"Fun" is a sad word', 'Fun is a happy word. The word "not" makes the sentence sad.']),
      ],
    },
  },
  maze: {
    name: 'The maze', about: 'Help it find the way out.',
    watch: 'Green squares are good places. The green grows from the goal back to the start.',
    small: {
      ideas: [
        idea('Lost in a maze', 'The machine is in a maze. It cannot see the way out.', show('maze', 'where is the way?')),
        idea('It tries', 'It goes here. Bump, a wall! It goes there. It tries again and again.', row(['🚶', '🧱', '🔁', '🚶'], 'try, bump, try')),
        idea('A star for the goal', 'It found the goal! It gets a star. Next time it knows the way better.', row(['🚶', '🏁', '⭐'], 'hooray!')),
      ],
      quiz: [
        q('Lost in a maze', 'What does it look for?', '🏁 The way out', 'Yes! It wants to reach the goal.', ['🐱 A cat', 'No cat in this maze.'], ['🍰 A cake', 'Yummy, but it wants the goal.'], ['⭐ A star in the sky', 'It looks for the way out of the maze.']),
        q('It tries', 'Bump! It hit a wall. What now?', '🔁 Try another way', 'Yes! It tries again.', ['🛑 Stay there for ever', 'Then it never gets out.'], ['🔨 Break the wall', 'Walls stay where they are.'], ['😴 Go to sleep', 'Sleeping does not get it out. It tries another way.']),
        q('A star for the goal', 'When does it get a star?', '🏁 At the goal', 'Yes! The goal is good.', ['🧱 At a wall', 'A wall gives no star.'], ['😴 When it sleeps', 'It must reach the goal.'], ['🚶 At every step', 'Steps cost a little. Only the goal gives the star.']),
      ],
    },
    young: {
      ideas: [
        idea('Learning by trying', 'Nobody shows the machine the way. It walks around, bumps into walls, and sometimes finds the goal. That is how you learned to ride a bicycle.', show('maze', 'no map, only trying')),
        idea('Rewards', 'Reaching the goal brings a reward. Each step costs a tiny bit. So the machine likes to reach the goal, and it likes to be quick.', flow(['step', 'step', 'step', 'reward'], 'good at the end')),
        idea('News travels back', 'First, only the square beside the goal is known to be good. Next time, the square before it. So the good news walks back to the start, square by square.', { kind: 'flow', boxes: ['start', 'square', 'square', 'goal'], backwards: true, note: 'from the goal back' }),
        idea('Try something new', 'If it always takes the way it knows, it may miss a shorter one. So now and then it tries a new way, just to see.', row(['➡️', '➡️', '🎲', '➡️'], 'a surprise now and then')),
      ],
      quiz: [
        q('Learning by trying', 'Who shows the machine the way?', 'Nobody', 'It finds the way by trying.', ['A guide with a map', 'There is no map and no guide.'], ['The walls', 'Walls only stop it.'], ['Another machine', 'No one shows it. It finds the way by trying.']),
        q('Rewards', 'Why does the machine like short ways?', 'Every step costs a little', 'Fewer steps cost less.', ['Its feet hurt', 'It has no feet!'], ['Long ways are not allowed', 'They are allowed, but they cost more.'], ['Short ways are prettier', 'Pretty does not count. Every step costs a little.']),
        q('News travels back', 'Which square turns green first?', 'The one beside the goal', 'The reward is right next to it.', ['The start', 'The start hears the news last.'], ['All at once', 'The news moves one step at a time.'], ['The one in the middle', 'The good news starts at the goal and spreads from there.']),
        q('Try something new', 'Why does it sometimes try a new way?', 'It may find a shorter one', 'If it never tried, it would never know.', ['It is bored', 'A machine does not get bored.'], ['It forgot the old way', 'It still knows the old way.'], ['Someone tells it to', 'Nobody tells it. Trying new ways can find a shorter one.']),
      ],
    },
  },
  chess: {
    name: 'Chess', about: 'It plays against itself. Then you play against it!',
    watch: 'Each step is a whole game. The machine plays both sides, and then it looks at who won.',
    young: {
      ideas: [
        idea('It only knows the rules', 'We tell the machine how the pieces move, and nothing more. At first it plays any move at all. It even gives its queen away!', show('chess', 'the queen catches the king')),
        idea('It plays against itself', 'It plays the white pieces and the black pieces. So it always has a friend to play with, day and night, hundreds of times.', row(['🤖', '♟️', '🤖'], 'both sides')),
        idea('Who won?', 'After each game it looks at who won. The side with more strong pieces wins more often. So it learns that strong pieces are worth keeping.', bars(['pawn', 'rook', 'queen'], [0, 0, 0], [0.11, 0.55, 1], 'the queen is worth most')),
        idea('Think before you take', 'You could take a pawn. But what if you lose your queen on the next move? The machine thinks about that first. You should too!', flow(['look', 'think', 'move'], 'think first')),
      ],
      quiz: [
        q('It only knows the rules', 'How does it play in its very first game?', 'Any move at all', 'It does not know yet what is good.', ['Like a champion', 'It has to learn first.'], ['It does not play', 'It plays, only not very well.'], ['It only moves the king', 'It tries any piece, without knowing what is good.']),
        q('It plays against itself', 'Who does it play against?', 'Against itself', 'It plays white and black.', ['Against a king', 'The king is only a piece on the board.'], ['Against nobody', 'There are always two sides.'], ['Against you', 'It learns by playing against itself, very many times.']),
        q('Who won?', 'Which piece does it find out is worth the most?', 'The queen', 'The side that keeps its queen wins more often.', ['The pawn', 'A pawn is worth the least.'], ['All are the same', 'At first it thinks so. Then it learns.'], ['The horse', 'The horse is good, but the queen is worth the most.']),
        q('Think before you take', 'What should you do before you take a piece?', 'Look what can happen next', 'Your own piece may be taken back.', ['Close your eyes', 'Then you see nothing at all.'], ['Always take', 'Sometimes it is a trap.'], ['Count the squares of the board', 'The board is always the same. The next move matters.']),
      ],
    },
  },
  hanoi: {
    name: 'The tower', about: 'Move the rings, one by one.',
    watch: 'It wants to move the whole tower. One ring at a time, and never a big one on a small one.',
    small: {
      ideas: [
        idea('A tower of rings', 'Here is a tower of rings. We want to move it to another stick.', show('hanoi', 'move the tower')),
        idea('Two rules', 'Move one ring at a time. Never put a big ring on a small ring!', row(['1️⃣', '⭕', '👍'], 'one at a time')),
        idea('Practice', 'The machine starts with one ring. Then two. Then three. It gets better and better!', row(['🥉', '🥈', '🥇'], 'better and better')),
      ],
      quiz: [
        q('A tower of rings', 'What do we move?', '⭕ Rings', 'Yes! We move the rings.', ['🐘 Elephants', 'Too heavy!'], ['🌳 Trees', 'Trees stay in the ground.'], ['⚽ Balls', 'The tower is made of rings, not balls.']),
        q('Two rules', 'How many rings can you move at a time?', '1️⃣ One', 'Yes! Only one at a time.', ['3️⃣ Three', 'That is too many.'], ['🔟 Ten', 'Far too many!'], ['2️⃣ Two', 'Only one ring may move at a time.']),
        q('Practice', 'How does it start?', '🥉 With one ring', 'Yes! First easy, then harder.', ['💯 With a hundred rings', 'That is much too hard to begin.'], ['🚫 With no ring', 'Then there is nothing to move.'], ['🔟 With ten rings', 'Ten is too hard at first. It starts with one.']),
      ],
    },
    young: {
      ideas: [
        idea('The puzzle', 'Move the tower to the last stick. You may move one ring at a time, and a bigger ring may never lie on a smaller one.', show('hanoi', 'the Tower of Hanoi')),
        idea('Each ring doubles the work', 'One ring needs one move. Two rings need three moves. Three rings need seven. Each new ring doubles the moves and adds one more.', bars(['1 ring: 1', '2 rings: 3', '3 rings: 7'], [0, 0, 0], [0.14, 0.43, 1], 'more rings, more moves')),
        idea('Start small', 'The machine begins with one ring. When it is good at that, it gets two. You learn sums in the same way, first easy and then hard.', flow(['1', '2', '3', '4'], 'step by step')),
        idea('Finding the rule', 'After a while it does more than remember moves. It finds a rule that works for tall towers too, even ones it has never seen.', row(['📏', '💡', '🗼'], 'one rule for all towers')),
      ],
      quiz: [
        q('The puzzle', 'What is not allowed?', 'A big ring on a small ring', 'Small rings always lie on bigger ones.', ['Moving one ring', 'That is just what you should do.'], ['Using the middle stick', 'You may use all three sticks.'], ['A small ring on a big ring', 'That is allowed. Big on small is not.']),
        q('Each ring doubles the work', '3 rings need 7 moves. How many do 4 rings need?', '15', 'Double 7 is 14, and one more is 15.', ['8', 'It is not just one more. It doubles first.'], ['14', 'Nearly! Double 7 is 14, and then add one.'], ['10', 'It is double and one more: 7 and 7 and 1 make 15.']),
        q('Start small', 'Why does it start with one ring?', 'Easy first, then hard', 'It learns step by step, like you.', ['The other rings are lost', 'They come later.'], ['One ring is the hardest', 'It is the easiest.'], ['It only has one ring', 'It has more rings. It starts small to learn the rule.']),
        q('Finding the rule', 'What is better than remembering every move?', 'Knowing the rule', 'A rule also works for towers it has never seen.', ['Guessing', 'Guessing often goes wrong.'], ['Having more sticks', 'The puzzle has three sticks.'], ['Playing faster', 'Fast does not help when the tower grows. The rule does.']),
      ],
    },
  },
  flowers: {
    name: 'Three flowers', about: 'Which flower is it?',
    watch: 'Every dot is one real flower. The colour shows its kind. The machine learns where each kind lives in the picture.',
    small: {
      ideas: [
        idea('Three kinds of flowers', 'Blue, orange, purple. Three kinds of flowers! Can the machine tell which is which?', show('flowers', 'three kinds')),
        idea('Big or small', 'We measure the flowers. This leaf is long. That leaf is short.', row(['🌸', '📏', '🌷'], 'long or short')),
        idea('Now it knows', 'After many flowers the machine looks at a new one and says its name.', row(['🌼', '🤖', '✅'], 'I know this one!')),
      ],
      quiz: [
        q('Three kinds of flowers', 'How many kinds of flowers are there?', '🌸🌷🌼 Three', 'Yes! One, two, three.', ['🌸 One', 'There are more than one.'], ['🌸🌷🌼🌻🌹 Five', 'That is too many. Count again.'], ['🌸🌷 Two', 'Count again. There are three kinds.']),
        q('Big or small', 'What do we use to measure?', '📏 A ruler', 'Yes! A ruler shows how long it is.', ['🥄 A spoon', 'A spoon is for eating.'], ['🎈 A balloon', 'A balloon cannot measure.'], ['⏰ A clock', 'A clock tells the time. A ruler measures a flower.']),
        q('Now it knows', 'What helps it learn flowers?', '🌸🌸🌸 Seeing many flowers', 'Yes! Many flowers teach it.', ['🚿 A shower', 'Water helps flowers, not machines!'], ['🍫 Chocolate', 'It cannot eat.'], ['🌸 Seeing one flower', 'One flower is too few. It needs to see many.']),
      ],
    },
    young: {
      ideas: [
        idea('Three flowers', 'There are three kinds of iris. To us they look nearly the same. Can a machine tell them apart?', show('flowers', 'three kinds of iris')),
        idea('Measure them', 'The machine does not see the flower. It only gets numbers, such as how long and how wide the leaves are.', row(['🌸', '📏', '🔢'], 'from flower to numbers')),
        idea('Measure the right thing', 'Some numbers help a lot, others do not. To tell a cat from a mouse, the size helps. The number of ears does not.', bars(['size', 'number of ears'], [0.3, 0.3], [1, 0.05], 'how much it helps')),
        idea('Keep some for the test', 'A hundred flowers are for learning. Fifty are hidden. With the hidden ones we test if it has really learned.', flow(['learn', 'learn', 'test'], 'no peeking')),
      ],
      quiz: [
        q('Three flowers', 'What should the machine find out?', 'Which kind of iris it is', 'There are three kinds to choose from.', ['How the flower smells', 'It has no nose.'], ['Who planted it', 'The numbers do not say that.'], ['How tall the garden is', 'It looks at the flower, not at the garden.']),
        q('Measure them', 'What does the machine get?', 'Numbers from measuring', 'Long and wide, written as numbers.', ['The real flower', 'It only gets the measurements.'], ['A song', 'There is no music here.'], ['A photo of the garden', 'It only gets the numbers that were measured.']),
        q('Measure the right thing', 'You want to tell an elephant from an ant. What helps most?', 'How heavy it is', 'An elephant is much heavier than an ant.', ['Whether it is alive', 'Both are alive, so that does not help.'], ['The day of the week', 'That says nothing about the animal.'], ['How clean it is', 'Both can be clean or dirty.']),
        q('Keep some for the test', 'Why are 50 flowers hidden?', 'For a fair test', 'It must not see the test flowers before.', ['They are too pretty', 'That does not matter.'], ['Someone lost them', 'We hid them on purpose.'], ['To give them water', 'They are kept back to test the machine fairly.']),
      ],
    },
  },
  digits: {
    name: 'Reading numbers', about: 'It learns to read 0 to 9.',
    watch: 'It looks at a number and says which one it is. The longest bar is its answer.',
    small: {
      ideas: [
        idea('Numbers on paper', 'You can write a two. I can write a two. They do not look the same!', row(['2️⃣', '✍️', '🤔'], 'every hand is different')),
        idea('Little squares', 'The machine sees little squares. Some are black. Some are white.', show('digits', 'a picture of squares')),
        idea('It reads', 'It looks at many numbers. Then it can read yours!', row(['✍️', '🤖', '3️⃣'], 'it is a three!')),
      ],
      quiz: [
        q('Numbers on paper', 'Which one is a number?', '7️⃣ Seven', 'Yes! Seven is a number.', ['🐶 Dog', 'A dog is an animal.'], ['🍎 Apple', 'An apple is fruit.'], ['🅰️ The letter A', 'A is a letter. Seven is a number.']),
        q('Little squares', 'What does the machine see?', '⬛⬜ Little squares', 'Yes! Black and white squares.', ['🌈 A rainbow', 'Only black and white here.'], ['🦋 A butterfly', 'No butterfly here.'], ['✏️ A pencil', 'It sees the picture as little squares.']),
        q('It reads', 'How does it learn to read numbers?', '✍️ It looks at many', 'Yes! Many numbers teach it.', ['👓 It gets glasses', 'It has no eyes for them.'], ['🛌 It sleeps', 'It must practise.'], ['🔢 It counts to ten', 'Counting is not reading. It must look at many numbers.']),
      ],
    },
    young: {
      ideas: [
        idea('Everyone writes differently', 'Your seven looks a bit different from mine. You can still read both. A machine has to learn that.', row(['7️⃣', '✍️', '🤖'], 'many ways to write 7')),
        idea('A picture is made of squares', 'The machine sees the number as a small board of eight by eight squares. Each square is lighter or darker.', { kind: 'grid', mode: 'pixels', note: '64 little squares' }),
        idea('A sliding window', 'It slides a small window over the picture and looks for lines and corners. A line up here, a corner down there. Together they make a seven.', { kind: 'grid', mode: 'window', note: 'looking for lines' }),
        idea('How sure is it?', 'It does not just say one number. It says how sure it is about each number from zero to nine. The one it is most sure about is its answer.', bars(['is it a 3?', 'is it an 8?', 'is it a 1?'], [0.3, 0.3, 0.3], [0.2, 0.9, 0.05], 'most sure: 8')),
      ],
      quiz: [
        q('Everyone writes differently', 'Why is reading numbers hard for a machine?', 'Everybody writes them a bit differently', 'It must learn what all sevens have in common.', ['Numbers are too heavy', 'Numbers have no weight.'], ['There are a million different digits to know', 'There are only ten, from 0 to 9.'], ['Numbers change every day', 'A 7 stays a 7. But people write it in many ways.']),
        q('A picture is made of squares', 'The board is 8 squares wide and 8 high. How many squares is that?', '64', '8 times 8 is 64.', ['16', 'That is 8 plus 8.'], ['88', 'Multiply 8 by 8.'], ['80', 'Eight rows of eight make 64.']),
        q('A sliding window', 'What does the small window look for?', 'Lines and corners', 'Numbers are made of lines and corners.', ['Birds', 'There are no birds in these pictures.'], ['Colours of the rainbow', 'The pictures are only light and dark.'], ['Whole numbers at once', 'First it finds small lines and corners. The number comes later.']),
        q('How sure is it?', 'The bar for 5 is the longest. What is its answer?', '5', 'The longest bar shows where it is most sure.', ['0', 'That bar is shorter.'], ['It has no answer', 'It always takes the longest bar.'], ['9', 'The longest bar gives the answer, and that is 5.']),
      ],
    },
  },
  letters: {
    name: 'The next letter', about: 'What comes next?',
    watch: 'It reads a word letter by letter and guesses the next one. Green is the right letter.',
    small: {
      ideas: [
        idea('What comes next?', 'C, A, and then? T! Cat! You can guess the next letter.', show('letters', 'c, a, t')),
        idea('It reads many words', 'The machine reads cat, hat and bat. It sees that T often comes after A.', row(['🐱', '🎩', '🦇'], 'cat, hat, bat')),
        idea('It makes new words', 'Then it can make up funny words. Bim! Lopo! Zat!', row(['🤖', '💬', '😂'], 'funny words')),
      ],
      quiz: [
        q('What comes next?', 'D, O, and then? 🐶', 'G', 'Yes! D, O, G. Dog!', ['X', 'Dox is not our word.'], ['Q', 'Look at the picture again.'], ['D', 'D is the first letter. After D and O comes G.']),
        q('It reads many words', 'Which word sounds like cat?', '🎩 Hat', 'Yes! Cat and hat end the same.', ['🐶 Dog', 'Dog ends with G.'], ['☀️ Sun', 'Sun ends with N.'], ['🐱 Kitten', 'Kitten means nearly the same, but it does not sound like cat.']),
        q('It makes new words', 'Which one is a made-up word?', '😂 Lopo', 'Yes! Nobody uses that word.', ['🐱 Cat', 'Cat is a real word.'], ['☀️ Sun', 'Sun is a real word.'], ['🐶 Dog', 'Dog is a real word. Lopo is made up.']),
      ],
    },
    young: {
      ideas: [
        idea('Guess the next letter', 'Read this. T, I, G, E. You know that an R comes next. You know it because you have read many words. A machine can learn that too.', show('letters', 'which letter is missing?')),
        idea('Words teach themselves', 'Cover the next letter and guess. Then look. The word itself tells you if you were right. So nobody has to write down the answers.', flow(['guess', 'look', 'learn'], 'the word is the teacher')),
        idea('It must remember', 'After an E almost any letter can come. But after T, I, G, E it has to be R. So the machine must remember the whole beginning.', flow(['T', 'I', 'G', 'E', 'R'], 'remember them all')),
        idea('New words', 'It can also make up words. It guesses a first letter, then a second, and so on. The words sound real, but nobody has ever used them.', row(['🤖', '🔤', '✨'], 'brand new words')),
      ],
      quiz: [
        q('Guess the next letter', 'M, A, N, G. Which letter comes next?', 'O', 'It spells mango.', ['K', 'No fruit is called mangk.'], ['Z', 'Try saying the word aloud.'], ['A', 'There is an A already. Mango ends with O.']),
        q('Words teach themselves', 'Who tells the machine the right letter?', 'The word itself', 'The next letter is already there. It only has to look.', ['Nobody ever does', 'It looks at the next letter in the word.'], ['The dictionary fairy', 'There is no fairy here.'], ['The teacher beside it', 'No teacher is needed. The next letter of the word is the answer.']),
        q('It must remember', 'Why must it remember the beginning of the word?', 'It helps to guess what comes next', 'One letter alone tells too little.', ['To write it backwards', 'It reads forwards.'], ['It does not need to', 'Then it would guess much worse.'], ['To make the word longer', 'It is not about length. The beginning helps to guess.']),
        q('New words', 'It made the word "Bramford". What is that?', 'A made-up word that sounds real', 'It learned how words sound and mixed something new.', ['A mistake in the machine', 'Making up words is what we asked for.'], ['A secret code', 'It is only a new word.'], ['A real town it copied', 'It did not copy it. It put the sounds together itself.']),
      ],
    },
  },
  river: {
    name: 'Cross the river', about: 'Wolf, goat and cabbage in a boat.',
    watch: 'The farmer can take one thing in the boat. Watch who may not stay alone together.',
    small: {
      ideas: [
        idea('A little boat', 'A farmer wants to cross the river. The boat is small. Only one friend can come along.', show('river', 'a small boat')),
        idea('Careful!', 'The wolf eats the goat. The goat eats the cabbage. Do not leave them alone!', row(['🐺', '🐐', '🥬'], 'who eats whom?')),
        idea('Try and learn', 'The machine tries many ways. Oops, wrong! At last everybody is across.', row(['🚣', '🔁', '🎉'], 'all are across')),
      ],
      quiz: [
        q('A little boat', 'What do we need to cross the river?', '🚣 A boat', 'Yes! The boat takes us across.', ['🚲 A bicycle', 'A bicycle does not swim.'], ['🛏️ A bed', 'A bed does not swim.'], ['🚗 A car', 'A car cannot cross water. A boat can.']),
        q('Careful!', 'What does the goat want to eat?', '🥬 Cabbage', 'Yes! Goats love green leaves.', ['🐺 The wolf', 'No! The wolf eats the goat.'], ['🚣 The boat', 'A boat is not food.'], ['🌾 The farmer', 'A goat eats plants like cabbage, not people.']),
        q('Try and learn', 'It did not work. What does the machine do?', '🔁 Try again', 'Yes! It tries another way.', ['🏊 Swim away', 'It stays and tries again.'], ['😡 Get angry', 'Machines do not get angry.'], ['🛑 Give up', 'It does not give up. It tries again.']),
      ],
    },
    young: {
      ideas: [
        idea('The puzzle', 'A farmer must bring a wolf, a goat and a cabbage across a river. The boat holds the farmer and one of them.', show('river', 'one at a time')),
        idea('What can go wrong', 'If the farmer is away, the wolf eats the goat, and the goat eats the cabbage. Only the wolf and the cabbage are safe together.', row(['🐺', '🐐', '🥬'], 'mind the goat')),
        idea('Sometimes you go back', 'The trick is to bring the goat back once. That feels wrong, but it is the only way. The machine finds this out by trying.', flow(['over', 'back', 'over', 'back'], 'back is allowed')),
        idea('Few places to remember', 'This puzzle has only ten safe positions. The machine can remember the best move for each of them. So here a good memory is enough.', { kind: 'cards', count: 10, note: 'ten cards to remember' }),
      ],
      quiz: [
        q('The puzzle', 'How many things can the farmer take along?', 'One', 'The boat is small.', ['All three', 'Then it would be no puzzle.'], ['None, ever', 'Then nobody would get across.'], ['Two', 'The boat is small. Only one thing fits beside the farmer.']),
        q('What can go wrong', 'Which two are safe alone?', 'Wolf and cabbage', 'Wolves do not eat cabbage.', ['Wolf and goat', 'The wolf eats the goat.'], ['Goat and cabbage', 'The goat eats the cabbage.'], ['All three together', 'Then the goat is eaten, or the cabbage is.']),
        q('What can go wrong', 'Who goes across first?', 'The goat', 'The wolf and the cabbage can stay alone.', ['The wolf', 'Then the goat eats the cabbage.'], ['The cabbage', 'Then the wolf eats the goat.'], ['The farmer alone', 'Then the three are left together, and that is not safe.']),
        q('Few places to remember', 'Why is a good memory enough here?', 'There are only ten safe positions', 'Ten moves are easy to remember.', ['The river is short and the boat is fast', 'The length of the river does not matter.'], ['The goat helps', 'The goat only wants the cabbage.'], ['The boat is fast', 'Speed does not matter. There is just little to remember.']),
      ],
    },
  },
  line: {
    name: 'Guess the price', about: 'Bigger house, higher price.',
    watch: 'Every dot is a house. The line is what the machine guesses. The red lines show how far off it is.',
    young: {
      ideas: [
        idea('Big and small houses', 'A small house costs less and a big house costs more. If you know how big a house is, you can guess its price.', show('line', 'bigger costs more')),
        idea('A line through the dots', 'Every dot is a house. The machine draws a straight line close to all the dots. The line shows its guess for any size.', { kind: 'dots', dots: [[-0.8, -0.6], [-0.4, -0.2], [0, 0], [0.4, 0.3], [0.8, 0.65]], line: [[-0.3, -0.8], [0.8, 0.05]], note: 'the line finds its place' }),
        idea('How far off?', 'A house costs ten coins. The machine says seven. That is three coins too few, and this gap is the mistake. The machine moves the line so that the gaps get smaller.', bars(['at the start', 'later', 'at the end'], [1, 1, 1], [1, 0.4, 0.1], 'the gaps shrink')),
        idea('Small steps', 'It moves the line only a little each time. With giant steps it would jump too far, again and again.', row(['🐜', '👣', '🎯'], 'small steps get there')),
      ],
      quiz: [
        q('Big and small houses', 'Which house costs the most?', 'The biggest one', 'More room costs more money.', ['The smallest one', 'It has the least room.'], ['They all cost the same', 'Bigger houses cost more.'], ['The one with a red door', 'The colour of the door does not matter. Size does.']),
        q('A line through the dots', 'What does the line show?', 'The guess for each size', 'Go up from the size to the line and read the price.', ['The road to the house', 'It is a line in a picture, not a road.'], ['The colour of the roof', 'It only shows prices.'], ['How many houses there are', 'It does not count houses. It shows a guess for each size.']),
        q('How far off?', 'The gaps are getting smaller. Is that good?', 'Yes, the guesses are getting better', 'A small gap is a small mistake.', ['No, the houses are shrinking', 'The houses stay the same.'], ['It does not matter', 'The gaps show how wrong it is.'], ['No, the line is getting lost', 'The line is finding its place. Small gaps are good.']),
        q('Small steps', 'Why does it take small steps?', 'So that it does not jump too far', 'A giant step can land even further away.', ['It is tired', 'Machines do not get tired.'], ['To waste time', 'Small steps get it there safely.'], ['Big steps are not allowed', 'They are allowed, but they can jump past the best place.']),
      ],
    },
  },
  nextword: {
    name: 'The next word', about: 'How a chatbot writes.',
    watch: 'The bars show which words it thinks come next. Green is the word that really follows.',
    young: {
      ideas: [
        idea('Guess the next word', 'Twinkle twinkle little. You know the next word! A chatbot works in the same way. It guesses the next word.', flow(['twinkle', 'twinkle', 'little', 'star'], 'star!')),
        idea('Word after word', 'It adds the word it guessed, and then it guesses again. One word after another becomes a whole sentence.', flow(['the', 'cat', 'drinks', 'milk'], 'one word at a time')),
        idea('Safe or silly', 'It can take the word it is most sure of. That is safe, but a bit boring. Or it can dare to take another one. That is fun, and sometimes nonsense.', show('nextword', 'cold is safe, hot is silly')),
        idea('It can be wrong', 'It always says some word, even when it does not know. So it may tell you something that is not true, and sound very sure. Always check important things.', row(['🤖', '💬', '🤔', '🔍'], 'check it')),
      ],
      quiz: [
        q('Guess the next word', 'What does a chatbot guess?', 'The next word', 'Then the next, and the next.', ['Your birthday', 'It does not know that.'], ['The weather tomorrow', 'It only guesses words.'], ['Your name', 'It does not know that. It guesses the next word.']),
        q('Word after word', 'How does it write a sentence?', 'One word after another', 'It never plans the whole sentence first.', ['All words at once', 'It guesses one word at a time.'], ['From the end to the beginning', 'It starts at the beginning, like you.'], ['One letter of each word', 'It writes whole pieces of words, one after another.']),
        q('Safe or silly', 'You want a funny, wild story. What do you choose?', 'Let it dare more', 'Then it takes surprising words.', ['Always the safest word', 'That makes boring stories.'], ['Turn it off', 'Then there is no story.'], ['Make it write less', 'Less text is not wilder. Let it dare more.']),
        q('It can be wrong', 'A chatbot tells you something strange. What do you do?', 'Check it in a book or ask a grown-up', 'It can be wrong and still sound sure.', ['Believe it, it is a computer', 'Computers can be wrong too.'], ['Tell everybody at once', 'First find out if it is true.'], ['Ask the chatbot again and again', 'It may say the same wrong thing. Check somewhere else.']),
      ],
    },
  },
  tokens: {
    name: 'Word pieces', about: 'It reads in little pieces.',
    watch: 'Every colour is one piece. Letters that often stand together are glued into one.',
    young: {
      ideas: [
        idea('Not letters, not words', 'You read letters and words. A chatbot reads pieces. A piece can be a whole word, or just a part of one.', show('tokens', 'un, break, able')),
        idea('Like building bricks', 'With a few kinds of bricks you can build any house. With word pieces you can build any word, even a brand new one.', row(['🧱', '🧱', '🏠'], 'pieces make words')),
        idea('Glue the best friends', 'T and H often stand together. So they get glued into one piece. Then we look for the next two friends, and glue them too.', flow(['t', 'h', 'th', 'the'], 'glue, glue, glue')),
        idea('Why it cannot count letters', 'For the chatbot, strawberry is only two or three pieces. It does not see the letters inside. That is why it can get the number of letters wrong.', row(['🍓', '🧩', '🧩', '🤷'], 'pieces, not letters')),
      ],
      quiz: [
        q('Not letters, not words', 'What does a chatbot read?', 'Pieces of words', 'Some pieces are whole words, others only parts.', ['Only pictures', 'We are talking about text.'], ['Whole books at a glance', 'It reads piece by piece.'], ['Only numbers you type', 'It reads all text, cut into pieces of words.']),
        q('Like building bricks', 'A new word appears. Can it be read?', 'Yes, it is built from pieces', 'Small pieces can make any word.', ['No, never', 'Pieces work for new words too.'], ['Only on Mondays', 'The day does not matter.'], ['Yes, but only short words', 'Long words work too. They are built from pieces.']),
        q('Glue the best friends', 'Which letters get glued first?', 'Two that often stand together', 'It counts and takes the pair it sees most.', ['Two that look alike', 'Looks do not count here.'], ['The first two of the alphabet', 'It counts pairs in real text.'], ['Two that are rare', 'It glues what is seen often, not what is rare.']),
        q('Why it cannot count letters', 'Why does it get the number of letters wrong?', 'It sees pieces, not letters', 'The letters are hidden inside the pieces.', ['It cannot count at all', 'Counting is not the trouble here.'], ['It is being silly', 'It really does not see them.'], ['The word is too short', 'Short or long is not the reason. It sees pieces.']),
      ],
    },
  },
  boundary: {
    name: 'Blue or orange?', about: 'Draw a border between two teams.',
    watch: 'The machine colours the ground. Blue dots should stand on blue and orange dots on orange.',
    young: {
      ideas: [
        idea('Two teams', 'Blue dots and orange dots stand on a field. The machine should draw a border, so that each team has its own side.', show('boundary', 'two teams')),
        idea('A straight border', 'Sometimes one straight line is enough. Blue on this side, orange on that side. Easy!', { kind: 'dots', dots: [[-0.7, 0.5, 0], [-0.6, -0.4, 0], [-0.3, 0.1, 0], [0.4, 0.3, 1], [0.6, -0.5, 1], [0.8, 0.2, 1]], line: [[0.2, 0.2], [6, 0]], note: 'one line will do' }),
        idea('When a line is not enough', 'Now put blue in two corners and orange in the other two. Try it with one straight line. It cannot be done!', { kind: 'dots', dots: [[-0.6, 0.6, 0], [-0.4, 0.4, 0], [0.5, -0.5, 0], [0.6, 0.6, 1], [0.4, 0.4, 1], [-0.5, -0.5, 1]], note: 'two corners each' }),
        idea('Helpers bend the border', 'So the machine gets helpers. Each helper draws one line. Together their lines make a border with corners and curves.', show('networks', 'helpers in the middle')),
      ],
      quiz: [
        q('Two teams', 'What should the machine draw?', 'A border between the teams', 'Each team gets its own side.', ['A picture of a cat', 'It draws a border here.'], ['A circle around every dot', 'It wants one border for the teams.'], ['A line under every dot', 'It needs one border between the teams.']),
        q('A straight border', 'All blue dots are left, all orange dots are right. What is enough?', 'One straight line', 'A line down the middle keeps them apart.', ['Ten circles', 'Much too much work.'], ['No line at all', 'Then there are no sides.'], ['A zigzag with many corners', 'That is more than needed. One straight line does it.']),
        q('When a line is not enough', 'Each team stands in two opposite corners. How well does one line work?', 'It does not work', 'Wherever you draw it, some dots stand on the wrong side.', ['It works perfectly', 'Try it on paper. It cannot be done.'], ['It works for blue and orange', 'No straight line can do that.'], ['It works if the line is long', 'Long or short, one straight line cannot split them.']),
        q('Helpers bend the border', 'What do the helpers do?', 'Each one draws a line', 'Many lines together make a bent border.', ['They bring tea', 'These helpers only do sums.'], ['They remove dots', 'All dots stay.'], ['They colour the dots', 'The dots keep their colour. Each helper draws a line.']),
      ],
    },
  },
  meanings: {
    name: 'A map of words', about: 'Cat stands near dog.',
    watch: 'Each word has a place on the map. Words that are alike move close together.',
    young: {
      ideas: [
        idea('Words on a map', 'Think of a map with words on it. Cat stands near dog. Bus stands near car. Words that are alike live close together.', show('meanings', 'alike lives nearby')),
        idea('Friends of a word', 'How does the machine know? It looks at the friends of a word. Cat and dog both stand near words like feed, sleep and pet.', { kind: 'words', words: ['feed', 'the', 'cat'], weights: [1, 0, 0.8], note: 'words that go together' }),
        idea('Moving closer', 'Each time two words have the same friends, they move a little closer. After many sentences the map is ready.', flow(['read', 'move', 'read', 'move'], 'a little each time')),
        idea('It learns from us', 'The machine learns from what people write. If people write something unfair, it learns that too. So people must check what it has learned.', row(['📚', '🤖', '🔍', '🙂'], 'we have to check')),
      ],
      quiz: [
        q('Words on a map', 'Which word stands near apple?', 'Banana', 'Both are fruit.', ['Train', 'A train is something quite different.'], ['Monday', 'That is a day.'], ['Chair', 'A chair is not a fruit. Banana is.']),
        q('Friends of a word', 'How does it find words that are alike?', 'They have the same friends', 'They stand beside the same words in sentences.', ['They have the same first letter', 'Cat and car do, but they are not alike.'], ['They are equally long', 'Cat and bus are equally long, but not alike.'], ['They sound the same', 'Sound is not it. Words that are alike keep the same company.']),
        q('Moving closer', 'What happens to cat and dog on the map?', 'They move closer together', 'They are used in the same kind of sentence.', ['They run away', 'These are only words on a map.'], ['Nothing', 'The map changes while it reads.'], ['They swap places', 'They do not swap. They come closer.']),
        q('It learns from us', 'Why must people check it?', 'It can learn unfair things from us', 'It copies what people write, good or bad.', ['It is lazy', 'It reads everything it gets.'], ['It cannot read, so it does not know what it says', 'It can, and it learns from it.'], ['It is too slow', 'Slow is not the worry. It can copy unfair things.']),
      ],
    },
  },
  gan: {
    name: 'The faker and the detective', about: 'One makes fakes, one finds them.',
    watch: 'Blue dots are real. Orange dots are fakes. Watch the orange dots move to where the blue ones are.',
    young: {
      ideas: [
        idea('A game for two', 'One machine makes fakes. We call it the faker. Another machine tries to catch the fakes. We call it the detective.', show('gan', 'real or fake?')),
        idea('Both get better', 'When the detective catches a fake, the faker learns to make a better one. Then the detective has to look closer. So both get better.', flow(['fake', 'caught', 'better', 'caught'], 'round after round')),
        idea('Always the same trick', 'Sometimes the faker finds one trick that works, and uses it all the time. Then all its fakes look the same.', row(['🎭', '🎭', '🎭'], 'the same again')),
        idea('Not every picture is real', 'Machines like this can make photos of people who do not exist. So when you see a picture, ask yourself if it is real.', row(['🖼️', '🤔', '🔍'], 'real or made?')),
      ],
      quiz: [
        q('A game for two', 'What does the detective do?', 'It looks for fakes', 'It says real or fake.', ['It makes fakes', 'That is the faker.'], ['It sleeps', 'It works hard in every round.'], ['It paints pictures', 'The faker paints. The detective checks.']),
        q('Both get better', 'Why does the faker get better?', 'The detective keeps catching it', 'It learns from every fake that was caught.', ['It gets more paint', 'It learns. It does not need paint.'], ['It does not get better', 'It does, round after round.'], ['It copies real pictures', 'It never sees the real ones. It learns from being caught.']),
        q('Always the same trick', 'All the fakes look the same. What happened?', 'The faker found one trick and repeats it', 'It should learn to make different ones.', ['The detective is blind', 'The detective can still see.'], ['The colours ran out', 'There are always enough colours.'], ['The faker stopped and shows its last picture', 'It still works. It just repeats one trick.']),
        q('Not every picture is real', 'You see an amazing photo online. What do you ask?', 'Is it real?', 'A machine can make photos of things that never happened.', ['How heavy is it?', 'A photo online has no weight.'], ['Nothing, photos are always real', 'Today many are not.'], ['How old is the camera?', 'The camera does not matter. Ask if the photo is real.']),
      ],
    },
  },
  tree: {
    name: 'The question game', about: 'A machine finds the answer by asking questions.',
    watch: 'The machine asks one question at a time. Each question cuts the field in two. In the end, blue is with blue and orange is with orange.',
    young: {
      ideas: [
        idea('Guess my animal', 'I think of an animal. You ask me questions. Does it fly? Is it big? After a few answers you know it. A machine can play this game too.', row(['🐦', '❓', '🐘', '❓'], 'a few questions')),
        idea('Yes or no', 'Each question has only two answers, yes or no. If yes, you go one way. If no, you go the other way. At the end of the way stands the answer.', flow(['does it fly?', 'yes', 'a bird!'], 'follow the way')),
        idea('The best question first', 'A good first question parts the animals into two big groups. A question about one parrot called Coco is a bad one. The machine tries all questions and takes the best one first.', row(['🥇', '❓', '🥉', '❓'], 'the best one first')),
        idea('Many trees vote', 'One machine can be wrong. So we ask many of them. Each one says what it thinks, and most votes win. We call that a forest.', row(['🌳', '🌳', '🌳', '🗳️'], 'a forest votes')),
      ],
      quiz: [
        q('Guess my animal', 'How does the machine find the answer?', 'It asks one question after the other', 'Yes! Just like in the game.', ['It looks into a book about animals', 'It asks questions.'], ['It takes the first animal it can think of', 'Then it would be wrong most times.'], ['It asks its mother', 'A machine has no mother.']),
        q('Yes or no', 'Does it fly? The answer is no. What do you do?', 'I go the way for no', 'Yes! And there the next question waits.', ['I stop playing', 'The game goes on.'], ['I go the way for yes', 'That is the other way.'], ['I ask the same question again and again', 'The answer will not change.']),
        q('The best question first', 'Which is a good first question?', 'Does it live in the water?', 'Yes! It parts the animals into two large groups.', ['Is it the fish that lives in my own blue bowl?', 'That is only one single fish.'], ['Do you like pizza?', 'That says nothing about the animal.'], ['What time is it?', 'You can only ask about the animal.']),
        q('Many trees vote', 'Five trees say cat and two say dog. What is the answer?', 'Cat', 'Yes! Cat has more votes.', ['Dog', 'Dog has only two votes.'], ['Half a cat and half a dog', 'There is no such animal.'], ['Seven', 'That is the number of trees.']),
      ],
    },
  },
  diffusion: {
    name: 'A picture out of snow', about: 'A machine wipes the snow away, and a shape comes out.',
    watch: 'Blue dots are real. Orange dots begin all over the place, like snow. Watch them make the same shape.',
    young: {
      ideas: [
        idea('A photo in the snow', 'Put a little snow on a photo. Then more and more. In the end you see only snow. That is easy to do. But who can take the snow away again?', row(['🖼️', '❄️', '❄️', '❓'], 'the photo is gone')),
        idea('The machine finds the snow', 'We show the machine many photos with snow on them. It learns to tell what is snow and what is photo. We put the snow there, so we know the right answer.', row(['❄️', '🔍', '🖼️'], 'what is snow?')),
        idea('Now only snow', 'Now we play a trick. We give the machine only snow, with no photo under it. It wipes and wipes. And a new picture comes out that nobody has seen before.', row(['❄️', '🧹', '✨', '🖼️'], 'a brand new picture')),
        idea('Step by step', 'The machine wipes only a little each time. If it wiped all at once, it would only make a grey blur. Many small steps make a clear picture.', flow(['snow', 'blur', 'shape', 'picture'], 'a little each time')),
      ],
      quiz: [
        q('A photo in the snow', 'You put more and more snow on a photo. What do you see in the end?', 'Only snow', 'Yes! The photo is hidden.', ['Two photos', 'Snow does not make more photos.'], ['The photo, but much bigger', 'It is still as big. You just cannot see it.'], ['A snowman', 'That would be nice. But it is only snow.']),
        q('The machine finds the snow', 'What does the machine learn?', 'What is snow and what is photo', 'Then it can wipe the snow away.', ['How to build a snowman', 'It has no hands.'], ['How cold it is', 'It is not real snow.'], ['The names of all the people in the photos', 'It only looks for the snow.']),
        q('Now only snow', 'The machine gets only snow. What comes out after much wiping?', 'A new picture', 'Yes! Nobody has seen it before.', ['Water', 'This snow does not melt.'], ['The same snow as before, because there is nothing to find', 'It finds a new picture in it.'], ['An old photo of you', 'It does not know you.']),
        q('Step by step', 'Why does it wipe only a little each time?', 'Small steps make a clear picture', 'All at once would only make a blur.', ['It is lazy and likes to rest', 'A machine does not get tired.'], ['The cloth is too small', 'There is no real cloth.'], ['It is afraid of the snow', 'A machine is not afraid.']),
      ],
    },
  },
  squeeze: {
    name: 'Squeeze and draw again', about: 'Make a picture tiny, then big again.',
    watch: 'Left is the real picture. Right is what the machine draws again from only a few numbers.',
    young: {
      ideas: [
        idea('A tiny gap', 'The machine sees a picture. It has to squeeze it through a tiny gap, and then draw it again on the other side.', show('squeeze', 'through the gap')),
        idea('Only what matters', 'Only a few numbers fit through the gap. So it must choose what matters most. Is it round? Is it straight?', flow(['picture', 'few numbers', 'picture'], 'keep the best')),
        idea('The picture is the answer', 'Nobody has to help. The machine puts its drawing beside the real picture and sees how well it did.', row(['🖼️', '👀', '🖼️'], 'compare the two')),
        idea('New pictures', 'If you give it new numbers, it draws a picture that nobody has ever drawn before.', row(['🔢', '✨', '🖼️'], 'something new')),
      ],
      quiz: [
        q('A tiny gap', 'What does the machine have to do?', 'Draw the picture again after the gap', 'All it has are the few numbers that fitted through.', ['Eat the picture', 'Pictures are not food.'], ['Throw the picture away', 'It has to draw it again.'], ['Make the picture bigger than it was before', 'It should draw the same picture again, not a bigger one.']),
        q('Only what matters', 'Why must it choose?', 'Only a few numbers fit through', 'So it keeps the most important things.', ['It likes choosing', 'It has to. There is little room.'], ['The picture is empty', 'It is full of little squares.'], ['It forgets the rest', 'It does not forget by chance. Only a few numbers fit.']),
        q('The picture is the answer', 'How does it know if the drawing is good?', 'It compares it with the real picture', 'The closer, the better.', ['It asks a friend', 'It needs nobody for that.'], ['It never knows', 'It can look at the real picture.'], ['It counts the colours and looks for the most', 'Counting is not enough. It compares with the real picture.']),
        q('New pictures', 'You give it new numbers. What do you get?', 'A new picture', 'It draws something nobody drew before.', ['A sandwich', 'It can only draw.'], ['The same picture as always', 'New numbers make a new picture.'], ['No picture at all', 'New numbers give a new picture.']),
      ],
    },
  },
  rag: {
    name: 'Look it up!', about: 'First look, then answer.',
    watch: 'You see a question, the notes it found, and two answers. One without looking, one after looking.',
    young: {
      ideas: [
        idea('With a book it is easier', 'If you do not know something, you can look it up. A chatbot can do that too. Then it does not have to make things up.', show('rag', 'look it up')),
        idea('Find the right note', 'It has a box full of notes. First it looks for the notes that fit the question best.', { kind: 'cards', count: 12, note: 'which note fits?' }),
        idea('Read, then answer', 'Then it reads those notes and answers. It can even show you which note it used, so you can check.', flow(['question', 'find', 'read', 'answer'], 'look first')),
        idea('I do not know', 'What if no note fits? Then the best answer is, I do not know. That is honest, and much better than making something up.', row(['🔍', '🤷', '👍'], 'it is fine not to know')),
      ],
      quiz: [
        q('With a book it is easier', 'Why does looking things up help?', 'It does not have to make things up', 'The right answer stands in the notes.', ['Books are heavy', 'That does not help with answers.'], ['It does not help', 'It helps a lot.'], ['It makes the answer longer', 'Long is not better. True is better.']),
        q('Find the right note', 'Which notes does it take?', 'The ones that fit the question', 'A note about cows does not help with trains.', ['The prettiest ones', 'Looks do not matter.'], ['All of them', 'That would take far too long.'], ['The first ones it sees', 'It does not take the first ones. It takes those that fit.']),
        q('Read, then answer', 'What can you do when it shows you its note?', 'Check if the answer is right', 'You can read it for yourself.', ['Draw on it', 'Better to read it!'], ['Nothing', 'You can check the answer.'], ['Throw the note away', 'Keep it. With the note you can check the answer.']),
        q('I do not know', 'No note fits. What should it say?', 'I do not know', 'That is honest.', ['Something it made up', 'That would trick you.'], ['Nothing at all, for ever', 'It should tell you that it does not know.'], ['The same answer as last time', 'An old answer does not fit a new question. It should say it does not know.']),
      ],
    },
  },
  agent: {
    name: 'The helper with tools', about: 'It gets a job and does it.',
    watch: 'At the top is its job. Each line is one step. It thinks, uses a tool, and looks at what came back.',
    young: {
      ideas: [
        idea('A helper that does things', 'A chatbot talks. An agent does things. You give it a job, and it finds the steps by itself.', show('agent', 'a helper with tools')),
        idea('Think, do, look', 'What do I still need? It thinks. Then it does one thing. Then it looks at what happened. And then it thinks again.', flow(['think', 'do', 'look', 'think'], 'round and round')),
        idea('Tools', 'For sums it takes a calculator. For prices it takes the price list. A good helper knows which tool to use.', row(['🧮', '📋', '🔍'], 'the right tool')),
        idea('Check the work', 'If one step is wrong, all the steps after it are wrong too. So a person should check, above all when it is about something important.', row(['✅', '❌', '❌', '🧑‍🏫'], 'one slip, many mistakes')),
      ],
      quiz: [
        q('A helper that does things', 'What can an agent do that a plain chatbot cannot?', 'Do a job step by step', 'It uses tools and does not only talk.', ['Dance', 'It has no legs.'], ['Taste food', 'It has no tongue.'], ['Talk louder', 'Loud is not it. It can do a job in steps.']),
        q('Think, do, look', 'What does it do after each step?', 'It looks at what happened', 'Then it knows what to do next.', ['It goes home', 'It stays until the job is done.'], ['It forgets the job', 'It keeps the job in mind.'], ['It starts again from the beginning', 'It does not start again. It looks, then takes the next step.']),
        q('Tools', 'It must add 37 and 58. Which tool helps?', 'The calculator', 'It is made for sums.', ['The price list', 'That only has prices.'], ['A hammer', 'That is for nails.'], ['The search for notes', 'Notes are for facts. Sums need the calculator.']),
        q('Check the work', 'Why should a person check?', 'One wrong step spoils all that follow', 'It is better to find it early.', ['The agent likes it when somebody visits', 'Visitors do not help here.'], ['It is never wrong', 'It can be wrong.'], ['The agent is slow', 'Slow is not the reason. One wrong step spoils the rest.']),
      ],
    },
  },
  attention: {
    name: 'Where to look', about: 'Look at the words that matter.',
    watch: 'A strong colour means that it looks there a lot. The frame shows where the right answer is.',
    young: {
      ideas: [
        idea('You look at what matters', 'Ann has three apples. Ben has seven. How many has Ben? You look back at Ben, and not at Ann. That is attention.', { kind: 'words', words: ['Ann', '3', 'Ben', '7'], weights: [0.05, 0.05, 0.8, 1], note: 'look at Ben' }),
        idea('Question and label', 'It is like a shelf with boxes. Each box has a label. You read your question, and you open the box with the label that fits.', row(['❓', '🏷️', '📦'], 'find the label')),
        idea('Share your look', 'It can look at many words at once, a lot at one and a little at others. All the parts together make one whole.', show('attention', 'a lot here, a little there')),
        idea('Chatbots do it all the time', 'For every new word, a chatbot looks back at all the words before and picks what matters. That is why it can follow a long story.', flow(['look', 'word', 'look', 'word'], 'for every word')),
      ],
      quiz: [
        q('You look at what matters', 'Tom is 9. Mia is 6. How old is Mia? Where do you look?', 'At Mia', 'Her age stands right beside her name.', ['At Tom', 'That is the age of Tom.'], ['At the ceiling', 'The answer is in the text.'], ['At both the same', 'The question is about Mia. Look at Mia.']),
        q('Question and label', 'What helps you find the right box quickly?', 'The label', 'You look for the label that fits your question.', ['The smell', 'The labels tell you what is inside.'], ['Opening all of them', 'That takes far too long.'], ['The biggest box', 'Big does not help. The label says what is inside.']),
        q('Share your look', 'It looks half at one word and a quarter at another. How much is left for the rest?', 'A quarter', 'A half and a quarter and a quarter make one whole.', ['A half', 'A half and a half would already be one whole.'], ['Nothing', 'A quarter is still left.'], ['Three quarters', 'A half and a quarter are used. One quarter is left.']),
        q('Chatbots do it all the time', 'When does a chatbot look back?', 'For every new word', 'It picks again each time what matters.', ['Only at the end', 'It does so all the time.'], ['Never', 'Without looking back it would lose the story.'], ['Only for long words', 'It looks back for every new word, long or short.']),
      ],
    },
  },
};

for (const lesson of require('../more').MORE) if (lesson.easy) EASY[lesson.course.key] = lesson.easy;

module.exports = { EASY, show, row, flow, bars, idea };
