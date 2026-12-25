# Watch it learn (React Native app)

A small network learns Tower of Hanoi on the phone, from 1 disc up to 8, and you watch
every attempt. One codebase for Android, iOS and the web, built with Expo.

## Run it

```bash
cd app
npm install
npx expo start        # then scan the QR code with the Expo Go app on your phone
npm run web           # or open it in a browser
npm test              # checks the rules, the maths and that learning works
npm run page          # builds a self-contained web page in dist/page/
```

Only the web build has been run and tested so far. The Android and iOS builds use the
same code and only standard Expo modules, but have not been run on a device yet.

## Files

- `core/hanoi.js`: the puzzle. The only file that knows the rules.
- `core/learner.js`: the reinforcement learner (Q-learning notebook plus a small network).
  Plain JavaScript, no dependencies, about 300 lines.
- `useTrainer.js`: plays the learner's attempts back one move at a time.
- `App.js`: the screen.

See `../docs/LEARNING_APP_PLAN.md` for where this is going.
