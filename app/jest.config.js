// Tests of the screens, with the real components and stand-ins for the phone (see ui-test/setup.js).
// The logic in core/ has its own tests, run by `npm test` with node alone.
module.exports = {
  preset: 'jest-expo',
  testMatch: ['<rootDir>/ui-test/**/*.test.js'],
  setupFilesAfterEnv: ['<rootDir>/ui-test/setup.js'],
  collectCoverageFrom: ['*.js', 'lessons/pictures.js', '!jest.config.js', '!index.js', '!models.js', '!films.js'],
  coverageReporters: ['text-summary', 'lcovonly'],
  // every screen has to stay tested: the run fails below this
  coverageThreshold: { global: { lines: 85, statements: 80 } },
  forceExit: true,
};
