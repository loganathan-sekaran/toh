// The two versions of the app. The testing version has a testing mode in Settings, which opens everything.
// The version for learners has none. Which one it is, is said when the app is built, and a build that says
// nothing is the testing version, as long as the app is being tried out: EXPO_PUBLIC_EDITION=learner makes
// the other one (see README.md).
const isTesting = () => process.env.EXPO_PUBLIC_EDITION !== 'learner';
// Whether everything is open just now. In the version for learners never, also when a testing version that
// was installed before it, or a backup, has the testing mode switched on.
const testingOn = (settings) => isTesting() && !!(settings && settings.testing);

module.exports = { isTesting, testingOn };
