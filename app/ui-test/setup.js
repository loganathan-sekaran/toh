// Stand-ins for what only a phone has: its voice, its sounds, its storage, its screen.
const said = [], pending = [];
global.voice = {
  said, // every text handed to the voice: { text, at, stopped }
  // finishes what is being said, as the phone would: calls its events and goes on with the next
  finish() { const u = pending.shift(); if (!u) return false; if (u.options.onStart) u.options.onStart(); if (u.options.onDone) u.options.onDone(); return true; },
  start() { const u = pending[0]; if (u && u.options.onStart) u.options.onStart(); },
  word(charIndex) { const u = pending[0]; if (u && u.options.onBoundary) u.options.onBoundary({ charIndex }); },
  waiting: () => pending.map((u) => u.text),
  reset() { said.length = 0; pending.length = 0; },
};
jest.mock('expo-speech', () => ({
  speak: (text, options = {}) => { global.voice.said.push(text); global.voice._pending.push({ text, options }); },
  stop: () => { if (global.voice._pending.length) global.voice.said.push('(stopped)'); global.voice._pending.length = 0; },
  getAvailableVoicesAsync: async () => [{ identifier: 'en-gb-x', name: 'English one', language: 'en-GB', quality: 'Enhanced' }, { identifier: 'en-in-x', name: 'English two', language: 'en-IN', quality: 'Default' }],
}));
global.voice._pending = pending;
jest.mock('expo-audio', () => ({ createAudioPlayer: () => ({ play: jest.fn(), seekTo: jest.fn(async () => {}), volume: 1, currentTime: 0 }), setAudioModeAsync: jest.fn(async () => {}) }));
jest.mock('expo-keep-awake', () => ({ activateKeepAwakeAsync: jest.fn(async () => {}), deactivateKeepAwake: jest.fn() }));
jest.mock('expo-screen-orientation', () => ({ OrientationLock: { LANDSCAPE: 5, PORTRAIT_UP: 3 }, lockAsync: jest.fn(async () => {}), unlockAsync: jest.fn(async () => {}) }));
jest.mock('expo-navigation-bar', () => ({ NavigationBar: () => null }));
jest.mock('expo-splash-screen', () => ({ preventAutoHideAsync: jest.fn(async () => {}), hideAsync: jest.fn(async () => {}), setOptions: jest.fn() }));
jest.mock('expo-notifications', () => ({ getPermissionsAsync: jest.fn(async () => ({ granted: false, canAskAgain: true })), requestPermissionsAsync: jest.fn(async () => ({ granted: true })), cancelAllScheduledNotificationsAsync: jest.fn(async () => {}), scheduleNotificationAsync: jest.fn(async () => 'id'), setNotificationChannelAsync: jest.fn(async () => {}), setNotificationHandler: jest.fn(), AndroidImportance: { DEFAULT: 3 }, SchedulableTriggerInputTypes: { DATE: 'date' } }));
// Google: `global.google.account` is who signs in (null: the learner turns back), `signedIn` who still is from before
global.google = { account: { email: 'asha@example.com', name: 'Asha' }, signedIn: null, token: 'good', calls: [] };
jest.mock('@react-native-google-signin/google-signin', () => ({
  isSuccessResponse: (r) => r.type === 'success',
  GoogleSignin: {
    configure: (options) => { global.google.configured = options; }, hasPlayServices: async () => true,
    signIn: async () => { global.google.calls.push('signIn'); if (!global.google.account) return { type: 'cancelled', data: null }; global.google.signedIn = global.google.account; return { type: 'success', data: { user: global.google.account } }; },
    signInSilently: async () => (global.google.signedIn ? { type: 'success', data: { user: global.google.signedIn } } : { type: 'noSavedCredentialFound', data: null }),
    signOut: async () => { global.google.calls.push('signOut'); global.google.signedIn = null; return null; },
    getTokens: async () => ({ accessToken: global.google.token, idToken: 'id' }),
  },
}));
// a backup that is saved lands in `global.files.saved`, and `global.files.pick` is what the file picker gives back
global.files = { saved: [], pick: null };
jest.mock('expo-file-system/legacy', () => ({ cacheDirectory: 'file:///cache/', writeAsStringAsync: async (uri, text) => { global.files[uri] = text; }, readAsStringAsync: async (uri) => global.files[uri] }));
jest.mock('expo-sharing', () => ({ isAvailableAsync: async () => true, shareAsync: async (uri) => { global.files.saved.push(uri); } }));
jest.mock('expo-document-picker', () => ({ getDocumentAsync: async () => (global.files.pick ? { canceled: false, assets: [{ uri: global.files.pick }] } : { canceled: true }) }));
jest.mock('expo-image-picker', () => ({ launchImageLibraryAsync: jest.fn(async () => ({ canceled: true })) }));
jest.mock('expo-image-manipulator', () => ({ ImageManipulator: { manipulate: jest.fn() }, SaveFormat: { JPEG: 'jpeg' } }));
jest.mock('@react-native-async-storage/async-storage', () => {
  const kept = {};
  return { __esModule: true, default: { kept, getItem: async (k) => (k in kept ? kept[k] : null), setItem: async (k, v) => { kept[k] = v; }, removeItem: async (k) => { delete kept[k]; }, multiRemove: async (ks) => { ks.forEach((k) => delete kept[k]); } } };
});
jest.mock('react-native-safe-area-context', () => { const React = require('react'); const zero = { top: 0, bottom: 0, left: 0, right: 0 }; return { SafeAreaProvider: ({ children }) => children, SafeAreaView: ({ children }) => children, useSafeAreaInsets: () => zero, initialWindowMetrics: { insets: zero, frame: { x: 0, y: 0, width: 390, height: 800 } } }; });
