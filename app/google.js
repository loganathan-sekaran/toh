// Signing in with Google on a phone, for the backup in Google Drive. The app asks for one permission
// only: its own hidden folder in the Drive. See core/drive.js for what is done with it.
import { GoogleSignin, isSuccessResponse } from '@react-native-google-signin/google-signin';

// The "Web application" client of the app's Google Cloud project. It is not a secret: it names the
// app to Google. The Android client, with the package name and signing key, lives in the console.
const WEB_CLIENT_ID = '336992809390-d7glk96v893elqfoe2vk4tsnnaghvus6.apps.googleusercontent.com';
const SCOPE = 'https://www.googleapis.com/auth/drive.appdata';

export const canSignIn = true;
let ready = false;
const prepare = () => { if (!ready) { GoogleSignin.configure({ webClientId: WEB_CLIENT_ID, scopes: [SCOPE] }); ready = true; } };
const who = (data) => ({ email: data.user.email, name: data.user.name || data.user.email });

// Asks the learner to choose an account. Returns { email, name }, or null when they turned back.
export async function signIn() {
  prepare();
  await GoogleSignin.hasPlayServices({ showPlayServicesUpdateDialog: true });
  const answer = await GoogleSignin.signIn();
  return isSuccessResponse(answer) ? who(answer.data) : null;
}
// The account that is still signed in from before, without asking: { email, name } or null.
export async function signedIn() {
  prepare();
  try { const answer = await GoogleSignin.signInSilently(); return answer.type === 'success' ? who(answer.data) : null; } catch (e) { return null; }
}
export async function signOut() { prepare(); try { await GoogleSignin.signOut(); } catch (e) { /* already out */ } }
// A fresh access token for Drive. It lasts about an hour, so one is fetched for each piece of work.
export async function token() { prepare(); return (await GoogleSignin.getTokens()).accessToken; }
