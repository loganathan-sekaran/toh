// A web page has no Google sign-in here: the backup file can be saved and restored by hand.
export const canSignIn = false;
export const signIn = async () => null;
export const signedIn = async () => null;
export const signOut = async () => {};
export const token = async () => { throw new Error('No sign-in on a web page.'); };
