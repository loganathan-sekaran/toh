# The web pages of Easy Learn AI

Google shows the sign-in screen to everybody only when the app has a home page and a privacy policy.
These are the two pages, for Firebase Hosting, set up in the same way as the Trip Planner's.

- `hosting/index.html`: the home page.
- `hosting/terms.html`: the terms of use.
- `hosting/privacy.html`: the privacy policy. It says what the app keeps on the device, and what the
  backup in Google Drive does.

## Deploying

1. In the [Firebase console](https://console.firebase.google.com) choose **Add project** and pick the
   Google Cloud project that holds the app's OAuth clients, so that Firebase is added to that project
   and no second one is made. Then open **Build, Hosting** and press **Get started** (the steps it
   shows can be skipped, they are done here).
2. Copy `.firebaserc.example` to `.firebaserc` and put the project id in it. `.firebaserc` is not
   committed.
3. Replace `{{SUPPORT_EMAIL}}` in `hosting/privacy.html` and `hosting/terms.html` with the address users should write to.
   The deploy refuses to run while the placeholder is there. Deploy from the edited page, but do not
   commit it: the repository keeps the placeholder, so that a real address never lands in git.
4. From this folder:

   ```bash
   npx firebase-tools login   # once
   npx firebase-tools deploy --only hosting
   ```

5. Check that `https://<project-id>.web.app/` and `https://<project-id>.web.app/privacy` open.
6. In the Google Cloud console, **Google Auth Platform, Branding**:

   | Field | Value |
   |---|---|
   | Application home page | `https://<project-id>.web.app/` |
   | Application privacy policy link | `https://<project-id>.web.app/privacy` |
   | Application terms of service link | `https://<project-id>.web.app/terms` |
   | Authorized domains | `<project-id>.web.app` |
   | App logo | Leave empty: a logo sends the app to brand review |

   Then publish under **Audience** (**Publish app**). The app asks only for `drive.appdata`.
