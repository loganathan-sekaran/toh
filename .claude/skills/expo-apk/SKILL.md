---
name: expo-apk
description: Build an installable Android APK of an Expo or React Native app without EAS, on a computer or in a cloud container, check it, and hand it over, also when the only way out has a size limit. Use when somebody asks for an APK, a test build, a build for their phone, or a build that is copied to Google Drive.
---

# An APK without a build service

`scripts/build-apk.sh APP_DIR OUT_FILE [GIT_REF]` builds a commit, not the working tree, checks the result and prints its
version, its signature and its checksum.

1. Needs Node, Java 17 and the Android SDK (`ANDROID_HOME`). In a bare container: download the command line tools from
   `dl.google.com`, then `sdkmanager --licenses` and `sdkmanager "platform-tools" "platforms;android-36" "build-tools;36.0.0"`.
   Take the numbers that `npx expo prebuild` writes into `android/build.gradle`.
2. Raise both numbers in `app.json` before every build that a person gets: `version`, and `android.versionCode` by one.
   Android refuses to install a lower `versionCode` over a higher one.
3. Build only `arm64-v8a` for real phones. All four architectures make the file three times as large. An emulator on a PC
   needs `x86_64`.
4. Keep the build folder outside of the repository and use it again: the first build takes by far the longest, later ones about 4 minutes.
5. Look at the end: `BUILD SUCCESSFUL`, the version that was meant, and the same signature as the last build. With another
   signature the phone refuses the update, and the person would have to remove the app and lose what is stored in it.

## When something fails

- **Maven Central answers 429** in a shared network: `--init-script scripts/mirror.gradle` asks Google's mirror first.
- **The bundle is old**: remove `/tmp/metro-*` and `android/app/build/generated/assets`.
- **A new value of `EXPO_PUBLIC_...` has no effect**: it is read when the bundle is made. Clear the cache (`--clear`).
- **Cannot find a Java installation matching 17**: a newer Java alone is not enough. `apt-get install openjdk-17-jdk-headless`, and set `JAVA_HOME` to it.
- **The Gradle daemon disappeared**: the memory ran out. With 16 GB, do not run the whole test suite beside the build: it also pushes long tests over their time limit.
- **No space left**: remove `android/app/build/intermediates` of architectures that are not needed.

## Handing it over

- A tool with a size limit: `split -b 14000000 -d app.apk part-`, copy the parts, `cat part-* > app.apk` at the other end, and
  compare `sha256sum` on both sides. Empty the parts afterwards.
- The build can run while the tests of the same commit still do. Hand it over as tested only when they have passed, and say it when they have not finished.
- Name the file with its number (`my-app-v75.apk`), never write over an older one, and give the person the link.
- Say what is on in this build (testing mode, sample data) and what was not tried on a real phone.
- The signature of the template (`debug.keystore`) is good for test builds only. A store needs a key of your own, kept outside
  of the repository.
