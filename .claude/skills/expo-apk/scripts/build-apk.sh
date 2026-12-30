#!/usr/bin/env bash
# build-apk.sh APP_DIR OUT_FILE [GIT_REF]     builds the arm64 APK of a commit (HEAD if left out)
#   BUILD_DIR   where to build, kept for the next time (default ~/.cache/expo-apk/NAME)
#   ABI         arm64-v8a for phones, x86_64 for an emulator on a PC
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); app=$(cd "$1" && pwd); out=$(realpath -m "$2"); ref=${3:-HEAD}
: "${ANDROID_HOME:?set ANDROID_HOME to the Android SDK}"
top=$(git -C "$app" rev-parse --show-toplevel); inside=$(realpath --relative-to="$top" "$app")
build=${BUILD_DIR:-$HOME/.cache/expo-apk/$(basename "$top")}
mkdir -p "$build" "$(dirname "$out")"
# the files of the commit, so that half-finished work never gets into a build
if [ "$inside" = . ]; then git -C "$top" archive "$ref" | tar xf - -C "$build"
else git -C "$top" archive "$ref" "$inside" | tar xf - -C "$build" --strip-components="$(awk -F/ '{print NF}' <<<"$inside")"; fi
cd "$build"
rm -rf /tmp/metro-* android/app/build/generated/assets
# packages are installed again only when their list has changed
if [ ! -d node_modules ] || ! cmp -s package-lock.json .installed-lock; then npm ci; cp package-lock.json .installed-lock; fi
npx expo prebuild --platform android --no-install
echo "sdk.dir=$ANDROID_HOME" > android/local.properties
cd android
./gradlew assembleRelease --init-script "$here/mirror.gradle" -PreactNativeArchitectures="${ABI:-arm64-v8a}" -Pexpo.useLegacyPackaging=true --console=plain
cp app/build/outputs/apk/release/app-release.apk "$out"
tools=$(ls -d "$ANDROID_HOME"/build-tools/* | sort -V | tail -1)
"$tools/aapt2" dump badging "$out" | sed -n '1s/ platformBuild.*//p'
"$tools/apksigner" verify --print-certs "$out" 2>/dev/null | grep 'SHA-256' || true
sha256sum "$out"; ls -lh "$out"
