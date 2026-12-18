#!/usr/bin/env bash
# Builds the Android package without Gradle. Needs: java 17+, and in $TOOLS:
#   android.jar (framework classes and resources), aapt2, r8.jar, signer.jar (uber-apk-signer)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; TOOLS="${TOOLS:?set TOOLS to the tools folder}"; OUT="${OUT:-$HERE/build}"
rm -rf "$OUT"; mkdir -p "$OUT/classes" "$OUT/dex" "$OUT/assets/www"
cp "$HERE"/../{index.html,recognizer.js,model.json,manifest.webmanifest,icon-192.png,icon-512.png} "$OUT/assets/www/"
"$TOOLS/aapt2" compile --dir "$HERE/res" -o "$OUT/res.zip"
"$TOOLS/aapt2" link -o "$OUT/base.apk" -I "$TOOLS/android.jar" --manifest "$HERE/AndroidManifest.xml" \
  -A "$OUT/assets" --min-sdk-version 24 --target-sdk-version 34 "$OUT/res.zip"
javac -nowarn -source 8 -target 8 -cp "$TOOLS/android.jar" -d "$OUT/classes" $(find "$HERE/src" -name '*.java')
java -cp "$TOOLS/r8.jar" com.android.tools.r8.D8 --release --min-api 24 --lib "$TOOLS/android.jar" \
  --output "$OUT/dex" $(find "$OUT/classes" -name '*.class')
(cd "$OUT/dex" && zip -q -j ../base.apk classes.dex)
java -jar "$TOOLS/signer.jar" --apks "$OUT/base.apk" --out "$OUT/signed" --allowResign >/dev/null
cp "$OUT"/signed/*.apk "$HERE/lost-cities-ar.apk"
echo "built $HERE/lost-cities-ar.apk"
