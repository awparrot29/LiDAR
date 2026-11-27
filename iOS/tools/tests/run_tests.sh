#!/bin/sh
# Automated tests for the app's pipeline code. See AppTests.swift.
#   iOS/tools/tests/run_tests.sh               unit tests (seconds)
#   iOS/tools/tests/run_tests.sh --regression  + full pipeline on the repo's example walk (~1.5 min)
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
APP="$HERE/../../LidarGait/LidarGait"
OUT="${TMPDIR:-/tmp}/lidargait_tests"
SDK=$(xcrun --sdk macosx --show-sdk-path)
IOS="$SDK/System/iOSSupport"
xcrun swiftc -parse-as-library -sdk "$SDK" -target arm64-apple-ios18.0-macabi \
  -Fsystem "$IOS/System/Library/Frameworks" -I "$IOS/usr/lib/swift" -L "$IOS/usr/lib/swift" \
  -o "$OUT" "$HERE/AppTests.swift" \
  "$APP"/Model/*.swift "$APP/Sessions/SessionProcessor.swift" "$APP/Sessions/SessionStore.swift" \
  "$APP/Sessions/Detrender.swift" "$APP/Sessions/AngleCalculator.swift" "$APP/Record/PoseExtractor.swift" "$APP/Sessions/HandProcessor.swift" "$APP/Sessions/FootProcessor.swift"
"$OUT" "$HERE"

if [ "$1" = "--regression" ]; then
  REPO="$HERE/../../.."
  WORK="${TMPDIR:-/tmp}/lidargait_regression"
  rm -rf "$WORK"
  SAMPLE="$REPO/example/sample_session.zip"
  if [ ! -f "$SAMPLE" ]; then
    # Not in this checkout (the iOS branch predates it): take it from main.
    SAMPLE="${TMPDIR:-/tmp}/lidargait_sample_session.zip"
    git -C "$REPO" show origin/main:example/sample_session.zip > "$SAMPLE"
  fi
  python3 -I "$HERE/../stray_to_session.py" "$SAMPLE" "$WORK" > /dev/null
  "$HERE/../mac_runner/run.sh" "$WORK" > "$WORK.log"
  python3 -I "$HERE/regression_check.py" "$WORK"
fi
