#!/bin/sh
# Build the app's own pipeline sources for the Mac (as Mac Catalyst, so the
# UIKit/ARKit types they mention resolve) and run them on a session folder.
#   tools/mac_runner/run.sh <session folder>
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
APP="$HERE/../../LidarGait/LidarGait"
OUT="${TMPDIR:-/tmp}/lidargait_mac_runner"
SDK=$(xcrun --sdk macosx --show-sdk-path)
IOS="$SDK/System/iOSSupport"
xcrun swiftc -O -parse-as-library -sdk "$SDK" -target arm64-apple-ios18.0-macabi \
  -Fsystem "$IOS/System/Library/Frameworks" -I "$IOS/usr/lib/swift" -L "$IOS/usr/lib/swift" \
  -o "$OUT" "$HERE/MacRunner.swift" \
  "$APP"/Model/*.swift "$APP/Sessions/SessionProcessor.swift" "$APP/Sessions/SessionStore.swift" \
  "$APP/Sessions/Detrender.swift" "$APP/Sessions/AngleCalculator.swift" "$APP/Record/PoseExtractor.swift" "$APP/Sessions/HandProcessor.swift" "$APP/Sessions/FootProcessor.swift"
exec "$OUT" "$@"
