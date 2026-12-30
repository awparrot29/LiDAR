#!/bin/sh
# Builds the keypoint models the iPhone app runs as the web app does, and puts
# them in iOS/LidarGait/Models/, where the Xcode build copies them into the app:
#
#   RTMWWholeBody.mlmodelc  foot tests (3.7, 3.8): rtmw-dw-x-l 256x192, rtmlib
#                           Wholebody 'balanced'. OpenMMLab, 213 MB zip, Apache 2.0.
#   SpinePose.mlmodelc      posture (3.13): spinepose-l simspine 256x192, the
#                           spinepose package's 'large' / latest. DFKI on Hugging
#                           Face, 115 MB, CC-BY-NC 4.0 (non-commercial only).
#
# Both are converted to Core ML in half precision. Not in git (size, and
# SpinePose's licence), hence this script. ~1 GB of Python packages go in a venv
# in the work folder.
#
#     iOS/tools/models/build_models.sh [work folder]
#
# Check a conversion against its ONNX original on any video:
#     <work>/venv/bin/python -I iOS/tools/models/check_rtmw.py video.mp4 <onnx> <mlpackage>
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HERE/../../LidarGait/Models"
WORK="${1:-$HOME/Downloads/LiDAR-project/model-conversion}"
RTMW=https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/rtmw-dw-x-l_simcc-cocktail14_270e-256x192_20231122.zip
SPINE=https://huggingface.co/dfki-av/spinepose/resolve/main/spinepose-l_32xb256-10e_simspine-256x192.onnx
mkdir -p "$WORK" "$OUT"
cd "$WORK"
[ -x venv/bin/python ] || { python3 -m venv venv && venv/bin/pip install -q --upgrade pip && \
  venv/bin/pip install -q torch==2.8.0 onnx==1.19.1 onnx2torch==1.5.15 coremltools==9.0 \
  onnxruntime==1.19.2 rtmlib==0.0.15 numpy opencv-python-headless; }

[ -f rtmw/end2end.onnx ] || { curl -sSL -o rtmw.zip "$RTMW" && mkdir -p rtmw && unzip -o -q rtmw.zip -d rtmw; }
venv/bin/python "$HERE/convert_rtmw.py" rtmw/end2end.onnx RTMWWholeBody.mlpackage

[ -f spinepose/spinepose-l_simspine-256x192.onnx ] || { mkdir -p spinepose && \
  curl -sSL -o spinepose/spinepose-l_simspine-256x192.onnx "$SPINE"; }
venv/bin/python "$HERE/convert_rtmw.py" spinepose/spinepose-l_simspine-256x192.onnx SpinePose.mlpackage \
  "SpinePose large (simspine 256x192, the LiDAR web app's spinepose 'large'). Input: 192x256 crop, raw 0-255 RGB. Output: 37 x (x, y, score, dx, dy) in crop pixels. CC-BY-NC 4.0."

for NAME in RTMWWholeBody SpinePose; do
  rm -rf "$OUT/$NAME.mlmodelc"
  xcrun coremlcompiler compile $NAME.mlpackage "$OUT" > /dev/null
  echo "Installed $OUT/$NAME.mlmodelc"
done
