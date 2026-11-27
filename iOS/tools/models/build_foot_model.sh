#!/bin/sh
# Builds the foot tests' model (RTMW whole-body, as the web app runs it) for
# the iPhone app: downloads rtmw-dw-x-l 256x192 (213 MB zip, Apache 2.0, from
# OpenMMLab), converts it to Core ML in half precision and compiles it to
# iOS/LidarGait/Models/RTMWWholeBody.mlmodelc, where the Xcode build copies it
# into the app. Too big for git (109 MB), hence this script. ~1 GB of Python
# packages go in a venv next to the download.
#
#     iOS/tools/models/build_foot_model.sh [work folder]
#
# Then check it against the ONNX original on any video:
#     <work>/venv/bin/python -I iOS/tools/models/check_rtmw.py video.mp4 <work>/rtmw/end2end.onnx <work>/RTMWWholeBody.mlpackage
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HERE/../../LidarGait/Models"
WORK="${1:-$HOME/Downloads/LiDAR-project/model-conversion}"
URL=https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/rtmw-dw-x-l_simcc-cocktail14_270e-256x192_20231122.zip
mkdir -p "$WORK" "$OUT"
cd "$WORK"
[ -x venv/bin/python ] || { python3 -m venv venv && venv/bin/pip install -q --upgrade pip && \
  venv/bin/pip install -q torch==2.8.0 onnx==1.19.1 onnx2torch==1.5.15 coremltools==9.0 \
  onnxruntime==1.19.2 rtmlib==0.0.15 numpy opencv-python-headless; }
[ -f rtmw/end2end.onnx ] || { curl -sSL -o rtmw.zip "$URL" && mkdir -p rtmw && unzip -o -q rtmw.zip -d rtmw; }
venv/bin/python "$HERE/convert_rtmw.py" rtmw/end2end.onnx RTMWWholeBody.mlpackage
rm -rf "$OUT/RTMWWholeBody.mlmodelc"
xcrun coremlcompiler compile RTMWWholeBody.mlpackage "$OUT"
echo "Installed $OUT/RTMWWholeBody.mlmodelc"
