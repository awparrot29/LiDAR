"""Check the app's foot pipeline against rtmlib: for sampled frames, run the
web app's ONNX model through rtmlib's own RTMPose on the box the app used
(<prefix>_boxes.csv), and compare with the app's points (<prefix>_landmarks2d.csv).
Differences then come only from the app's crop/colour code and half precision.

    python -I check_app_crop.py <processed session folder> <onnx> [rotation turns, default 0] [foot|spine]
"""
import sys, csv, numpy as np, cv2
from rtmlib import RTMPose

folder, onnx_path = sys.argv[1:3]
turns = int(sys.argv[3]) if len(sys.argv) > 3 else 0
kind = sys.argv[4] if len(sys.argv) > 4 else "foot"
rot = {0: cv2.ROTATE_90_CLOCKWISE, 1: cv2.ROTATE_180, 2: cv2.ROTATE_90_COUNTERCLOCKWISE, 3: None}[turns % 4]
names = ["left shoulder", "right shoulder", "left elbow", "right elbow", "left wrist", "right wrist",
         "left hip", "right hip", "left knee", "right knee", "left ankle", "right ankle",
         "left big toe", "left small toe", "left heel", "right big toe", "right small toe", "right heel"]
index = {n: 5 + j for j, n in enumerate(names)}
if kind == "spine":
    index = {"left shoulder": 5, "right shoulder": 6, "left hip": 11, "right hip": 12, "left knee": 13,
             "right knee": 14, "hip": 19, "spine 01": 26, "spine 02": 27, "spine 03": 28, "spine 04": 29,
             "spine 05": 30, "neck": 18, "head": 17}
    names = list(index)
boxes = {int(r["frame"]): [float(r["x"]), float(r["y"]), float(r["width"]), float(r["height"])]
         for r in csv.DictReader(open(f"{folder}/{kind}_boxes.csv"))}
app = {}
for r in csv.DictReader(open(f"{folder}/{kind}_landmarks2d.csv")):
    app.setdefault(int(r["frame"]), {})[r["joint"]] = (float(r["nx"]), float(r["ny"]))
ref = RTMPose(onnx_path, model_input_size=(192, 256), backend="onnxruntime", device="cpu")
cap = cv2.VideoCapture(f"{folder}/rgb.mp4")
d_all, d_feet, i = [], [], 0
while True:
    ok, f = cap.read()
    if not ok: break
    if i % 30 == 0 and i in boxes and i in app:
        if rot is not None: f = cv2.rotate(f, rot)
        h, w = f.shape[:2]
        x, y, bw, bh = boxes[i]
        k, s = ref(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), bboxes=[[x, y, x + bw, y + bh]])
        for j, n in enumerate(names):
            if n in app[i]:
                d = np.hypot(app[i][n][0] * w - k[0][index[n]][0], app[i][n][1] * h - k[0][index[n]][1])
                d_all.append(d); (d_feet if index[n] >= 17 else []).append(d)
    i += 1
d_all, d_feet = np.array(d_all), np.array(d_feet)
print(f"{len(d_all)} points; picture {w}x{h}")
print("app vs rtmlib, px: median %.2f  p95 %.2f  max %.2f" % (np.median(d_all), np.percentile(d_all, 95), d_all.max()))
print("feet / spine-only points, px: median %.2f  p95 %.2f  max %.2f" % (np.median(d_feet), np.percentile(d_feet, 95), d_feet.max()))
