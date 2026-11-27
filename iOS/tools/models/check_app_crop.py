"""Check the app's foot pipeline against rtmlib: for sampled frames, run the
web app's ONNX model through rtmlib's own RTMPose on the box the app used
(foot_boxes.csv), and compare with the app's points (foot_landmarks2d.csv).
Differences then come only from the app's crop/colour code and half precision.

    python -I check_app_crop.py <processed session folder> <end2end.onnx> [rotation turns, default 0]
"""
import sys, csv, numpy as np, cv2
from rtmlib import RTMPose

folder, onnx_path = sys.argv[1:3]
turns = int(sys.argv[3]) if len(sys.argv) > 3 else 0
rot = {0: cv2.ROTATE_90_CLOCKWISE, 1: cv2.ROTATE_180, 2: cv2.ROTATE_90_COUNTERCLOCKWISE, 3: None}[turns % 4]
names = ["left shoulder", "right shoulder", "left elbow", "right elbow", "left wrist", "right wrist",
         "left hip", "right hip", "left knee", "right knee", "left ankle", "right ankle",
         "left big toe", "left small toe", "left heel", "right big toe", "right small toe", "right heel"]
boxes = {int(r["frame"]): [float(r["x"]), float(r["y"]), float(r["width"]), float(r["height"])]
         for r in csv.DictReader(open(f"{folder}/foot_boxes.csv"))}
app = {}
for r in csv.DictReader(open(f"{folder}/foot_landmarks2d.csv")):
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
                d = np.hypot(app[i][n][0] * w - k[0][5 + j][0], app[i][n][1] * h - k[0][5 + j][1])
                d_all.append(d); (d_feet if j >= 12 else []).append(d)
    i += 1
d_all, d_feet = np.array(d_all), np.array(d_feet)
print(f"{len(d_all)} points on {len(d_all) // 18 or '?'}+ frames; picture {w}x{h}")
print("app vs rtmlib, px: median %.2f  p95 %.2f  max %.2f" % (np.median(d_all), np.percentile(d_all, 95), d_all.max()))
print("toes and heels, px: median %.2f  p95 %.2f  max %.2f" % (np.median(d_feet), np.percentile(d_feet, 95), d_feet.max()))
