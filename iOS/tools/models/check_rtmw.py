"""Compare the Core ML model with the web app's ONNX one (through rtmlib's own
RTMPose class) on frames of a video, using the same person box for both.

    venv/bin/python -I scripts/check_rtmw.py <video> <onnx> <mlpackage>
"""
import sys, numpy as np, cv2, coremltools as ct
from rtmlib import RTMPose
from rtmlib.tools.pose_estimation.pre_processings import bbox_xyxy2cs, top_down_affine

video, onnx_path, ml_path = sys.argv[1:4]
ref = RTMPose(onnx_path, model_input_size=(192, 256), backend="onnxruntime", device="cpu")
ml = ct.models.MLModel(ml_path)
cap = cv2.VideoCapture(video)
frames, i = [], 0
while True:
    ok, f = cap.read()
    if not ok: break
    if i % 60 == 0: frames.append(f)
    i += 1
print(len(frames), "frames, size", frames[0].shape)
errs, serrs = [], []
for f in frames:
    # Person box: from the reference itself on the whole image, then refined
    # once (as rtmlib's tracker does between detections: pose_to_bbox, 1.25).
    k, s = ref(f, bboxes=[[0, 0, f.shape[1], f.shape[0]]])
    k = k[0][:23]; good = s[0][:23] > 0.3
    if good.sum() < 6: continue
    x0, y0 = k[good].min(0); x1, y1 = k[good].max(0)
    w, h = x1 - x0, y1 - y0
    box = [x0 - 0.125 * w, y0 - 0.125 * h, x1 + 0.125 * w, y1 + 0.125 * h]
    kr, sr = ref(f, bboxes=[box])
    c, sc = bbox_xyxy2cs(np.array(box), padding=1.25)
    crop, sc2 = top_down_affine((192, 256), sc, c, f)
    out = ml.predict({"pixels": crop.transpose(2, 0, 1)[None].astype(np.float32)})["keypoints"][0]
    km = out[:, :2] / np.array([192, 256]) * sc2 + c - sc2 / 2
    d = np.linalg.norm(km[:23] - kr[0][:23], axis=1)
    errs.append(d); serrs.append(np.abs(out[:23, 2] - sr[0][:23]))
errs = np.array(errs); serrs = np.array(serrs)
print("frames compared", len(errs))
print("position difference, px: median %.2f  p95 %.2f  max %.2f" % (np.median(errs), np.percentile(errs, 95), errs.max()))
print("feet only (17-22), px: median %.2f  max %.2f" % (np.median(errs[:, 17:]), errs[:, 17:].max()))
print("score difference: median %.3f  max %.3f" % (np.median(serrs), serrs.max()))
