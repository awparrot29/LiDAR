"""Convert the web app's RTMW whole-body model (rtmlib Wholebody 'balanced':
rtmw-dw-x-l 256x192, ONNX) to Core ML for the iPhone app's foot tests.

The Core ML model takes the 192x256 crop as raw 0-255 RGB pixel values
(1x3x256x192, float32), normalises it inside with rtmlib's mean/std, and
returns for each of the 133 COCO-WholeBody keypoints (x, y, score): the SimCC
peaks in crop pixels (already divided by the split ratio 2), rtmlib's score
0.5*(peak x + peak y), and (dx, dy): how far the true top of the curve lies
from its highest step. rtmlib keeps only the highest step, 3-4 video pixels
wide on a seated person, so a still wrist flickered between steps; the
weighted mean of the curve around the peak cut that wobble from 1.7 to 0.4
pixels (2026-12-30_10-59-38) and left a 3 Hz shake its full size.

Half precision (109 MB): on the sample walk its points match the ONNX model
to the pixel at the median, and by at most one or two of the model's own
1/384-of-the-box steps elsewhere. Full precision matched exactly but is twice
the size; 8-bit weights were off by up to 290 px and were rejected.

    python convert_rtmw.py end2end.onnx RTMWWholeBody.mlpackage

It works unchanged for SpinePose (posture, 3.13): same RTMPose/SimCC head,
same normalisation, 37 keypoints instead of 133. Pass a description as the
third argument.
"""
import sys, torch, onnx, coremltools as ct
from onnx2torch import convert

src, dst = sys.argv[1], sys.argv[2]
m = onnx.load(src)
# onnx2torch can't read a Clip whose unused max is given as an empty name.
for n in m.graph.node:
    if n.op_type == "Clip":
        while n.input and n.input[-1] == "":
            n.input.pop()
m.graph.input[0].type.tensor_type.shape.dim[0].dim_value = 1
net = convert(m).eval()

class Wrapped(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1))
    def forward(self, pixels):
        sx, sy = self.net((pixels - self.mean) / self.std)
        mx, ix = sx.max(dim=2)
        my, iy = sy.max(dim=2)
        return torch.stack([ix.float() / 2, iy.float() / 2, 0.5 * (mx + my),
                            self.offset(sx, ix), self.offset(sy, iy)], dim=2)  # (1, 133, 5)
    def offset(self, s, i):
        # Relative to the peak: half precision is too coarse at 384.
        away = torch.arange(s.shape[2]).float().view(1, 1, -1) - i.float().unsqueeze(2)
        w = torch.relu(s) * (away.abs() <= 20).float()
        w = w * w; w = w * w
        return (w * away).sum(2) / w.sum(2).clamp(min=1e-3) / 2

model = Wrapped(net).eval()
with torch.no_grad():
    traced = torch.jit.trace(model, torch.rand(1, 3, 256, 192) * 255)
ml = ct.convert(traced, inputs=[ct.TensorType(name="pixels", shape=(1, 3, 256, 192))],
                outputs=[ct.TensorType(name="keypoints")],
                minimum_deployment_target=ct.target.iOS17,
                compute_precision=ct.precision.FLOAT16)
ml.short_description = sys.argv[3] if len(sys.argv) > 3 else (
    "RTMW whole-body (rtmw-dw-x-l 256x192, the LiDAR web app's rtmlib 'balanced'). "
    "Input: 192x256 crop, raw 0-255 RGB. Output: 133 x (x, y, score, dx, dy) in crop pixels.")
ml.save(dst)
print("saved", dst)
