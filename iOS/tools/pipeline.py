"""Local port of the on-device pipeline, so elbow/knee jitter can be
iterated on without a deploy-record-pull cycle."""
import json, struct, math, collections, os

DW, DH = 256, 192
N = DW * DH
M = json.load(open("session.json"))
SC = DW / M["rgbWidth"]
SFX = M["fx"] * SC; SFY = M["fy"] * SC
SCX = M["cx"] * SC; SCY = M["cy"] * SC
# rotate90CW, as the device measured for this recording
W, H = DH, DW
FX, FY = SFY, SFX
CX, CY = (DH - 1) - SCY, SCX
FPS = M["frameRate"]

def src(x, y):                      # upright pixel -> native depth index
    u, v = y, DH - 1 - x
    return min(max(v, 0), DH - 1) * DW + min(max(u, 0), DW - 1)

JOINTS = ["left shoulder","right shoulder","left elbow","right elbow",
          "left wrist","right wrist","left hip","right hip",
          "left knee","right knee","left ankle","right ankle"]
BONES = [("left shoulder","right shoulder"),("left shoulder","left elbow"),
         ("left elbow","left wrist"),("right shoulder","right elbow"),
         ("right elbow","right wrist"),("left hip","right hip"),
         ("left shoulder","left hip"),("right shoulder","right hip"),
         ("left hip","left knee"),("left knee","left ankle"),
         ("right hip","right knee"),("right knee","right ankle")]
NEIGHBOUR = {"left elbow":("left shoulder","left wrist"),
             "right elbow":("right shoulder","right wrist"),
             "left knee":("left hip","left ankle"),
             "right knee":("right hip","right ankle"),
             "left wrist":("left elbow",None),"right wrist":("right elbow",None),
             "left ankle":("left knee",None),"right ankle":("right knee",None)}

def load():
    depth = open("depth.cache","rb").read()
    nframes = len(depth) // (N*2)
    frames = [struct.unpack_from("<%dH"%N, depth, i*N*2) for i in range(nframes)]
    raw = open("background.bin","rb").read()
    v = struct.unpack("<%dH"%(len(raw)//2), raw)
    ref, tol = v[:N], v[N:2*N]
    lm = collections.defaultdict(dict)
    for line in open("landmarks2d.csv").readlines()[1:]:
        q = line.strip().split(",")
        if len(q) >= 5: lm[int(q[0])][q[1]] = (float(q[2]), float(q[3]))
    vis = collections.defaultdict(dict)
    for line in open("vision_joints.csv").readlines()[1:]:
        q = line.strip().split(",")
        if len(q) >= 5 and q[2] != "nan":
            vis[int(q[0])][q[1]] = float(q[4])
    return frames, ref, tol, lm, vis

def is_fg(ref, tol, i, d):
    if d == 0: return False
    if ref[i] == 0: return True
    return (ref[i] - d) > max(120.0, tol[i] * 3.0)

def pixel(nx, ny):
    return (min(max(int(round(nx*W)),0),W-1), min(max(int(round(ny*H)),0),H-1))

def sample(dep, px, py, hint, patch=2, gap=100):
    vals = []
    for dy in range(-patch, patch+1):
        for dx in range(-patch, patch+1):
            x, y = px+dx, py+dy
            if not (0 <= x < W and 0 <= y < H): continue
            q = dep[src(x,y)]
            if q > 0: vals.append(q)
    if not vals: return None
    vals.sort()
    cl = [[vals[0]]]
    for q in vals[1:]:
        if q - cl[-1][-1] > gap: cl.append([q])
        else: cl[-1].append(q)
    minsup = max(2, len(vals)//5)
    cand = [c for c in cl if len(c) >= minsup] or cl
    med = lambda c: c[len(c)//2]
    best = min(cand, key=lambda c: abs(med(c)-hint*1000)) if hint else cand[0]
    return med(best)/1000.0

def nearest_fg(dep, ref, tol, px, py, r_max=3):
    for r in range(1, r_max+1):
        best = None
        for dy in range(-r, r+1):
            for dx in range(-r, r+1):
                if max(abs(dx),abs(dy)) != r: continue
                x, y = px+dx, py+dy
                if not (0 <= x < W and 0 <= y < H): continue
                i = src(x,y)
                if is_fg(ref,tol,i,dep[i]):
                    d = dx*dx+dy*dy
                    if best is None or d < best[0]: best = (d,x,y)
        if best: return best[1], best[2]
    return None

def unproject(px, py, z):
    return ((px-CX)*z/FX, (py-CY)*z/FY, z)
