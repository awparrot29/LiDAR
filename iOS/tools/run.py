import json, math, collections, statistics
from pipeline import *

frames, ref, tol, lm, vis = load()
DT = 1.0/FPS

TORSO=(0.25,0.95); SHOULDER=(0.15,0.70)
SPANS=[("shoulders","left shoulder","right shoulder",SHOULDER),
       ("hips","left hip","right hip",(0.10,0.50)),
       ("l thigh","left hip","left knee",(0.20,0.70)),
       ("r thigh","right hip","right knee",(0.20,0.70)),
       ("l shank","left knee","left ankle",(0.20,0.70)),
       ("r shank","right knee","right ankle",(0.20,0.70)),
       ("l uarm","left shoulder","left elbow",(0.15,0.55)),
       ("r uarm","right shoulder","right elbow",(0.15,0.55)),
       ("l farm","left elbow","left wrist",(0.15,0.50)),
       ("r farm","right elbow","right wrist",(0.15,0.50)),
       ("l side","left shoulder","left hip",TORSO),
       ("r side","right shoulder","right hip",TORSO)]

def dist(a,b): return math.dist(a,b)

def frame_ok(p):
    res={k:v for k,v in p.items() if v[2]>0}
    if len(res)<8: return False
    zs=sorted(v[2] for v in res.values())
    body=zs[len(zs)//2]
    if body<0.6 or body>5.0: return False
    if zs[-1]-zs[0]>2.0: return False
    spans=[]
    for _,a,b,(lo,hi) in SPANS:
        if a in res and b in res:
            L=dist(res[a],res[b]); spans.append(lo<=L<=hi)
    if len(spans)>=3 and sum(spans)/len(spans) < 0.6: return False
    return True

def prune(p):
    p=dict(p)
    def body(d):
        zs=sorted(v[2] for v in d.values() if v[2]>0)
        return zs[len(zs)//2] if len(zs)>=4 else None
    b=body(p)
    if b:
        for j,v in list(p.items()):
            if abs(v[2]-b)>0.9: del p[j]
    for _ in range(2):
        b=body(p)
        if not b: break
        if all(k in p for k in ("left shoulder","right shoulder","left hip","right hip")):
            sc=[(p["left shoulder"][k]+p["right shoulder"][k])/2 for k in range(3)]
            hc=[(p["left hip"][k]+p["right hip"][k])/2 for k in range(3)]
            t=dist(sc,hc)
            if not (TORSO[0]<=t<=TORSO[1]):
                worst=max(("left shoulder","right shoulder","left hip","right hip"),
                          key=lambda j: abs(p[j][2]-b))
                del p[worst]; continue
        if "left shoulder" in p and "right shoulder" in p:
            sp=dist(p["left shoulder"],p["right shoulder"])
            if not (SHOULDER[0]<=sp<=SHOULDER[1]):
                worst = "left shoulder" if abs(p["left shoulder"][2]-b)>=abs(p["right shoulder"][2]-b) else "right shoulder"
                del p[worst]; continue
        break
    return p

def run(variant="shipped", use_bg=True):
    lastKept={}; out=[]; stats=collections.Counter()
    for i in range(len(frames)):
        dep=frames[i]
        # No depth hints, matching the app since the hint-lock fix: each joint
        # takes the nearest supported surface (see SessionProcessor.process).
        hints={}
        pos={}
        for j in JOINTS:
            if j not in lm.get(i,{}): continue
            nx,ny=lm[i][j]; px,py=pixel(nx,ny)
            spx,spy=px,py
            if use_bg and not is_fg(ref,tol,src(px,py),dep[src(px,py)]):
                r=nearest_fg(dep,ref,tol,px,py)
                if r: spx,spy=r; stats["relocated"]+=1
            z=sample(dep,spx,spy,hints.get(j))
            if z: pos[j]=unproject(px,py,z)
        # body anchoring
        if len(pos)>=4:
            zs=sorted(v[2] for v in pos.values()); b=zs[len(zs)//2]
            for j,v in list(pos.items()):
                if abs(v[2]-b)>0.6:
                    nx,ny=lm[i][j]; px,py=pixel(nx,ny)
                    z2=sample(dep,px,py,b)
                    if z2 and abs(z2-b)<=0.9: pos[j]=unproject(px,py,z2)
                    else: del pos[j]; stats["anchor_dropped"]+=1
        body=None
        if pos:
            zs=sorted(v[2] for v in pos.values()); body=zs[len(zs)//2]
        # motion gate
        kept={}
        for j,v in pos.items():
            if j not in lastKept: kept[j]=v; lastKept[j]=(v,i); continue
            lv,lf=lastKept[j]; el=max(i-lf,1); budget=5.0*DT*el
            relock = el>=6 and body is not None and abs(v[2]-body)<=0.7
            if dist(v,lv)<=budget or relock:
                kept[j]=v; lastKept[j]=(v,i)
            else: stats["gate_dropped"]+=1
        kept=prune(kept)
        if not frame_ok(kept):
            stats["frame_rejected"]+=1; kept={}
        out.append(kept)
    return out, stats

def jitter(track, joint):
    d=[]
    for i in range(1,len(track)):
        a=track[i-1].get(joint); b=track[i].get(joint)
        if a and b: d.append(dist(a,b))
    if not d: return None
    d.sort()
    return d[len(d)//2], d[int(len(d)*.95)], d[-1], len(d)

track, stats = run()
print("SHIPPED pipeline, run locally on 13-42-51")
print(" ", dict(stats))
print(f"\n{'joint':16s} {'median':>8s} {'p95':>8s} {'max':>8s} {'frames':>7s}")
for j in ("left elbow","right elbow","left knee","right knee","left hip","left shoulder"):
    r=jitter(track,j)
    if r: print(f"{j:16s} {r[0]:8.3f} {r[1]:8.3f} {r[2]:8.3f} {r[3]:7d}")
json.dump([{k:list(v) for k,v in f.items()} for f in track], open("track_shipped.json","w"))
print("\nwrote track_shipped.json")
