"""Checks the full pipeline's output on example/sample_session.zip (park_sim).

Thresholds come from the 2026-11-25 run of the app's code, which matched the
web app's output for the same walk to a median of 2-9 cm per joint. They are
floors and ceilings, not exact values, so harmless changes still pass while a
broken pipeline (an empty recording, a wrong depth rotation, a format change)
fails loudly.
"""
import json, os, sys

session = sys.argv[1]
m = json.load(open(os.path.join(session, "session.json")))
data = os.path.join(session, "data")
problems = []

def expect(ok, what):
    print(("  ok    " if ok else "  FAIL  ") + what)
    if not ok:
        problems.append(what)

# 680, not 700: since joints come from Apple's 2D detector (2026-11-25) the
# frames where the subject is partly out of view (8.4-8.7 s, the last ~0.5 s)
# have too few joints to count. The 3D model used to guess those joints from
# its body model; the 2D detector reports only what it sees (689 tracked).
expect(m["resolvedFrames"] >= 680, f"tracked frames >= 680 of 716 (got {m['resolvedFrames']})")
expect(m["depthMapping"] == "rotate90CW" and not m["depthMappingUsedFallback"],
       f"depth rotation measured as rotate90CW, no fallback (got {m['depthMapping']})")
expect(m["depthMappingCorrelation"] > 0.9, f"depth alignment correlation > 0.9 (got {m['depthMappingCorrelation']:.3f})")
expect(m.get("captureWarning") is None and m.get("confidenceUsable", 0) > 0.9,
       f"capture check passes (usable {m.get('confidenceUsable')})")
files = sorted(f for f in os.listdir(data) if f.endswith(".csv"))
expect(len(files) == 18 and all(f.startswith("3.10_") for f in files), f"18 files named 3.10_* (got {len(files)})")
expect(all(open(os.path.join(data, f)).readline().startswith("time_s,") for f in files), "every file starts with time_s")

def rows(name):
    lines = open(os.path.join(data, f"3.10_{name}.csv")).read().split("\n")[1:]
    return [tuple(float(v) for v in l.split(",")) for l in lines if l]

hip = rows("left_hip")
start = sorted(r[3] for r in hip[:30] if r[3] == r[3])
end = sorted(r[3] for r in hip[-30:] if r[3] == r[3])
expect(3.8 < start[len(start)//2] < 4.4, f"subject starts ~4 m away (got {start[len(start)//2]:.2f})")
expect(0.8 < end[len(end)//2] < 1.3, f"and walks in to ~1 m (got {end[len(end)//2]:.2f})")
# The walker's feet leave the bottom of the picture at frame ~602. Until
# 2026-12-30 the app went on giving ankle positions there, which were made up.
ankle = [r[3] == r[3] for r in rows("right_ankle")]
expect(ankle[:595].count(False) < 20, f"right ankle gaps < 20 while the feet are in view (got {ankle[:595].count(False)})")
expect(ankle[620:].count(True) < 5, f"no right ankle once the feet are out of the picture (got {ankle[620:].count(True)})")

log = sys.argv[1] + ".log"
if os.path.exists(log):
    line = next((l for l in open(log) if l.startswith("detected rotation:")), "")
    expect(line.startswith("detected rotation: 0 "), f"auto-rotate sees the sample as upright ({line.strip() or 'no output'})")

print("Regression: " + ("all checks passed." if not problems else f"{len(problems)} FAILED."))
sys.exit(1 if problems else 0)
