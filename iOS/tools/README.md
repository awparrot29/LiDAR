# Local processing harness

Runs the device pipeline on a recording **on the Mac**, so the depth-sampling
and jitter work can be iterated on without a deploy → record → pull cycle.
A change can be seen in about ten seconds instead of several minutes.

It does not re-run Vision. `landmarks2d.csv` already holds Vision's raw 2D
landmarks for every frame, so the harness starts from those and re-does only
the part being worked on: depth sampling, fusion, gating and validation.

## Pulling a recording

`devicectl` copies a whole directory in one call — 324 depth frames in under
two seconds, so pull the folder rather than looping over files:

```sh
DEV=<device-udid>
BUNDLE=com.awparrot29.LidarGait
SESSION=Documents/sessions/<id>

xcrun devicectl device copy from --device $DEV \
  --domain-type appDataContainer --domain-identifier $BUNDLE \
  --source $SESSION/depth --destination ./depth

for f in landmarks2d.csv vision_joints.csv session.json background.bin; do
  xcrun devicectl device copy from --device $DEV \
    --domain-type appDataContainer --domain-identifier $BUNDLE \
    --source $SESSION/$f --destination ./$f
done
```

There is no `--username` flag, despite what the help implies.

## Running

```sh
python3 -c "exec(open('png.py').read()); import os,struct
files=sorted(f for f in os.listdir('depth') if f.endswith('.png'))
out=open('depth.cache','wb')
for f in files: out.write(struct.pack('<%dH'%(256*192), *read_png('depth/'+f)))"

python3 run.py          # pipeline + jitter stats, writes track_shipped.json
python3 make_viewer.py  # writes viewer.html
```

## Keeping it honest

`run.py` is a port of the Swift, not the Swift itself, so the two can drift.
When a change here proves out, port it back and re-check the numbers against
the same recording before trusting them. `png.py` decodes the 16-bit
grayscale depth PNGs by hand because this Mac has no numpy or PIL.

## Running the real Swift pipeline on any Stray Scanner recording

`run.py` above is a Python port. To run the app's **own** Swift code instead (Vision 3D
pose, geometry resolution, depth fusion, gating, CSV writer) on the Mac:

```sh
python3 stray_to_session.py ../../example/sample_session.zip /tmp/sample_session
mac_runner/run.sh /tmp/sample_session
```

`stray_to_session.py` (standard library only) turns a Stray Scanner zip or folder into a
session folder: `depth.bin`/`confidence.bin` (raw frames, which is what the pipeline reads, not
the PNGs), `rgb.mp4`, `camera_matrix.csv` and a complete `session.json`. Depth and confidence
are paired by filename. There's no empty-room scan in a Stray Scanner recording, so background
steering is off for these.

`mac_runner/run.sh` compiles the app's pipeline sources as Mac Catalyst and processes the
folder exactly as the phone does after Stop: CSVs into `data/`, diagnostics into
`session.json`. About a minute for the 12-second sample.

Because the repo's `example/sample_session.zip` is the same walk the web app ships as its
example, this gives a direct comparison: run `analyze_recording.py
example/sample_session.zip --test 3.10` from the repo root and diff the two `3.10_*.csv` sets.

## Automated tests

```sh
tests/run_tests.sh               # unit tests, a few seconds
tests/run_tests.sh --regression  # + the full pipeline on example/sample_session.zip (~1.5 min)
```

They compile the app's **own** sources as Mac Catalyst (no copies, no simulator, no Xcode
test target) and check: angle and detrend maths against the web app's definitions; the
MDS-UPDRS test ids and file names (`3.9_left_knee.csv`, csvout.py rules); CSV writing and
reading in the current format and the pre-2026-11-25 one; that real manifests from phones
still decode (`fixtures/`); and the capture check's thresholds. The regression run checks the
pipeline's result on the sample walk against floors and ceilings (frames tracked, depth
rotation, capture check, file names, start/end distance). When `example/` isn't in the
checkout, it takes the sample from `origin/main`.

Run them before deploying. Add a check whenever a bug is fixed: the manifest-decoding check
exists because every recording on the phone silently disappeared from the Sessions list
when a new manifest field was added.
