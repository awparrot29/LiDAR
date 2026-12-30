# LidarGait (iPhone app): handover, November 2026

For Alex. This branch (`ios-m1-lidar-feed`) is the native iPhone version of the
web app's gait path: it records LiDAR + video itself, then measures the joints on
the phone. It is based on `main` from August and has not touched any of your
Python work since; it merges onto current `main` with no conflicts (checked
2026-11-24). `iOS/BUILD_PLAN.md` is the original plan; this note is what
actually exists and what needs your decision.

## What the app does now

- **Measures all 20 of the web app's tests**, chosen on Edit recording after
  crop and rotate: the whole-body ones (3.9-3.12, 3.17), the four foot tests
  (3.7a/b, 3.8a/b) and posture (3.13), see below, and all ten hand tests (3.4-3.6, 3.15, 3.16) with a hand pipeline
  after your hand profile (Apple's 21 hand points, 5x5 minimum depth, no
  background rejection, 25 cm depth-extent limit, your 15 angles and file
  names).
- **Foot tests (3.7, 3.8) and posture (3.13)** run your RTMW and SpinePose
  models (SpinePose large, latest = simspine), each converted to Core ML. RTMW is (rtmlib Wholebody 'balanced',
  rtmw-dw-x-l 256x192). They use your TOE_TAP, FOOT and SPINE
  profiles' joints, bones, angles, depth extents and file names. Differences
  from your pipeline: the person box comes from Apple's body detector every
  10th frame instead of YOLOX; the model sees the **full-resolution** frame
  (yours shrinks it to 256x192 first, so the feet are a few pixels); points
  under 0.3 score are dropped and nothing is smoothed; background rejection
  uses the empty-room scan. On the same boxes the app's points match the
  originals (median 0.01 px for both). The models (109 + 55 MB; SpinePose is
  CC-BY-NC, non-commercial only) aren't in git: run
  `iOS/tools/models/build_models.sh` once before building, or those tests
  show as unavailable.
- **Test menu** says how to do and film each test (`Model/TestGuide.swift`:
  steps after the MDS-UPDRS wording, distances that worked with this app). It
  replaces the web app's descriptions; please check the wording.
- **Records** with an optional empty-room scan first, and a self-timer for
  recording yourself (countdown and auto-stop, each off or any whole number from
  5 to 30 s; "Recording starts/ends in 3, 2, 1" with a torch flash on each number, then a piano arpeggio (up = start, down = end).
  The ending flashes are dim because they are in the recording).
- **Edit recording** before processing: crop the start/end (Auto keeps the
  longest stretch with the whole body in view) and rotate (Auto detects a phone
  held sideways or upside down from the pictures).
- **Processes on the phone**: RTMW (the foot tests' model) for the 12 body joints,
  or Apple's 2D body detector in a build without it. Joints outside the picture
  are left blank, so part of the body may be cropped. LiDAR for
  the depth, then the 18 CSVs in **your current format** (csvout.py:
  `3.10_left_knee.csv`, header row, `time_s` first).
- **Shows**, for every test, the video, a 3D stick figure (follow the body, or
  fixed axes measured from the camera, styled like skeleton3d.py and scaled to
  the subject, so a hand gets centimetre ticks), charts as angles.py draws them
  (a summary of each angle's range, every angle over time, Z distance of the
  profile's *_TRACES points, plus any point along any axis; gait also gets
  detrended depth) and a Details page (frames tracked, usable depth, why
  frames were rejected).
- Leaving the app or an interruption while recording saves the part up to then;
  auto-lock is off during a countdown, a recording and processing.
- Recordings are Stray Scanner bundles, so the web app can process them too.

## Decisions that are yours

1. **Camera-only vs LiDAR as the main method.** Your measurements (no-LiDAR wins
   20-10 on rigid segments, distance 0.99x, r = 0.984; LiDAR fails silently at
   home) point to camera-only first. The app is LiDAR-first. Nobody has compared
   them on the same app recordings yet.
2. **Smoothing.** The web app averages each joint's depth over 9 frames (150 ms).
   You measured that this halves real joint speed (p99 1.78 vs 3.74 m/s). The app
   deliberately never smooths: impossible samples are dropped, missing ones are
   written as `nan`, never filled in, because 4-6 Hz tremor and freezing onset are
   the signal. So app and web app won't match frame for frame.
3. **Hand finger depth (2026-12-06), a departure from your hand profile.**
   On the first real hand recording (3.5b, hand at 0.32 m) Apple's depth map
   drew the open hand as a mitten: fingertips had LiDAR depth in only ~30% of
   frames, and only when the fist was closed, so the app measured a 53 mm
   "hand opening" against your pipeline's 131 mm. The app now puts every finger
   joint at the palm's depth (camera position from Apple's hand detector,
   found in ~100% of frames), and rejects palm readings that would make the
   palm >1.3x its usual size. Result on that recording: hand opening 135 mm
   vs your 131 mm, correlation 0.98, 6 mm median difference; palm length 75 mm
   in both. Cost: finger movement towards/away from the camera isn't measured.
   Your pipeline fills missing depth from nearby frames instead (it once put
   the thumb tip 22 cm from the index tip). Also: the diagnostics
   page has a note when Apple labels the hand as the other one. It is only a
   prompt to check: Apple was right on that recording (palm to the camera) but
   called a left hand right when its back faced the camera (2026-12-27, two
   recordings, nearly every frame).
   Note: `mediapipe==0.10.14` (requirements.txt) is no longer on PyPI for
   Python 3.9 on a Mac; 0.10.21 still has `mp.solutions` and ran your hand
   pipeline fine. Check it before the next Azure deploy.
4. **The hand, foot and posture tests were built (2026-11-26/27) following
   your profiles**; check they match what you intended (hand picked by side,
   a = right; the 25 cm / 0.8 m / 1.5 m limits; full-resolution models). None
   has been compared with your pipeline on a real recording of that test yet.
   SpinePose's CC-BY-NC licence rules out selling the app with it.
   Foot tests (2026-12-28): film the whole seated person; a close-up of a foot
   isn't recognised. Toes and heels skip the empty-room scan, whose 12 cm margin
   would drop a bare foot on the floor (yours is 5 cm). rtmlib's whole-picture
   fallback when no person is found was tried and rejected: on a close-up it put
   both feet on the one foot and lost the tapping toe. Your pipeline still has it.
   The person's box is now steady (median of the detections within 2 s). Yours
   re-draws it every 10 frames (det_frequency=10), which put a 6 Hz jump in the
   toe track and made one recording read 6.0 taps/s instead of 1.5; worth checking.
   Open: RTMW follows less than half of a lift where only the toes come up.
5. **`imu.csv` changed** (2026-11-26). It used to hold the camera's facing
   direction, which is why `sessiongeom.py` read every iPhone recording as
   landscape. New recordings hold gravity in Stray Scanner's layout and units
   (about -9.8 m/s² on y in portrait). Recordings made before that date will still
   be mis-oriented by the web app.
   Since 2026-12-27 auto-rotate also uses it: when no upright person is in
   view (hand and foot close-ups), the recording is turned by the phone's
   tilt. Older recordings' files are recognised and skipped.

## Measured, so far

On the repo's `example/sample_session.zip`, app vs web app on the same walk:
identical file names, headers, frame count and time column; joint positions
within a median of 2-3.5 cm on every joint. The app loses ~4% of frames where
the person is partly out of view (Apple's 2D detector reports only what it sees).
On real app recordings, sideways shake is down to 3.5-4 mm per frame (median) and
limb lengths vary 12-14%. **Not done:** anything against ground truth (tape
measure, known distances), and nothing on impaired movement or real tremor.

## Running and checking it

- Build/install: see `iOS/tools/README.md` and the commands in git history.
  Free developer account: the install expires every 7 days and needs a rebuild.
- Tests, before any deploy: `iOS/tools/tests/run_tests.sh` (181 checks, seconds)
  and `--regression` (the whole pipeline on the sample walk, ~1.5 min).
- Run the app's own pipeline on any Stray Scanner recording on a Mac:
  `iOS/tools/stray_to_session.py` + `iOS/tools/mac_runner/run.sh`.
- Developer builds can process a recording on the phone without tapping:
  put a `dev_commands.json` in the app's Documents (see `SessionStore.swift`).

## Known open problems

- Rest tremor through clothing (2026-12-30): wrists are steady to ~1 mm, but a
  plain black trouser knee flickers by ~10 mm. The Details page names such joints
  (`Unsteady`). An elbow on an arm pointing at the camera still picks up false
  distance changes (up to 2 cm while that hand shakes).
- The live preview assumes the phone is upright, so the live checks (and the
  crop suggestion) are weaker for sideways recordings.
- After the switch to the 2D detector, the right hip-to-knee length varied more
  on one August walk (57% -> 74%). Not investigated.
- A processed recording can be processed again (··· > Change test or crop): the
  raw depth is rebuilt from the depth PNGs (`DepthArchive`), sample for sample.
