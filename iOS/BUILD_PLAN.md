# LiDAR Gait-Analysis iPhone App — Handoff Doc

**For:** Continuing the project from the Mac.
**Owner:** Alex Wang (awparrot29), with Dad (jwang) assist. Family/research project — not VanEck.
**Date:** 2026-08-07 (this doc)  •  Original plan: 2026-08-05
**iOS-side status:** planning complete, code not started. Waiting on Mac + Alex's iPhone Pro.

---

## 1. Project goal

Replace the subjective MDS-UPDRS Part 3 neurologist gait exam with an **objective, at-home, weekly LiDAR-based gait measurement**. A Parkinson's patient records themselves walking on an iPhone Pro; the app captures LiDAR depth + Apple's on-device 3D body-pose model and emits per-joint angle/position time-series. Long-term aim: convince a trial clinic to add LiDAR capture to their protocol.

**Not a consumer app.** Distributed via TestFlight to researchers/patients. No App Store submission planned.

---

## 2. Existing web app (already shipped, keep as fallback + cross-check)

The web app is Phase 0. Phase 1 = native iPhone app (this doc).

| Thing | Where |
|---|---|
| GitHub repo (public) | `https://github.com/awparrot29/LiDAR` |
| Live deployment | `https://lidar-g4h0gnc8gngzftbw.westus3-01.azurewebsites.net` |
| Hosting | Azure App Service, region `westus3`, tier **Free F1** |
| Local source (Alex's Windows) | `C:\Users\<user>\!\lidar\LiDAR-Gait-Analysis\` |
| Prior build transcript | Claude session `49a4f6ed-84aa-451e-982e-d9a3f706af7e` (2026-08-02, 22 events) — pull via `session-history` skill |

**What the web app does:**
1. User records with Stray Scanner on an iPhone Pro (a separate app), which produces a ZIP: `rgb.mp4` + `depth/` 16-bit PNGs + `confidence/` + `camera_matrix.csv`.
2. Uploads the ZIP to the Flask app.
3. Backend runs MediaPipe (or RTMPose via `rtmlib` + ONNXRuntime — no PyTorch, F1 tier can't handle it) for 2D body-pose.
4. Maps 2D landmarks → 3D XYZ by looking up depth at each landmark's pixel using LiDAR depth + camera intrinsics (`pipelandmark.py`).
5. Computes per-frame joint angles (`calculateangle.py`) and detrends per-joint Z (`detrend.py`).
6. Emits 18 CSVs (12 joint XYZ + 6 angle time-series) + an MP4 3D skeleton movie (`visualize.py`).

**Why replace it with a native iOS app:** the browser can't touch phone sensors. The web app is downstream of Stray Scanner. Native iOS lets us drop Stray Scanner entirely, capture LiDAR ourselves in real time, and use Apple's own 3D pose model (which fuses LiDAR into the pose estimate more accurately than we can do post-hoc).

### 2a. How to publish / deploy the web app (in case you need to update it)

The app is deployed to Azure App Service. Two likely paths — check `az webapp show` output on the Mac to confirm which is configured:

**Option A: GitHub deployment (most likely, given the URL/naming)**
The Azure App Service is wired to auto-deploy on push to `main` of `github.com/awparrot29/LiDAR`. To publish:
```bash
git add . && git commit -m "..." && git push origin main
```
Then watch the deployment log:
```bash
az webapp log deployment show \
  --name lidar-g4h0gnc8gngzftbw \
  --resource-group <rg-name>
```

**Option B: Kudu zipdeploy (if GitHub trigger not wired)**
```bash
# From the repo root:
zip -r /tmp/lidar.zip . -x "*.git*" -x "__pycache__/*" -x ".venv/*"

# Get the publish creds:
az webapp deployment list-publishing-credentials \
  --name lidar-g4h0gnc8gngzftbw \
  --resource-group <rg-name>

# Push:
curl -X POST \
  -u "<publish-user>:<publish-pw>" \
  --data-binary @/tmp/lidar.zip \
  "https://lidar-g4h0gnc8gngzftbw.scm.westus3-01.azurewebsites.net/api/zipdeploy"
```

**Config sanity checks before deploy:**
```bash
az webapp config show --name lidar-g4h0gnc8gngzftbw --resource-group <rg>
# Expect: linuxFxVersion = "PYTHON|3.11" (or whichever Python was used)

az webapp config appsettings list --name lidar-g4h0gnc8gngzftbw --resource-group <rg>
# Startup command should point at gunicorn or a `startup.sh`
```

**F1 gotchas** (why the web app is limited):
- 60 min/day CPU budget total across all requests
- 1 GB RAM ceiling — MediaPipe is fine, PyTorch is not (hence RTMPose via ONNXRuntime, not PyTorch)
- App sleeps after 20 min idle; first request after wake takes 10-30s to spin back up
- No custom domains; only `*.azurewebsites.net`

**When you upgrade to Standard tier** (still likely $10-50/month depending on plan) — you'll get always-on, higher RAM, PyTorch feasible. Not needed unless the iOS-first strategy fails.

---

## 3. iPhone app plan

### 3a. Why go native

The browser can't touch the sensors. Going native buys:

1. **ARKit** streams `ARDepthData.depthMap` + `ARCamera.intrinsics` + `ARFrame.capturedImage` synchronized at 60 fps. Same four inputs Stray Scanner writes to disk, but live.
2. **Vision `VNDetectHumanBodyPose3DRequest`** (iOS 17+) returns **3D joint positions directly**, using the LiDAR camera. This *replaces* `pipelandmark.py` — Apple does the 2D-pose + depth-fusion for us, more accurately than MediaPipe+depth-lookup.
3. **On-device** — no upload, no server, participant video never leaves the phone. Meaningful for clinical use / IRB conversations.
4. **Real-time skeleton preview** — user sees the tracked skeleton overlaid on themselves while recording. Instant feedback that the capture is working.

### 3b. Tech stack

| Layer | Choice | Reason |
|---|---|---|
| Language | Swift 5.9+ | Native Apple |
| UI | SwiftUI + `UIViewRepresentable` bridge for the AR view | Modern, minimal boilerplate |
| AR / sensors | ARKit — `ARWorldTrackingConfiguration` with `sceneReconstruction = .mesh` and `frameSemantics = [.sceneDepth, .smoothedSceneDepth]` | LiDAR access |
| Pose | Vision — `VNDetectHumanBodyPose3DRequest` | On-device 3D pose fused with LiDAR |
| 3D playback | SceneKit for M1 (simpler, well-documented) → migrate to RealityKit later if we want AR-passthrough playback | Native scene graph |
| Charts | Swift Charts (iOS 16+) | Native, no deps |
| Video encode | AVFoundation `AVAssetWriter` | Native H.264 MP4 |
| Screen recording | ReplayKit | For sharing 3D-playback as MP4 |
| Sharing | `UIActivityViewController` | AirDrop / Files / email / iCloud |
| iOS target | **17.0+** | `VNDetectHumanBodyPose3DRequest` requires iOS 17 |
| Devices | iPhone Pro 12+ / iPad Pro 2020+ | LiDAR-only — non-negotiable |
| External deps | **None** if possible | Ship a lean binary; avoid CocoaPods/SwiftPM churn |

### 3c. App architecture — two-screen SwiftUI app

```
LidarGait/
├── LidarGaitApp.swift              @main, root ContentView
├── ContentView.swift               NavigationStack: Record + Sessions
├── Record/
│   ├── RecordView.swift            Live AR preview + record button + skeleton overlay
│   ├── ARSessionCoordinator.swift  ARSession delegate, frame capture pump
│   ├── FrameWriter.swift           rgb.mp4 + depth/ + confidence/ + camera_matrix.csv writer
│   └── PoseExtractor.swift         VNDetectHumanBodyPose3DRequest wrapper
├── Sessions/
│   ├── SessionListView.swift       Files-app browse of saved sessions
│   ├── SessionDetailView.swift     Charts + 3D playback + share button
│   ├── AngleCalculator.swift       Port of calculateangle.py
│   ├── Detrender.swift             Port of detrend.py
│   └── SkeletonPlaybackView.swift  SceneKit 3D bones-over-time
├── Model/
│   ├── Session.swift               Session bundle metadata
│   ├── Joint.swift                 Joint enum + connectivity graph
│   └── Frame.swift                 Per-frame XYZ array
└── LidarGaitTests/
    ├── AngleCalculatorTests.swift  Pure-math unit tests (Simulator-runnable)
    └── DetrenderTests.swift
```

**Screen 1 — Record**
- Full-screen AR camera preview (like the ARKit body-tracking sample)
- Live skeleton overlay (12 tracked joints, bones drawn between connected ones)
- Big red **Record** button. Second tap stops.
- HUD: elapsed time, frame count, "LiDAR OK" indicator, current depth-at-body
- On stop → session bundle written to `~/Documents/sessions/<timestamp>/`

**Screen 2 — Sessions**
- Table view of past sessions (name, date, duration, frame count)
- Tap a session:
  - **Charts tab:** joint angles over time (elbow / knee / hip, left+right), detrended Z per joint
  - **3D Playback tab:** SceneKit view, playhead scrubber, camera-follow toggle
  - **Share** button: exports CSVs zip OR the recorded 3D-playback MP4 (via ReplayKit)
- Swipe-delete on rows

### 3d. Port map — Python → Swift

| Python file (web app) | Swift equivalent | Notes |
|---|---|---|
| `pipelandmark.py` (MediaPipe pose + depth lookup) | `PoseExtractor.swift` | **Replaced entirely** by `VNDetectHumanBodyPose3DRequest` — Apple does the fusion |
| `pipelandmark_rtmpose.py` | (dropped) | Not needed; Vision 3D pose is better than either |
| `calculateangle.py` | `AngleCalculator.swift` | Direct port: acos-of-dot-product angle math. Return `.nan` (not `nil`) for degenerate cases — same NaN discipline as the web app's fix. |
| `detrend.py` | `Detrender.swift` | Polynomial fit degree 2, subtract fitted curve. Use Accelerate framework's `vDSP` for polyfit. |
| `visualize.py` (video overlay) | Inline in `RecordView.swift` | Overlay is live now, not post-hoc |
| `app.py` (Flask server + job queue) | (dropped) | No server. All local. |
| 3D skeleton movie generation | `SkeletonPlaybackView.swift` + ReplayKit | Native 3D + screen-record for MP4 output |

### 3e. Data flow

```
User taps Record
    ↓
ARSession starts (LiDAR on)
    ↓
Per ARFrame @ 60 fps:
    ├─ capturedImage (BGRA) → append to rgb.mp4 via AVAssetWriter
    ├─ sceneDepth.depthMap (Float32 meters) → convert to 16-bit mm → save depth/NNNNNN.png
    ├─ sceneDepth.confidenceMap → save confidence/NNNNNN.png
    ├─ camera.intrinsics → append row to camera_matrix.csv
    └─ VNDetectHumanBodyPose3DRequest → append XYZ landmarks to joints.csv
    ↓
User taps Stop
    ↓
Finalize AVAssetWriter, close CSVs, write session.json manifest
    ↓
Session bundle at ~/Documents/sessions/<timestamp>/
```

**Session bundle is Stray-Scanner-compatible** — same files, same names, same units. Big design win because:
- Alex can zip the bundle and upload to the existing Azure Flask app for cross-check
- Any downstream Python script that already knows the format works unchanged
- Direct comparison: Apple Vision 3D pose vs MediaPipe on identical footage

### 3f. Milestones (M1 → M7)

Each is a *working demo you can hand to Alex*. Ship after each.

**M1 — LiDAR feed proof-of-life** (target: 1 dev day)
- New Xcode project, iOS 17+, SwiftUI, single view.
- `ARWorldTrackingConfiguration` with `.sceneDepth` + `.smoothedSceneDepth` frame semantics.
- Show the raw camera preview with a colorized depth overlay in a corner.
- HUD text: "depth min/max/mean over current frame".
- Goal: prove LiDAR is streaming. If this fails on Alex's phone, the whole plan is dead.

**M2 — Vision 3D pose overlay** (target: 1 dev day)
- Add `VNDetectHumanBodyPose3DRequest` per-frame.
- Draw 12 joints + bones onto the AR view as an overlay.
- Confirm the skeleton tracks Alex correctly at various distances.
- No recording yet.

**M3 — Recording + session bundle write** (target: 2 dev days)
- Record button + stop button.
- `AVAssetWriter` pipeline for rgb.mp4.
- Per-frame writes: depth/NNNNNN.png (16-bit), confidence/NNNNNN.png, joints.csv row, camera_matrix.csv row.
- Write session.json manifest on stop.
- Verify bundle is byte-format-compatible with Stray Scanner by uploading to the existing Flask app.

**M4 — Session list + basic playback** (target: 1 dev day)
- Second screen: list of sessions from `~/Documents/sessions/`.
- Tap → detail view.
- Detail view v1: raw MP4 playback via `AVPlayerViewController`. No charts yet.

**M5 — Angle + detrend math + Swift Charts** (target: 2 dev days)
- Port `calculateangle.py` → `AngleCalculator.swift`.
- Port `detrend.py` → `Detrender.swift` (use `vDSP` polynomial fit).
- Unit tests for both against known input/output pairs from the web app.
- Detail view tab 1: Swift Charts of angles + detrended Z over time.

**M6 — SceneKit 3D playback** (target: 2 dev days)
- Detail view tab 2: SceneKit view showing bones-over-time.
- Playhead scrubber synchronized with time axis.
- Camera-follow toggle.
- Share button → ReplayKit → export playback as MP4.
- Cross-check: same session viewed on iOS vs downloaded to Mac and rendered via `visualize.py` from the web app.

**M7 — TestFlight** (target: 1 dev day + 1-2 days for Apple review)
- $99/yr Apple Developer Program enrollment (unless you want to stay on personal team + 7-day certs, which is fine for Alex alone but not for testers).
- Archive build in Xcode → upload to App Store Connect.
- Create TestFlight external group.
- Add first testers (Alex, Dad, whoever else the clinic wants to bring in).
- App Review for external TestFlight takes 24-48 hours typically for a small app.

**Total: ~10 dev days end-to-end**, assuming Alex + iPhone available for the field-testing milestones (M1, M2, M3, M6).

### 3g. Testing strategy

**Claude-verifiable on the Mac alone (no iPhone needed):**
- Compile: `xcodebuild build -scheme LidarGait -destination 'generic/platform=iOS'`
- Unit tests: `xcodebuild test -scheme LidarGait -destination 'platform=iOS Simulator,name=iPhone 15 Pro'`
- Static analysis: `swiftlint` (if installed)
- Simulator smoke test: app launches, UI navigates, share sheet appears (no real AR data)

**Requires Alex's iPhone Pro plugged in:**
- ARKit session actually starts and delivers depth data
- Vision 3D pose produces reasonable joint positions
- Session bundle written correctly to disk
- 3D playback renders faithfully
- Share via AirDrop actually works

**Cross-validation:**
- Record the same walk on Stray Scanner AND the new app in parallel
- Feed both bundles to the Azure Flask app
- Compare joint CSVs — expect close agreement; expect Apple Vision to be tighter than MediaPipe+depth-lookup
- If Apple Vision is more accurate (likely), the new app becomes the reference and the web app's role shrinks to "batch analysis / archive viewer"

### 3h. Dev environment setup (when Mac arrives)

**On the Mac:**
1. Install **Xcode 15+** from the Mac App Store (large download, do it first).
2. `git clone https://github.com/awparrot29/LiDAR` — the existing repo.
3. Create a new Xcode project **inside** the repo as `iOS/LidarGait/` (Swift, SwiftUI, iOS 17+ deployment target).
4. Sign in to Xcode with your Apple ID → creates a free personal team (7-day cert; fine for early dev on Alex's phone).
5. When ready for M7: enroll in **Apple Developer Program** ($99/yr) — enables TestFlight + 1-year certs.
6. Install Claude Code on the Mac: `curl -fsSL https://claude.ai/install.sh | bash` (or follow current install docs). Sign in with your Anthropic account.
7. Copy this doc into the repo as `iOS/BUILD_PLAN.md` so future sessions can find it without email hunting.

**On Alex's iPhone (must be Pro model with LiDAR):**
1. Settings → General → About → confirm iOS 17+ (upgrade if not).
2. Settings → Privacy & Security → Developer Mode → ON. Restart when prompted.
3. Trust your Mac when prompted after first USB connect.

**Claude's fast dev loop on the Mac:**
```bash
# Build + install to attached iPhone
xcodebuild -scheme LidarGait \
  -destination 'platform=iOS,name=Alex iPhone' \
  build install

# Read live logs from iPhone
xcrun devicectl device log stream --device <UDID>

# Or the older method:
idevicesyslog | grep LidarGait
```

### 3i. Open decisions to settle when you resume

1. **iOS 17 minimum, or drop to iOS 15 with fallback pose?** iOS 17 gives us `VNDetectHumanBodyPose3DRequest` (real 3D). Older iOS only gets 2D pose — we'd have to do the depth-lookup fusion ourselves like the web app. **Default: iOS 17.**
2. **RealityKit vs SceneKit for 3D playback?** RealityKit is modern but has a steeper learning curve. SceneKit is well-documented, easier to debug. **Default: SceneKit** for the first playback view; migrate to RealityKit if we want AR-passthrough playback later.
3. **Store sessions in Files app (user-visible) or app sandbox (hidden)?** **Default: Files app under "On My iPhone → LidarGait/"** — Alex can AirDrop bundles to a Mac for analysis without going through in-app share.
4. **Live upload to Azure backend, or manual export?** **Default: manual export first.** Add auto-upload later if useful for the clinical workflow.
5. **App Store submission, or TestFlight-only?** **Default: TestFlight-only** — this is a research tool, not a consumer app. TestFlight allows up to 10,000 external testers.

### 3j. What Claude can do alone vs needs Alex present

| Alone on the Mac | With Alex + his iPhone plugged in |
|---|---|
| Write all Swift code | Actually testing LiDAR capture |
| Build + unit-test the pure-math parts (Angle, Detrend) | Iterating on skeleton-overlay accuracy |
| Run in Simulator to verify UI/navigation | Cross-validating a real walk |
| Prepare TestFlight builds | Recording a session and confirming the bundle |
| Refactor, code review, docs | M1/M2/M3 field validation |

Plan pairing accordingly — "M5 Swift Charts" is fine at the coffee shop alone, "M2 skeleton overlay" wants Alex present.

---

## 4. Resume checklist when you sit down at the Mac

1. **Recover context.** You have three options; the first is the fastest:
   - **This file** (emailed to <owner email>, saved on Mac) — read top to bottom.
   - **Original private plan:** `C:\Users\<user>\.claude\private\alex_lidar_ios_plan.md` on the Windows box (copy across via USB or email).
   - **Session-history skill** on the Windows box to pull the 2026-08-02 web-app build transcript (SessionId `49a4f6ed-84aa-451e-982e-d9a3f706af7e`) for full backstory.
2. **Verify Alex's iPhone:** iOS 17+, LiDAR-capable (any iPhone Pro from 12 Pro onward). If not, stop — buy a new phone before continuing.
3. **Install Xcode 15+ on the Mac.** Sign in with your Apple ID.
4. **Start M1 first.** Scaffold a fresh Xcode project, prove the LiDAR feed works with a colorized-depth overlay. This is <1 day and it de-risks the whole plan. If ARKit can't stream depth on Alex's phone for whatever reason, we need to know before writing any of the rest of the code.
5. **Proceed M2 → M7.** Each milestone is a working app. Sideload to Alex's phone via USB after each. Move to TestFlight at M7.

---

## 5. Files-and-URLs quick-reference card

| Kind | Value |
|---|---|
| Web-app GitHub repo | `https://github.com/awparrot29/LiDAR` |
| Web-app live URL | `https://lidar-g4h0gnc8gngzftbw.westus3-01.azurewebsites.net` |
| Web-app hosting | Azure App Service, region `westus3`, tier `F1` |
| Web-app local source (Alex's Windows) | `C:\Users\<user>\!\lidar\LiDAR-Gait-Analysis\` |
| iOS project (planned) | `iOS/LidarGait/` inside the same GitHub repo |
| Original plan (Windows box) | `C:\Users\<user>\.claude\private\alex_lidar_ios_plan.md` |
| This handoff doc (Windows box) | `C:\Users\<user>\.claude\private\alex_lidar_ios_handoff_2026_08_07.md` |
| Web-app build transcript SessionId | `49a4f6ed-84aa-451e-982e-d9a3f706af7e` (2026-08-02) |
| iOS-app plan memory pointer | `[[project_alex_lidar_ios_app]]` (in corporate-memory personal side) |
| Clinical purpose reference | MDS-UPDRS Part 3, at-home weekly LiDAR gait measurement |

---

## 6. Things to remember I might forget

- **iPhone LiDAR is only on Pro models.** 12 Pro, 13 Pro, 14 Pro, 15 Pro, 16 Pro (and Pro Max variants), plus iPad Pro 2020+. Regular iPhones don't have it.
- **`VNDetectHumanBodyPose3DRequest` is iOS 17+.** Not 16. Not 15. If we drop to iOS 15/16 we lose the 3D pose model and have to do MediaPipe-style fusion ourselves — that's a step backwards from what we already have in the web app, so don't do it.
- **Session bundle format = Stray-Scanner-compatible.** Every design choice about file names, formats, units is anchored to this. If you're tempted to "clean it up" — don't. The compat is a feature.
- **NaN discipline for angles.** When three joints are collinear, the angle is undefined. Return `.nan`, not `0`, not `nil`. Same rule the web app landed on after a bug hunt.
- **Not a VanEck project.** Don't accidentally push code to any VanEck repo or reference VanEck infrastructure. Keep this on `awparrot29` and personal Apple ID.
- **Alex is a minor.** IRB/privacy considerations apply if this ever touches real patients. TestFlight-only + on-device processing helps but isn't sufficient for a real clinical study — that's a later problem.
