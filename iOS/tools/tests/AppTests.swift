// Automated tests for the app's pipeline code, run on the Mac:
//
//     iOS/tools/tests/run_tests.sh               # unit tests, a few seconds
//     iOS/tools/tests/run_tests.sh --regression  # + the full pipeline on example/sample_session.zip
//
// They compile the app's own sources (as Mac Catalyst, like mac_runner) rather
// than copies, so a failure here is a failure in the code the phone runs.
// Plain assertions instead of XCTest: the project has no test target, and this
// runs anywhere Xcode is installed, without a simulator.
import Foundation
import CoreGraphics
import ImageIO
import simd

var failures: [String] = []
var passed = 0

func check(_ condition: @autoclosure () -> Bool, _ message: String,
           file: String = #fileID, line: Int = #line) {
    if condition() { passed += 1 } else { failures.append("\(file):\(line)  \(message)") }
}

func near(_ a: Float, _ b: Float, _ tolerance: Float = 1e-4) -> Bool { abs(a - b) <= tolerance }

func temporarySession(_ test: MDSTest = .gait) throws -> Session {
    let url = FileManager.default.temporaryDirectory
        .appendingPathComponent("lidargait-tests-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    return Session(id: url.lastPathComponent, url: url, startedAt: Date(), duration: 1,
                   frameCount: 4, frameRate: 60, processedAt: Date(), test: test)
}

// MARK: - Angles (port of calculateangle.py)

func testAngles() {
    let o = SIMD3<Float>(0, 0, 0)
    check(near(AngleCalculator.degrees(a: [1, 0, 0], vertex: o, c: [0, 1, 0]), 90), "right angle is 90 degrees")
    check(near(AngleCalculator.degrees(a: [1, 0, 0], vertex: o, c: [-1, 0, 0]), 180), "straight limb is 180 degrees")
    check(near(AngleCalculator.degrees(a: [1, 0, 0], vertex: o, c: [1, 1, 0]), 45), "45 degrees")
    check(AngleCalculator.degrees(a: [1, 1, 1], vertex: [1, 1, 1], c: [1, 1, 1]).isNaN,
          "a zero-length limb gives NaN, not a made-up angle")
}

// MARK: - Detrending (port of detrend.py)

func testDetrend() {
    let n = 300, fps = 60.0
    let t = (0..<n).map { Double($0) / fps }
    let drift = t.map { Float(3.0 - 0.5 * $0 + 0.02 * $0 * $0) }
    let residual = Detrender.detrend(drift, frameRate: fps)
    check(residual.allSatisfy { abs($0) < 1e-3 }, "a pure quadratic drift detrends to ~0")

    let wave = t.map { Float(0.05 * sin(2 * .pi * 1.0 * $0)) }
    let mixed = zip(drift, wave).map(+)
    let out = Detrender.detrend(mixed, frameRate: fps)
    let error = zip(out, wave).map { abs($0 - $1) }.max() ?? 1
    check(error < 0.01, "drift + 1 Hz gait wave leaves the wave (max error \(error))")

    var gappy = mixed
    gappy[100] = .nan
    let g = Detrender.detrend(gappy, frameRate: fps)
    check(g[100].isNaN && g[99].isFinite, "a NaN sample stays NaN and doesn't poison the rest")
}

// MARK: - MDS-UPDRS tests and file names (the web app's csvout.py rules)

func testNaming() {
    // The web app's app.py TEST_TO_KIND, copied: every id, and which pipeline
    // measures it ("hand" -> hand, toe_tap/foot -> foot (RTMW), spine -> spine
    // (SpinePose), torso/rest_tremor -> body).
    let webKinds: [String: String] = [
        "3.4a": "hand", "3.4b": "hand", "3.5a": "hand", "3.5b": "hand", "3.6a": "hand", "3.6b": "hand",
        "3.7a": "toe_tap", "3.7b": "toe_tap", "3.8a": "foot", "3.8b": "foot",
        "3.9": "torso", "3.10": "torso", "3.11": "torso", "3.12": "torso", "3.13": "spine",
        "3.15a": "hand", "3.15b": "hand", "3.16a": "hand", "3.16b": "hand", "3.17": "rest_tremor"]
    check(Set(MDSTest.allCases.map(\.rawValue)) == Set(webKinds.keys), "all 20 of the web app's test ids, no others")
    for test in MDSTest.allCases {
        let web = webKinds[test.rawValue] ?? "?"
        switch test.kind {
        case .hand(let right):
            check(web == "hand" && right == test.rawValue.hasSuffix("a"), "\(test.rawValue): hand, a = right hand")
        case .foot(let toeTap):
            check(web == (toeTap ? "toe_tap" : "foot"), "\(test.rawValue): foot pipeline, \(web) profile")
        case .body:
            check(["torso", "rest_tremor"].contains(web), "\(test.rawValue): whole-body pipeline (web: \(web))")
        case .spine:
            check(web == "spine", "\(test.rawValue): spine pipeline (SpinePose)")
        case .notOnPhone:
            check(false, "\(test.rawValue): every test is on the phone now")
        }
    }
    check(MDSTest.groups.flatMap(\.tests).count == 20, "the picker lists every test once")
    check(HandJoint.allCases.count == 21 && HandAngle.all.count == 15 && HandJoint.bones.count == 21,
          "hand profile: 21 landmarks, 15 angles, 21 bones, as profiles.py")
    check(HandJoint.indexTip.fileStem(.fingerTapRight) == "3.4a_index_tip", "hand file name like the web app's")
    check(HandAngle.all[4].fileStem(.posturalTremorLeft) == "3.15b_index_PIP_angle", "hand angle file name")
    // profiles.py TOE_TAP_* and FOOT_*.
    check(FootProfile.toeTap.joints.count == 10 && FootProfile.toeTap.bones.count == 10 && FootProfile.toeTap.angles.count == 2
          && FootProfile.toeTap.maxDepthExtent == 0.8, "toe-tap profile: 10 landmarks, 10 bones, 2 angles, 0.8 m")
    check(FootProfile.foot.joints.count == 18 && FootProfile.foot.bones.count == 20 && FootProfile.foot.angles.count == 8
          && FootProfile.foot.maxDepthExtent == 1.5, "foot profile: 18 landmarks, 20 bones, 8 angles, 1.5 m")
    check(FootJoint.allCases.allSatisfy { $0.cocoIndex == 5 + FootJoint.allCases.firstIndex(of: $0)! },
          "foot landmarks are COCO-WholeBody 5-22 in order")
    check(FootJoint.rightBigToe.fileStem(.toeTapRight) == "3.7a_right_big_toe", "foot file name like the web app's")
    check(FootProfile.dorsiflexion[0].fileStem(.legAgilityLeft) == "3.8b_left_ankle_dorsiflexion_angle", "foot angle file name")
    // profiles.py SPINE_*.
    check(SpineProfile.spine.joints.count == 14 && SpineProfile.spine.bones.count == 17 && SpineProfile.spine.angles.count == 6
          && SpineProfile.spine.maxDepthExtent == 1.5, "spine profile: 14 landmarks, 17 bones, 6 angles, 1.5 m")
    check(SpineJoint.allCases.map(\.modelIndex) == [5, 6, 11, 12, 13, 14, 19, 26, 27, 28, 29, 30, 18, 17],
          "spine landmarks at SpinePose's indices")
    check(SpineJoint.spine03.fileStem(.posture) == "3.13_spine_03", "spine file name like the web app's")
    check(SpineProfile.spine.angles[1].fileStem(.posture) == "3.13_upper_thoracic_angle", "spine angle file name")
    // Charts and figure data: the web app's angles and *_TRACES for each kind.
    if #available(macOS 14.0, iOS 17.0, *) {
        func blank<J>(_ profile: KeypointProfile<J>) -> FigureSeries {
            FigureSeries(keypoints: KeypointSeries(profile: profile, positions: [:], frameCount: 3, frameRate: 60))
        }
        let toe = blank(FootProfile.toeTap), foot = blank(FootProfile.foot), spine = blank(SpineProfile.spine)
        check(toe.angles.count == 2 && toe.traces.map { toe.names[$0] } == ["left big toe", "right big toe", "left heel", "right heel"],
              "toe-tap charts: 2 angles, TOE_TAP_TRACES")
        check(foot.angles.count == 8 && foot.traces.count == 6, "foot charts: 8 angles, FOOT_TRACES")
        check(spine.angles.count == 6 && spine.traces.map { spine.names[$0] } == ["head", "neck", "spine 03", "hip"],
              "spine charts: 6 angles, SPINE_TRACES")
        let hand = FigureSeries(hand: HandSeries(positions: [:], frameCount: 3, frameRate: 60))
        check(hand.angles.count == 15 && hand.traces.count == 6 && hand.centreName == "wrist", "hand charts: 15 angles, HAND_TRACES")
        let gait = FigureSeries(gait: GaitSeries.empty)
        check(gait.angles.count == 6 && gait.traces.count == 4 && gait.bones.count == Joint.bones.count, "gait charts: 6 angles, TORSO_TRACES")
        let right = FigureSeries.angles([[SIMD3(1, 0, 1)], [SIMD3(0, 0, 1)], [SIMD3(0, 1, 1)]], a: 0, v: 1, c: 2, count: 1)
        check(abs(right[0] - 90) < 0.01, "angle from positions: a right angle is 90 degrees")
    }
    if #available(macOS 14.0, iOS 17.0, *) {
        let b = WholeBodyPose.box(around: [.init(x: 0, y: 0, score: 1), .init(x: 100, y: 200, score: 1)])!
        check(abs(b.midX - 50) < 1e-6 && abs(b.midY - 100) < 1e-6 && abs(b.width - 125) < 1e-6 && abs(b.height - 250) < 1e-6,
              "person box from keypoints grows 1.25x about its centre (rtmlib pose_to_bbox)")
    }
    check(MDSTest.gait.label == "3.10 · Gait", "label matches the web app's dropdown")
    check(Joint.leftKnee.fileStem(.gait) == "3.10_left_knee", "joint file stem")
    check(Joint.rightAnkle.fileStem(.arising) == "3.9_right_ankle", "file stem follows the session's test")
    let knee = AngleJoint.all.first { $0.vertex == .leftKnee }!
    check(knee.fileStem(.freezing) == "3.11_left_knee_angle", "angle file stem")
    let stems = Joint.allCases.map { $0.fileStem(.gait) } + AngleJoint.all.map { $0.fileStem(.gait) }
    check(stems.count == 18 && Set(stems).count == 18, "18 distinct files, as the web app writes")
    check(stems.allSatisfy { !$0.contains(" ") }, "no spaces in file names (csvout rule 2)")
}

// MARK: - CSV writing and reading

func testCSVRoundTrip() throws {
    let session = try temporarySession(.postural)
    defer { try? FileManager.default.removeItem(at: session.url) }
    var positions: [Joint: [SIMD3<Float>]] = [:]
    var angles: [Joint: [Float]] = [:]
    for (k, joint) in Joint.allCases.enumerated() {
        positions[joint] = (0..<4).map { i in SIMD3<Float>(Float(k), Float(i) * 0.25, 2 + Float(i) * 0.001) }
    }
    positions[.rightAnkle]![2] = SIMD3<Float>(repeating: .nan)        // a gap stays a gap
    for spec in AngleJoint.all { angles[spec.vertex] = [170, 165.5, .nan, 160.25] }

    try SessionProcessor().writeCSVs(session: session, positions: positions, angles: angles,
                                     visionPositions: [:], frameRate: 60, test: .postural)

    let knee = try String(contentsOf: session.dataDir.appendingPathComponent("3.12_left_knee.csv"), encoding: .utf8)
    let lines = knee.split(separator: "\n")
    check(lines.first == "time_s,x_m,y_m,z_m", "point header matches csvout (got \(lines.first ?? "nil"))")
    check(lines.count == 5, "header + one row per frame")
    check(lines[2].hasPrefix("0.01667,"), "time = frame / fps, %.5f (got \(lines[2]))")
    let angle = try String(contentsOf: session.dataDir.appendingPathComponent("3.12_left_knee_angle.csv"), encoding: .utf8)
    check(angle.hasPrefix("time_s,angle_deg\n"), "angle header matches csvout")
    let ankle = try String(contentsOf: session.dataDir.appendingPathComponent("3.12_right_ankle.csv"), encoding: .utf8)
    check(ankle.split(separator: "\n")[3].hasSuffix("nan,nan,nan"), "a missing joint is written as nan, never filled in")

    guard let series = GaitSeries.load(session: session, frameRate: 60) else {
        return check(false, "the app can read back what it wrote")
    }
    var worst: Float = 0
    for joint in Joint.allCases {
        for (p, q) in zip(positions[joint]!, series.positions[joint]!) where p.x.isFinite {
            worst = max(worst, simd_length(p - q))
        }
    }
    check(worst < 1e-5, "positions round-trip (worst \(worst) m)")
    check(series.positions[.rightAnkle]![2].x.isNaN, "the gap reads back as NaN")
    check(near(series.angles[.leftKnee]![3], 160.25), "angles round-trip")
}

func testLegacyCSVsStillOpen() throws {
    // Sessions processed before 2026-11-25 have `left knee.csv`, no header, no time.
    let session = try temporarySession()
    defer { try? FileManager.default.removeItem(at: session.url) }
    try FileManager.default.createDirectory(at: session.dataDir, withIntermediateDirectories: true)
    for joint in Joint.allCases {
        try "0.1,0.2,2.0\n0.1,0.2,1.9\nnan,nan,nan".write(
            to: session.dataDir.appendingPathComponent("\(joint.csvName).csv"), atomically: true, encoding: .utf8)
    }
    for spec in AngleJoint.all {
        try "170.0\n171.0\nnan".write(
            to: session.dataDir.appendingPathComponent("\(spec.csvName).csv"), atomically: true, encoding: .utf8)
    }
    let series = GaitSeries.load(session: session, frameRate: 60)
    check(series?.frameCount == 3, "old-format session opens with all 3 frames")
    check(series.map { near($0.positions[.leftKnee]![1].z, 1.9) } == true, "old-format values read correctly")
    check(series.map { near($0.angles[.rightHip]![1], 171) } == true, "old-format angles read correctly")
}

// MARK: - Manifests from recordings already on the phone

func testOldManifestsDecode() throws {
    // A real manifest from 2026-08-30, written before several fields existed.
    let here = URL(fileURLWithPath: CommandLine.arguments[1])
    let data = try Data(contentsOf: here.appendingPathComponent("fixtures/manifest_2026-08-30.json"))
    let decoder = JSONDecoder()
    decoder.dateDecodingStrategy = .iso8601
    do {
        let m = try decoder.decode(SessionManifest.self, from: data)
        check(m.test == .gait, "a session from before the picker counts as 3.10 Gait")
        check(m.testID == nil && m.captureWarning == nil, "new fields are absent, not invented")
        check(m.resolvedFrames == 296 && m.hasBackground, "existing fields still read")
        check(m.gapSamples == 0 && m.prunedJointsByName.isEmpty, "fields missing from old files take their defaults")
        check(m.resolvedFramesCounted == nil, "a manifest that has resolvedFrames counts as counted")
    } catch {
        check(false, "an Aug-30 manifest must still decode: \(error)")
    }
}

func testManifestWithoutTrackedCount() throws {
    // The very first recordings predate resolvedFrames: 0 must not read as "nothing tracked".
    let json = #"{"id":"old","startedAt":"2026-08-30T18:41:25Z","duration":5,"frameCount":300,"frameRate":30,"#
        + #""depthWidth":256,"depthHeight":192,"rgbWidth":1920,"rgbHeight":1440,"fx":1,"fy":1,"cx":1,"cy":1,"#
        + #""processedAt":"2026-08-30T18:42:00Z"}"#
    let decoder = JSONDecoder(); decoder.dateDecodingStrategy = .iso8601
    let m = try decoder.decode(SessionManifest.self, from: Data(json.utf8))
    check(m.resolvedFramesCounted == false, "missing tracked count is flagged as not counted")
    check(m.depthScale == 1 && !m.hasBackground && m.depthMapping == .rotate90CW, "earliest manifest takes defaults")
}

// MARK: - Teleport check

/// A plausible standing adult, 2 m from the camera.
func standingSkeleton(at offset: SIMD3<Float>) -> [Joint: SIMD3<Float>] {
    let p: [Joint: SIMD3<Float>] = [
        .leftShoulder: [-0.20, -0.45, 2.0], .rightShoulder: [0.20, -0.45, 2.0],
        .leftElbow: [-0.25, -0.18, 2.0],    .rightElbow: [0.25, -0.18, 2.0],
        .leftWrist: [-0.27, 0.05, 2.0],     .rightWrist: [0.27, 0.05, 2.0],
        .leftHip: [-0.12, 0.05, 2.0],       .rightHip: [0.12, 0.05, 2.0],
        .leftKnee: [-0.12, 0.47, 2.0],      .rightKnee: [0.12, 0.47, 2.0],
        .leftAnkle: [-0.12, 0.87, 2.0],     .rightAnkle: [0.12, 0.87, 2.0]]
    return p.mapValues { $0 + offset }
}

func testTeleportCannotLockOut() {
    let v = PoseValidator()
    let here = standingSkeleton(at: .zero)
    check(v.reject(positions: here, confidence: 1, previousCentre: nil) == nil,
          "the test skeleton passes the other checks")
    let stale = v.centre(of: standingSkeleton(at: [-0.9, 0, 0.8]))
    // 1.2 m from a reference taken one frame ago: the detector jumped.
    if case .teleported = v.reject(positions: here, confidence: 1, previousCentre: stale,
                                   secondsSincePrevious: 1.0 / 60) {} else {
        check(false, "a 1.2 m jump within one frame is rejected")
    }
    // Same distance, but the reference is 0.2 s old: 2026-11-25's phone run
    // rejected 209 frames in a row here and resumed only when the subject
    // walked back near the stale spot (replay: old rule 3.6 s, new 0.2 s).
    check(v.reject(positions: here, confidence: 1, previousCentre: stale,
                   secondsSincePrevious: 0.2) == nil,
          "a stale reference can't lock the subject out")
}

// MARK: - Joint positions keep sub-pixel precision

func testUnprojectIsSubPixel() {
    var m = SessionManifest(id: "t", startedAt: Date(), duration: 1, frameCount: 1, frameRate: 60,
                            depthWidth: 256, depthHeight: 192, rgbWidth: 1920, rgbHeight: 1440,
                            fx: 1338, fy: 1338, cx: 960, cy: 720, processedAt: nil)
    m.depthMapping = .rotate90CW
    let g = FrameGeometry(manifest: m)
    // Two landmarks a third of a depth pixel apart, at 2 m.
    let a = g.unproject(CGPoint(x: 0.5, y: 0.5), z: 2)
    let b = g.unproject(CGPoint(x: 0.5 + 1.0 / (3 * Double(g.width)), y: 0.5), z: 2)
    let step = abs(b.x - a.x) * 1000
    // Rounded to the grid these were 0 mm apart or a whole pixel (~11 mm):
    // the stop-start staircase that made the figure tremble (2026-11-25).
    check(step > 2 && step < 6, "a third of a pixel moves the joint ~4 mm, not 0 or 11 (got \(step) mm)")
    check(near(a.z, 2), "depth is passed through")
}

// MARK: - Crop

func testCropSuggestion() throws {
    // A 9 s walk at 60 fps, checked every 6 frames: nobody in view for 2 s,
    // a good stretch to 6 s with a 0.3 s dropout, then too close.
    var samples: [LiveQualitySample] = []
    for frame in stride(from: 0, to: 540, by: 6) {
        let t = Double(frame) / 60
        switch t {
        case ..<2:           samples.append(.init(frame: frame, jointsInView: 0, distance: nil, status: .noBody))
        case 4.0..<4.3:      samples.append(.init(frame: frame, jointsInView: 9, distance: 2.0, status: .ok))
        case ..<6:           samples.append(.init(frame: frame, jointsInView: 12, distance: Float(3.0 - (t - 2) * 0.4), status: .ok))
        default:             samples.append(.init(frame: frame, jointsInView: 7, distance: 0.8, status: .tooClose))
        }
    }
    let r = CropSuggestion.suggest(samples, frameCount: 540, frameRate: 60)
    check(r != nil, "a walk with a good middle gets a suggestion")
    if let r {
        check(abs(r.lowerBound - 120) <= 8, "crop starts when the whole body comes into view, ~2 s (got \(r.lowerBound))")
        check(abs(r.upperBound - 360) <= 10, "crop ends before the person gets too close, ~6 s (got \(r.upperBound))")
    }
    // A long dropout splits the walk; the longer part wins.
    let split = samples.map { s -> LiveQualitySample in
        var s = s; if (240..<300).contains(s.frame) { s.status = .rejected }; return s }
    let r2 = CropSuggestion.suggest(split, frameCount: 540, frameRate: 60)
    // Good 2.0-3.9 s (114 frames) beats good 5.0-6.0 s (54 frames).
    check(r2.map { abs($0.lowerBound - 120) <= 8 && $0.upperBound <= 250 } == true,
          "a 1 s dropout splits it and the longer stretch is kept (got \(String(describing: r2)))")
    // Distance is not a condition (2026-11-26): close but whole body in view is kept...
    let close = samples.map { s -> LiveQualitySample in var s = s; s.distance = 0.7; return s }
    check(CropSuggestion.suggest(close, frameCount: 540, frameRate: 60) == r, "being close alone doesn't shorten the crop")
    let closeWhole = LiveQualitySample(frame: 0, jointsInView: 12, distance: 0.7, status: .tooClose)
    check(CropSuggestion.isGood(closeWhole), "too close but the whole body in view counts as good")
    // ...but part of the body out of view throughout leaves nothing to suggest.
    let partial = samples.map { s -> LiveQualitySample in var s = s; s.jointsInView = 10; return s }
    check(CropSuggestion.suggest(partial, frameCount: 540, frameRate: 60) == nil, "no stretch with the whole body means no suggestion")

    // Rotation: 0 is the portrait recording as before; each turn moves Vision's
    // orientation and the depth alignment together.
    check(RecordingRotation.mapping(0) == .rotate90CW && RecordingRotation.orientation(0) == .right, "no rotation = as recorded")
    check(RecordingRotation.mapping(2) == .rotate90CCW && RecordingRotation.orientation(2) == .left, "half turn")
    check(RecordingRotation.mapping(-1) == RecordingRotation.mapping(3), "turn counts wrap")
    var rm = SessionManifest(id: "t", startedAt: Date(), duration: 1, frameCount: 1, frameRate: 60,
                             depthWidth: 256, depthHeight: 192, rgbWidth: 1920, rgbHeight: 1440,
                             fx: 1, fy: 1, cx: 1, cy: 1, processedAt: nil)
    check(rm.rotation == 0, "no rotation saved = 0"); rm.rotationQuarterTurns = 5
    check(rm.rotation == 1, "saved rotation is normalized")
    check(CropSuggestion.suggest([], frameCount: 540, frameRate: 60) == nil, "no live checks means no suggestion")

    // live_quality.csv round trip.
    let session = try temporarySession()
    defer { try? FileManager.default.removeItem(at: session.url) }
    try LiveQualitySample.write(samples, to: session.url)
    check(LiveQualitySample.read(from: session.url) == samples.map { s -> LiveQualitySample in
        var s = s; s.distance = s.distance.map { (($0 * 1000).rounded()) / 1000 }; return s },
          "live_quality.csv reads back what was written")

    // The crop is saved in the manifest and clamps to the recording.
    var m = SessionManifest(id: "t", startedAt: Date(), duration: 9, frameCount: 540, frameRate: 60,
                            depthWidth: 256, depthHeight: 192, rgbWidth: 1920, rgbHeight: 1440,
                            fx: 1, fy: 1, cx: 1, cy: 1, processedAt: nil)
    check(m.processedRange == 0..<540, "no crop means the whole recording")
    m.trimStart = 120; m.trimEnd = 9999
    check(m.processedRange == 120..<540, "a crop past the end is clamped")
    let enc = JSONEncoder(); enc.dateEncodingStrategy = .iso8601
    let dec = JSONDecoder(); dec.dateDecodingStrategy = .iso8601
    let back = try dec.decode(SessionManifest.self, from: enc.encode(m))
    check(back.trimStart == 120 && back.trimEnd == 9999, "crop fields survive saving and loading")
}

// MARK: - imu.csv gravity (Stray Scanner layout)

func testDeviceGravity() {
    func pose(_ c0: SIMD3<Float>, _ c1: SIMD3<Float>, _ c2: SIMD3<Float>) -> simd_float4x4 {
        simd_float4x4(SIMD4(c0, 0), SIMD4(c1, 0), SIMD4(c2, 0), SIMD4(0, 0, 0, 1))
    }
    // Upright portrait, looking level: camera x (phone's top-to-bottom) points
    // down, camera z (out of the screen) points back at the person holding it.
    let portrait = DeviceGravity.accelerometer(cameraTransform: pose([0, -1, 0], [1, 0, 0], [0, 0, 1]))
    check(near(portrait.y, -9.80665, 1e-3) && abs(portrait.x) < 1e-4 && abs(portrait.z) < 1e-4,
          "upright portrait reads -9.8 on y, like Stray Scanner (got \(portrait))")
    // Sideways, top of the phone to the left: camera x points right.
    let landscape = DeviceGravity.accelerometer(cameraTransform: pose([1, 0, 0], [0, 1, 0], [0, 0, 1]))
    check(abs(landscape.x) > 9 && abs(landscape.y) < 1e-3,
          "sideways puts gravity on x, so the web app reads it as landscape (got \(landscape))")
    // Aimed 30 degrees down in portrait, like the 2026-11-25 walks: the top
    // tips forward and the screen faces up and back, so gravity is mostly on
    // y with some on -z (those recordings' camera z had y = +0.27...+0.47).
    let a = Float.pi / 6
    let tilted = DeviceGravity.accelerometer(cameraTransform:
        pose([0, -cos(a), sin(a)], [1, 0, 0], [0, sin(a), cos(a)]))
    check(abs(tilted.y) > abs(tilted.x) && tilted.z < 0, "tilted portrait still reads as portrait (got \(tilted))")
}

/// Which way up the phone was, from imu.csv, when no person is in view.
func testRotationFromTilt() {
    let app = "timestamp, a_x, a_y, a_z\n", stray = "timestamp, a_x, a_y, a_z, alpha_x, alpha_y, alpha_z\n"
    func turns(_ text: String) -> Int? { DeviceGravity.quarterTurns(imuCSV: text) }
    check(turns(stray + "1, -0.8467, 0.0151, -0.5360, 0, 0, 0") == 3, "Stray Scanner 42ff40d907 (sideways hand) turns 3")
    check(turns(app + "1, 9.60, 0.00, -1.99") == 1, "the 2026-11-26 hand recording (other side) turns 1")
    check(turns(app + "1, 0.1, -9.5, -2.0") == 0, "upright portrait turns 0")
    check(turns(app + "1, 0.1, 9.5, -2.0") == 2, "upside down turns 2")
    check(turns(app + "1, 0.95, 0.27, 0.13") == nil, "a pre-fix recording's facing direction is not used")
    check(turns(app + "1, 0.5, -0.8, -9.7") == nil, "a phone lying flat can't tell")
    check(turns(app + "1, 6.9, -6.9, 0.5") == nil, "halfway between two orientations can't tell")
    check(turns(app + "1, 0, -9.8, 0\n2, 30, 2, 5\n3, 0, -9.8, 0") == 0, "a knock doesn't change the answer")
    check(turns("") == nil && turns(app) == nil && turns("nonsense") == nil, "an empty or odd file is skipped")
}

// MARK: - Foot tests' own rules

func testFootRules() {
    for id in ["3.4a", "3.7a", "3.8b", "3.13", "3.15b"] {
        check(!CropSuggestion.applies(to: MDSTest(rawValue: id)!), "\(id) is not cropped to 'whole body in view'")
    }
    for id in ["3.9", "3.10"] {
        check(CropSuggestion.applies(to: MDSTest(rawValue: id)!), "\(id) still is")
    }
    for test in MDSTest.allCases {
        let g = test.guide, all = ([g.summary] + g.steps + g.camera).joined(separator: " ").lowercased()
        check(!g.steps.isEmpty && !g.camera.isEmpty, "\(test.rawValue) says what to do and how to film it")
        let other = test.side == "right" ? " left " : " right "
        check(test.side == nil || !all.contains(other), "\(test.rawValue) doesn't mention the other side")
    }
    let listed = MDSTest.families.flatMap(\.tests)
    check(listed.count == 13 && Set(listed.flatMap { $0 }) == Set(MDSTest.allCases), "every test is in the menu, sides paired (\(listed.count))")
    check(MDSTest.postural.guide.safety != nil, "the pull test warns about falling")
    let toe = FootProfile.toeTap, leg = FootProfile.foot
    check(toe.onFloor.count == 6 && toe.onFloor == leg.onFloor, "toes and heels skip the empty-room scan")
    check(!toe.onFloor.contains(.leftAnkle) && !toe.onFloor.contains(.rightKnee), "ankles and knees don't")
}

func testSteadyBox() {
    func r(_ x: CGFloat) -> CGRect { CGRect(x: x, y: 0, width: 100, height: 200) }
    var m = (0..<20).map { (frame: 30 + $0 * 10, box: r(50)) }
    m[7].box = r(400)   // one bad detection
    let still = SteadyBox(m, window: 120)
    check(still.box(at: 29) == nil, "no box before the person appears")
    check((30..<260).allSatisfy { still.box(at: $0) == r(50) }, "one bad detection doesn't move the box")
    let walk = SteadyBox((0..<60).map { (frame: $0 * 10, box: r(CGFloat($0) * 10)) }, window: 120)
    check(abs((walk.box(at: 305)?.minX ?? 0) - 305) < 1, "the box follows someone who moves")
    check(SteadyBox([], window: 120).box(at: 5) == nil, "nobody found, no box")
}

// MARK: - Loose clothing and cropped bodies

func testSurfaceDepth() {
    // A sleeve sloping 12 mm per pixel across and 5 down.
    func patch(_ extra: (Int, Int) -> Int = { _, _ in 0 }) -> [FrameGeometry.Sample] {
        var s: [FrameGeometry.Sample] = []
        for y in -2...2 { for x in -2...2 {
            s.append(.init(dx: Float(x), dy: Float(y), mm: UInt16(1300 + 12 * x + 5 * y + extra(x, y))))
        } }
        return s.sorted { $0.mm < $1.mm }
    }
    check(abs(FrameGeometry.surface(patch(), x: 0, y: 0) - 1300) < 1, "depth at the point itself on a slope")
    check(abs(FrameGeometry.surface(patch(), x: 0.4, y: 0) - 1304.8) < 1, "and between pixels, without a step")
    let wall = FrameGeometry.surface(patch { x, _ in x == 2 ? 95 : 0 }, x: 0, y: 0)
    check(abs(wall - 1300) < 2, "a second surface just behind doesn't pull it (got \(wall))")
}

func testUnsteady() {
    func wave(_ hz: Float, _ metres: Float) -> [SIMD3<Float>] {
        (0..<600).map { SIMD3(metres * sin(2 * .pi * hz * Float($0) / 60), 0, 1) }
    }
    check(Unsteady.flickerMM(wave(5, 0.02))! < Unsteady.limit, "a 5 Hz tremor is not flicker")
    check(Unsteady.flickerMM(wave(6, 0.04))! < Unsteady.limit, "nor a large 6 Hz one")
    var seed: UInt32 = 1
    let noise = (0..<600).map { _ -> SIMD3<Float> in
        seed = seed &* 1664525 &+ 1013904223
        return SIMD3(0, Float(seed >> 16) / 65535 * 0.02 - 0.01, 1)
    }
    check(Unsteady.flickerMM(noise)! > Unsteady.limit, "a point jumping about by a centimetre is")
    check(Unsteady.flickerMM(Array(repeating: SIMD3(repeating: .nan), count: 600)) == nil, "a joint that was never seen isn't judged")
}

// MARK: - Processing again

func testDepthArchive() {
    // One 4x2 frame of awkward values, stored as the app stores it.
    let depth: [UInt16] = [0, 1, 255, 256, 1234, 5000, 65534, 65535], conf: [UInt8] = [0, 1, 2, 0, 1, 2, 2, 0]
    let dir = FileManager.default.temporaryDirectory.appendingPathComponent("archive-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: dir) }
    func png(_ data: Data, _ bits: Int, _ path: String) {
        let url = dir.appendingPathComponent(path)
        try? FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        var info = CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue)
        if bits == 16 { info.insert(.byteOrder16Little) }
        let image = CGImage(width: 4, height: 2, bitsPerComponent: bits, bitsPerPixel: bits, bytesPerRow: 4 * bits / 8,
                            space: CGColorSpaceCreateDeviceGray(), bitmapInfo: info, provider: CGDataProvider(data: data as CFData)!,
                            decode: nil, shouldInterpolate: false, intent: .defaultIntent)!
        let out = CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil)!
        CGImageDestinationAddImage(out, image, nil); CGImageDestinationFinalize(out)
    }
    png(depth.withUnsafeBufferPointer { Data(buffer: $0) }, 16, "depth/000000.png")
    png(Data(conf), 8, "confidence/000000.png")
    let d = DepthArchive.gray(dir.appendingPathComponent("depth/000000.png"), width: 4, height: 2, bytesPerSample: 2)
    check(d.map { $0.withUnsafeBytes { Array($0.bindMemory(to: UInt16.self)) } } == depth, "depth comes back from its PNG exactly")
    check(DepthArchive.gray(dir.appendingPathComponent("confidence/000000.png"), width: 4, height: 2, bytesPerSample: 1) == Data(conf), "so does confidence")
    check(DepthArchive.gray(dir.appendingPathComponent("depth/000009.png"), width: 4, height: 2, bytesPerSample: 2) == nil, "a missing frame is reported, not zeros")
}

// MARK: - Which hand

func testHandLabelNote() {
    func manifest(_ test: String, _ summary: [String: Int]) -> SessionManifest {
        var m = SessionManifest(id: "t", startedAt: Date(), duration: 5, frameCount: 324, frameRate: 60,
                                depthWidth: 256, depthHeight: 192, rgbWidth: 1920, rgbHeight: 1440,
                                fx: 1, fy: 1, cx: 1, cy: 1, processedAt: nil)
        m.testID = test; m.rejectionSummary = summary
        return m
    }
    let new = HandLabel.key(testIsRight: false), old = HandLabel.oldKey(testIsRight: false)
    let note = HandLabel.note(manifest("3.4b", [new: 310, "no hand found": 10]))
    check(note?.contains("chose the left hand") == true && note?.contains("310 of 314") == true,
          "a left-hand test labelled right gets a note (got \(note ?? "nil"))")
    check(HandLabel.note(manifest("3.4b", [old: 310])) != nil, "recordings saved with the old wording get the note too")
    check(HandLabel.note(manifest("3.4b", [new: 20])) == nil, "a few odd frames are not worth a note")
    check(HandLabel.note(manifest("3.4b", [:])) == nil, "no note when the labels agree")
    check(HandLabel.note(manifest("3.10", [new: 310])) == nil, "never on a test that isn't a hand test")
    check(HandLabel.isLabelCount(new) && HandLabel.isLabelCount(old) && !HandLabel.isLabelCount("no hand found"),
          "the label count is kept out of the rejection list")
}

// MARK: - Capture check

func testCaptureCheck() {
    check(SessionProcessor.captureWarning(confidenceUsable: 0.0) != nil,
          "all-zero confidence (the defective hand recordings) warns")
    check(SessionProcessor.captureWarning(confidenceUsable: 0.10) != nil, "10% usable warns")
    check(SessionProcessor.captureWarning(confidenceUsable: 0.687) == nil, "the Aug-30 walk (68.7%) passes")
    check(SessionProcessor.captureWarning(confidenceUsable: 0.949) == nil, "the sample walk (94.9%) passes")
    check(SessionProcessor.captureWarning(confidenceUsable: nil) == nil, "no confidence data: nothing to judge, no warning")
}

@main
struct AppTests {
    static func main() {
        testAngles()
        testDetrend()
        testNaming()
        do {
            try testCSVRoundTrip()
            try testLegacyCSVsStillOpen()
            try testOldManifestsDecode()
            try testManifestWithoutTrackedCount()
            try testCropSuggestion()
        } catch {
            failures.append("threw: \(error)")
        }
        testCaptureCheck()
        testTeleportCannotLockOut()
        testUnprojectIsSubPixel()
        testDeviceGravity()
        testRotationFromTilt()
        testHandLabelNote()
        testFootRules()
        testSteadyBox()
        testDepthArchive()
        testSurfaceDepth()
        testUnsteady()

        if failures.isEmpty {
            print("All \(passed) checks passed.")
        } else {
            print("\(failures.count) FAILED, \(passed) passed:")
            failures.forEach { print("  FAIL " + $0) }
            exit(1)
        }
    }
}
