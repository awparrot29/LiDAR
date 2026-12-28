import Foundation
import simd
import ImageIO

/// One recorded session on disk.
///
/// The bundle is deliberately Stray-Scanner-compatible — same file names,
/// same formats, same units — so a bundle can be zipped and fed to the
/// existing Azure Flask app unchanged for cross-checking. Don't rename
/// anything here to be tidier; the compatibility is the feature.
///
///     sessions/<id>/
///       rgb.mp4              H.264, native landscape frames
///       depth/000000.png     16-bit grayscale, millimetres
///       confidence/000000.png 8-bit grayscale, ARKit 0/1/2
///       camera_matrix.csv    3x3 intrinsics for the native RGB frame
///       imu.csv              gravity in the phone's frame, m/s² (Stray Scanner's a_x,a_y,a_z);
///                            before 2026-11-26 the camera's facing direction instead
///       joints.csv           frame,joint,x,y,z  (our addition, ignored by Python)
///       data/<joint>.csv     the 18 analysis CSVs (12 XYZ + 6 angle)
///       session.json         manifest
struct Session: Identifiable, Hashable {
    let id: String
    let url: URL
    var startedAt: Date
    var duration: TimeInterval
    var frameCount: Int
    var frameRate: Double
    /// Nil until post-hoc processing has run; set when data/ is populated.
    var processedAt: Date?
    /// Frames that produced an accepted skeleton.
    var resolvedFrames: Int = 0
    /// False for recordings from before the count existed.
    var resolvedFramesKnown = true
    /// The MDS-UPDRS item recorded. Sessions from before the picker are Gait.
    var test: MDSTest = .gait
    /// False for a new recording whose test hasn't been chosen yet (it is
    /// chosen on Edit recording, at processing). Then `test` is only a
    /// placeholder and must not be shown.
    var testChosen = true
    /// Set when the capture check found the depth sensor's confidence
    /// unusable; see SessionManifest.captureWarning.
    var captureWarning: String?

    var isProcessed: Bool { processedAt != nil }
    /// Processed, but nothing survived — the recording exists and is empty.
    var isEmpty: Bool { isProcessed && resolvedFramesKnown && resolvedFrames == 0 }

    var rgbURL: URL { url.appendingPathComponent("rgb.mp4") }
    var depthDir: URL { url.appendingPathComponent("depth") }
    var confidenceDir: URL { url.appendingPathComponent("confidence") }
    var dataDir: URL { url.appendingPathComponent("data") }
    var manifestURL: URL { url.appendingPathComponent("session.json") }
    var cameraMatrixURL: URL { url.appendingPathComponent("camera_matrix.csv") }
    var imuURL: URL { url.appendingPathComponent("imu.csv") }
    var jointsURL: URL { url.appendingPathComponent("joints.csv") }
    /// Depth photograph of the empty scene, captured before the walk.
    /// Deliberately a separate file: the Stray-Scanner-compatible parts of
    /// the bundle stay byte-identical to what they would be without it.
    var backgroundURL: URL { url.appendingPathComponent("background.bin") }

    /// Raw interleaved capture buffers, deleted once converted to PNGs.
    var depthBinURL: URL { url.appendingPathComponent("depth.bin") }
    var confidenceBinURL: URL { url.appendingPathComponent("confidence.bin") }
}

/// The MDS-UPDRS Part 3 items, with the web app's ids and labels (app.py
/// TEST_TO_KIND / TEST_LABELS). The raw value is the web app's test id and
/// prefixes every output file, as csvout.py names them.
///
/// `kind` says which pipeline measures it, mirroring the web app's profiles
/// (motion-analysis/profiles.py): the whole-body pipeline (its torso and
/// rest_tremor profiles, and the body part of its foot profile), the hand
/// pipeline (its hand profile), or not on the phone yet: toe tapping needs
/// toe keypoints and posture needs spine keypoints, which Apple's on-device
/// models don't provide (the web app uses RTMPose-WholeBody and SpinePose).
enum MDSTest: String, CaseIterable, Codable, Identifiable {
    case fingerTapRight = "3.4a", fingerTapLeft = "3.4b"
    case handMovementsRight = "3.5a", handMovementsLeft = "3.5b"
    case pronationRight = "3.6a", pronationLeft = "3.6b"
    case toeTapRight = "3.7a", toeTapLeft = "3.7b"
    case legAgilityRight = "3.8a", legAgilityLeft = "3.8b"
    case arising = "3.9"
    case gait = "3.10"
    case freezing = "3.11"
    case postural = "3.12"
    case posture = "3.13"
    case posturalTremorRight = "3.15a", posturalTremorLeft = "3.15b"
    case kineticTremorRight = "3.16a", kineticTremorLeft = "3.16b"
    case restTremor = "3.17"

    enum Kind: Equatable {
        case body
        /// `right` for the web app's "a" tests, left for "b".
        case hand(right: Bool)
        /// Needs foot points (big toe, small toe, heel) from the RTMW
        /// whole-body model, as the web app: `toeTap` is 3.7's lower-leg
        /// profile, otherwise 3.8's full-body foot profile.
        case foot(toeTap: Bool)
        /// Needs the spine points of the SpinePose model, as the web app.
        case spine
        /// Needs keypoints Apple's models don't have; the reason is shown.
        case notOnPhone(String)
    }

    var id: String { rawValue }

    var kind: Kind {
        switch self {
        case .fingerTapRight, .handMovementsRight, .pronationRight, .posturalTremorRight, .kineticTremorRight:
            return .hand(right: true)
        case .fingerTapLeft, .handMovementsLeft, .pronationLeft, .posturalTremorLeft, .kineticTremorLeft:
            return .hand(right: false)
        case .toeTapRight, .toeTapLeft:
            return .foot(toeTap: true)
        case .legAgilityRight, .legAgilityLeft:
            return .foot(toeTap: false)
        case .posture:
            return .spine
        case .arising, .gait, .freezing, .postural, .restTremor:
            return .body
        }
    }

    var isHand: Bool { if case .hand = kind { return true }; return false }
    var isFoot: Bool { if case .foot = kind { return true }; return false }
    var isSpine: Bool { kind == .spine }
    /// Runs one of the converted keypoint models (RTMW, SpinePose).
    var usesKeypointModel: Bool { isFoot || isSpine }
    var isOnPhone: Bool { if case .notOnPhone = kind { return false }; return true }

    /// The web app's label (app.py TEST_LABELS).
    var title: String {
        switch self {
        case .fingerTapRight:      return "Finger Tapping – Right Hand"
        case .fingerTapLeft:       return "Finger Tapping – Left Hand"
        case .handMovementsRight:  return "Hand Movements – Right Hand"
        case .handMovementsLeft:   return "Hand Movements – Left Hand"
        case .pronationRight:      return "Pronation-Supination – Right Hand"
        case .pronationLeft:       return "Pronation-Supination – Left Hand"
        case .toeTapRight:         return "Toe Tapping – Right Foot"
        case .toeTapLeft:          return "Toe Tapping – Left Foot"
        case .legAgilityRight:     return "Leg Agility – Right Leg"
        case .legAgilityLeft:      return "Leg Agility – Left Leg"
        case .arising:             return "Arising from Chair"
        case .gait:                return "Gait"
        case .freezing:            return "Freezing of Gait"
        case .postural:            return "Postural Stability"
        case .posture:             return "Posture"
        case .posturalTremorRight: return "Postural Tremor – Right Hand"
        case .posturalTremorLeft:  return "Postural Tremor – Left Hand"
        case .kineticTremorRight:  return "Kinetic Tremor – Right Hand"
        case .kineticTremorLeft:   return "Kinetic Tremor – Left Hand"
        case .restTremor:          return "Rest Tremor – All Limbs"
        }
    }

    var label: String { "\(rawValue) · \(title)" }

    /// How to film it, where the obvious way fails: the feet are found on a
    /// person, so a close-up of a foot gives nothing.
    var framingTip: String? {
        isFoot ? "Keep your whole body in view, not just the foot." : nil
    }

    /// What the person does, and what is measured: the web app's own
    /// description (app.py TEST_META), shown when choosing the test.
    var instructions: String {
        switch self {
        case .fingerTapRight, .fingerTapLeft:         return "Tap index finger to thumb as fast as possible for ~10 sec. Records speed, amplitude, and rhythm decay of each tap."
        case .handMovementsRight, .handMovementsLeft: return "Open and close the fist fully as fast as possible for ~10 sec. Records amplitude and speed of hand opening."
        case .pronationRight, .pronationLeft:         return "Rapidly alternate palm-up and palm-down for ~10 sec. Records rotational speed and regularity."
        case .toeTapRight: return "While seated, tap the right toe up and down repeatedly for ~10 sec. Records cadence, lift amplitude (ankle dorsiflexion), and hesitations."
        case .toeTapLeft: return "While seated, tap the left toe up and down repeatedly for ~10 sec. Records cadence, lift amplitude (ankle dorsiflexion), and hesitations."
        case .legAgilityRight: return "While seated, stamp the right foot rapidly for ~10 sec. Records lift height, speed, and regularity. Tracks heel and toe separately."
        case .legAgilityLeft: return "While seated, stamp the left foot rapidly for ~10 sec. Records lift height, speed, and regularity. Tracks heel and toe separately."
        case .arising: return "Rise from an armless chair with arms crossed over the chest. Records trunk lean, rise speed, and balance on completion."
        case .gait: return "Walk ~10 m, turn, and return. Records step length, cadence, arm swing, and trunk posture throughout."
        case .freezing: return "Walk through a doorway and turn twice. Detects hesitation, shuffling, and freezing episodes."
        case .postural: return "Stand and recover from an unexpected backward pull on the shoulders. Records trunk displacement and recovery time."
        case .posture: return "Stand naturally with eyes open. Records vertebral-level angles (lumbar through cervical) using the SpinePose 37-keypoint model to quantify stooped posture."
        case .posturalTremorRight: return "Hold the right arm outstretched and still for ~10 sec. Records involuntary oscillation amplitude and frequency."
        case .posturalTremorLeft: return "Hold the left arm outstretched and still for ~10 sec. Records involuntary oscillation amplitude and frequency."
        case .kineticTremorRight: return "Move the right index finger repeatedly from your nose to a fixed target. Records tremor amplitude during intentional movement."
        case .kineticTremorLeft: return "Move the left index finger repeatedly from your nose to a fixed target. Records tremor amplitude during intentional movement."
        case .restTremor: return "Sit quietly with hands placed on the chair arms and feet flat on the floor for 10 sec. Records wrist and ankle positions from all four limbs simultaneously — use the output CSVs to score RUE, LUE, RLE, and LLE rest tremor separately."
        }
    }

    /// Grouped as the web app's dropdown groups them.
    static let groups: [(name: String, tests: [MDSTest])] = [
        ("Whole body", [.arising, .gait, .freezing, .postural, .restTremor, .posture]),
        ("Feet", [.toeTapRight, .toeTapLeft, .legAgilityRight, .legAgilityLeft]),
        ("Hands", [.fingerTapRight, .fingerTapLeft, .handMovementsRight, .handMovementsLeft,
                   .pronationRight, .pronationLeft, .posturalTremorRight, .posturalTremorLeft,
                   .kineticTremorRight, .kineticTremorLeft]),
    ]
}

/// On-disk manifest. Kept separate from `Session` so extra fields can be
/// added without breaking older bundles.
///
/// Fields added after bundles exist on phones must be Optional: the
/// synthesized Decodable requires every non-optional key, defaults or not,
/// and a missing one makes the whole session unreadable.
struct SessionManifest: Codable {
    /// MDS-UPDRS item (`3.10`). Nil in sessions recorded before the picker,
    /// which were all Gait.
    var testID: String?
    /// Share of depth pixels the sensor marked usable (confidence > 0) over
    /// the whole recording, measured during processing. Nil before the check.
    var confidenceUsable: Double?
    /// Plain-language problem found by the capture check, nil when fine.
    var captureWarning: String?
    /// The part of the recording processed (frames, end exclusive), chosen on
    /// the crop screen. Nil means the whole recording. Output files then
    /// cover only this part, with time_s starting at 0 at `trimStart`.
    var trimStart: Int?
    var trimEnd: Int?
    /// Extra clockwise quarter turns chosen on the edit screen, for a phone
    /// that wasn't held upright. Nil or 0: as recorded (portrait).
    var rotationQuarterTurns: Int?
    /// False for manifests written before `resolvedFrames` existed, where the
    /// 0 it decodes to means "not counted", not "nothing tracked".
    var resolvedFramesCounted: Bool?

    var test: MDSTest { testID.flatMap(MDSTest.init(rawValue:)) ?? .gait }

    /// Quarter turns, normalized to 0...3.
    var rotation: Int { (((rotationQuarterTurns ?? 0) % 4) + 4) % 4 }

    /// Frames to process: the crop if one was chosen, else everything.
    var processedRange: Range<Int> {
        let start = Swift.max(0, Swift.min(trimStart ?? 0, frameCount))
        let end = Swift.max(start, Swift.min(trimEnd ?? frameCount, frameCount))
        return start..<end
    }

    var id: String
    var startedAt: Date
    var duration: TimeInterval
    var frameCount: Int
    var frameRate: Double
    var depthWidth: Int
    var depthHeight: Int
    var rgbWidth: Int
    var rgbHeight: Int
    /// Intrinsics for the native RGB frame.
    var fx: Float
    var fy: Float
    var cx: Float
    var cy: Float
    var processedAt: Date?
    /// Metres-per-unit correction from the calibration screen; 1.0 = uncalibrated.
    var depthScale: Float = 1.0

    /// Set when an empty-scene reference was captured before this recording.
    var hasBackground: Bool = false
    var backgroundFrameCount: Int = 0
    /// How far the phone moved between capturing the background and finishing
    /// the walk, in metres. The reference only describes what the camera was
    /// looking at from where it stood, so a large value here means background
    /// subtraction should be distrusted.
    var backgroundCameraDrift: Float = 0

    /// Which rotation lines the depth buffer up with Vision's landmarks.
    /// Measured per session by GeometryResolver rather than assumed — getting
    /// this wrong samples depth from the wrong pixel and freezes the skeleton.
    var depthMapping: DepthMapping = .rotate90CW
    /// How well the chosen mapping agreed with Vision's own depth estimate.
    /// Low values mean the geometry is not trustworthy for this recording.
    var depthMappingCorrelation: Float = 0
    /// Fraction of sampled frames the chosen mapping made human-sized.
    var depthMappingPlausibility: Float = 0
    /// True when no candidate cleared the floor and the portrait default was
    /// used. The joint data should be treated as suspect.
    var depthMappingUsedFallback: Bool = false
    /// Frames that produced a real, accepted skeleton. Zero means the
    /// recording is empty however healthy the video looks.
    var resolvedFrames: Int = 0
    /// Why frames were thrown out, most common first — the first thing to
    /// look at when a recording comes out empty.
    var rejectionSummary: [String: Int] = [:]
    /// Joint samples dropped for implying impossible motion — the depth
    /// sample landing off the limb rather than the subject teleporting.
    var impossibleSamples: Int = 0
    /// Joint-frames with no measurement, written as NaN rather than filled in
    /// with the previous value.
    var gapSamples: Int = 0
    /// Joints dropped individually instead of costing the whole frame.
    var prunedJoints: Int = 0
    /// Samples read from a pixel moved onto the subject because the predicted
    /// one was on the background.
    var relocatedSamples: Int = 0
    var prunedJointsByName: [String: Int] = [:]
    /// Frames ARKit delivered that the encoder wasn't ready for. Recorded so
    /// a low capture rate can be attributed rather than guessed at.
    var droppedFrames: Int = 0
}

/// Tolerant decoding for manifests already on phones.
///
/// The synthesized Decodable requires every non-optional key even when the
/// property has a default, so each field added after August made every older
/// session.json undecodable, and SessionStore.reload's compactMap then
/// dropped those recordings from the list without a word. A manifest written
/// 2026-08-30 lacked gapSamples, prunedJoints, relocatedSamples and
/// prunedJointsByName (iOS/tools/tests catches this with a real one).
/// Only the fields every manifest has ever had are required; the rest fall
/// back to their defaults.
extension SessionManifest {
    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let defaults = SessionManifest(id: "", startedAt: Date(), duration: 0, frameCount: 0, frameRate: 0,
                                       depthWidth: 0, depthHeight: 0, rgbWidth: 0, rgbHeight: 0,
                                       fx: 0, fy: 0, cx: 0, cy: 0, processedAt: nil)
        func value<T: Decodable>(_ key: CodingKeys, _ fallback: T) throws -> T {
            try c.decodeIfPresent(T.self, forKey: key) ?? fallback
        }
        id = try c.decode(String.self, forKey: .id)
        startedAt = try c.decode(Date.self, forKey: .startedAt)
        duration = try c.decode(TimeInterval.self, forKey: .duration)
        frameCount = try c.decode(Int.self, forKey: .frameCount)
        frameRate = try c.decode(Double.self, forKey: .frameRate)
        depthWidth = try c.decode(Int.self, forKey: .depthWidth)
        depthHeight = try c.decode(Int.self, forKey: .depthHeight)
        rgbWidth = try c.decode(Int.self, forKey: .rgbWidth)
        rgbHeight = try c.decode(Int.self, forKey: .rgbHeight)
        fx = try c.decode(Float.self, forKey: .fx)
        fy = try c.decode(Float.self, forKey: .fy)
        cx = try c.decode(Float.self, forKey: .cx)
        cy = try c.decode(Float.self, forKey: .cy)
        processedAt = try c.decodeIfPresent(Date.self, forKey: .processedAt)
        testID = try c.decodeIfPresent(String.self, forKey: .testID)
        confidenceUsable = try c.decodeIfPresent(Double.self, forKey: .confidenceUsable)
        captureWarning = try c.decodeIfPresent(String.self, forKey: .captureWarning)
        trimStart = try c.decodeIfPresent(Int.self, forKey: .trimStart)
        trimEnd = try c.decodeIfPresent(Int.self, forKey: .trimEnd)
        rotationQuarterTurns = try c.decodeIfPresent(Int.self, forKey: .rotationQuarterTurns)
        depthScale = try value(.depthScale, defaults.depthScale)
        hasBackground = try value(.hasBackground, defaults.hasBackground)
        backgroundFrameCount = try value(.backgroundFrameCount, defaults.backgroundFrameCount)
        backgroundCameraDrift = try value(.backgroundCameraDrift, defaults.backgroundCameraDrift)
        depthMapping = try value(.depthMapping, defaults.depthMapping)
        depthMappingCorrelation = try value(.depthMappingCorrelation, defaults.depthMappingCorrelation)
        depthMappingPlausibility = try value(.depthMappingPlausibility, defaults.depthMappingPlausibility)
        depthMappingUsedFallback = try value(.depthMappingUsedFallback, defaults.depthMappingUsedFallback)
        resolvedFrames = try value(.resolvedFrames, defaults.resolvedFrames)
        resolvedFramesCounted = try c.decodeIfPresent(Bool.self, forKey: .resolvedFramesCounted)
            ?? (c.contains(.resolvedFrames) ? nil : false)
        rejectionSummary = try value(.rejectionSummary, defaults.rejectionSummary)
        impossibleSamples = try value(.impossibleSamples, defaults.impossibleSamples)
        gapSamples = try value(.gapSamples, defaults.gapSamples)
        prunedJoints = try value(.prunedJoints, defaults.prunedJoints)
        relocatedSamples = try value(.relocatedSamples, defaults.relocatedSamples)
        prunedJointsByName = try value(.prunedJointsByName, defaults.prunedJointsByName)
        droppedFrames = try value(.droppedFrames, defaults.droppedFrames)
    }
}

// MARK: - Crop

/// One live-preview check during recording (~10 per second), saved as
/// `live_quality.csv` so a crop can be suggested the moment recording stops,
/// before the minute-long post-hoc pass.
struct LiveQualitySample: Equatable {
    enum Status: String { case ok, tooClose = "too_close", rejected, noBody = "no_body" }
    /// Index of the recorded frame this check was run on.
    var frame: Int
    /// Joints whose image point was inside the frame, of 12.
    var jointsInView: Int
    /// Median joint distance, metres; nil when nothing was measured.
    var distance: Float?
    var status: Status

    static let fileName = "live_quality.csv"

    static func write(_ samples: [LiveQualitySample], to sessionURL: URL) throws {
        let rows = ["frame,joints_in_view,distance_m,status"] + samples.map {
            "\($0.frame),\($0.jointsInView),\($0.distance.map { String(format: "%.3f", $0) } ?? "nan"),\($0.status.rawValue)"
        }
        try rows.joined(separator: "\n").write(to: sessionURL.appendingPathComponent(fileName),
                                               atomically: true, encoding: .utf8)
    }

    static func read(from sessionURL: URL) -> [LiveQualitySample] {
        guard let text = try? String(contentsOf: sessionURL.appendingPathComponent(fileName), encoding: .utf8)
        else { return [] }
        return text.split(separator: "\n").dropFirst().compactMap { line in
            let f = line.split(separator: ",", omittingEmptySubsequences: false)
            guard f.count >= 4, let frame = Int(f[0]), let joints = Int(f[1]),
                  let status = Status(rawValue: String(f[3])) else { return nil }
            let d = Float(f[2]).flatMap { $0.isFinite ? $0 : nil }
            return LiveQualitySample(frame: frame, jointsInView: joints, distance: d, status: status)
        }
    }
}

/// Suggests which part of a recording to keep: the longest stretch where the
/// whole body is in view (all 12 joints) and tracked. Distance is deliberately
/// not a condition (Jonathan, 2026-11-26): being close only matters through
/// its effect, which is limbs leaving the frame, and that is checked directly.
///
/// Walking toward the camera, the end of a walk is the usual problem: below
/// about a metre the legs leave the frame and Vision guesses them, which is
/// what produced the "weird" last seconds in the 2026-11-25 recordings. The
/// start often has nobody in view yet, because the person was walking from
/// the phone to the start spot.
enum CropSuggestion {
    /// Short dropouts inside a good stretch don't split it.
    static let allowedGap: Double = 0.5
    /// A suggestion shorter than this isn't worth making.
    static let minimumLength: Double = 1.0

    /// Only the whole-body tests: a foot, posture or hand test is good with an
    /// arm hidden or no body in view, and cropping to "all 12 joints visible"
    /// would cut the test itself out.
    static func applies(to test: MDSTest) -> Bool { !test.isHand && !test.isFoot && !test.isSpine }

    static func isGood(_ s: LiveQualitySample) -> Bool {
        (s.status == .ok || s.status == .tooClose) && s.jointsInView >= Joint.allCases.count
    }

    /// Frame range to keep (end exclusive), or nil when there is no usable
    /// stretch to suggest.
    static func suggest(_ samples: [LiveQualitySample], frameCount: Int, frameRate: Double) -> Range<Int>? {
        let fps = frameRate > 0 ? frameRate : 60
        let gapFrames = Int(allowedGap * fps)
        let good = samples.filter(isGood).map(\.frame).filter { $0 >= 0 && $0 < frameCount }.sorted()
        guard let first = good.first else { return nil }

        var best = first...first
        var run = first...first
        for frame in good.dropFirst() {
            if frame - run.upperBound <= gapFrames {
                run = run.lowerBound...frame
            } else {
                run = frame...frame
            }
            if run.count > best.count { best = run }
        }
        // Extend to the next sample's spacing (~0.1 s) at each end: the
        // checks sample every few frames, so the stretch really starts a
        // little before its first good sample and ends a little after its last.
        let pad = Int(0.1 * fps)
        let range = Swift.max(0, best.lowerBound - pad)..<Swift.min(frameCount, best.upperBound + pad + 1)
        return Double(range.count) / fps >= minimumLength ? range : nil
    }
}

// MARK: - Which hand

/// Apple's hand finder says whether a hand is a left or a right one, but it
/// often gets it backwards when the back of the hand faces the camera (Stray
/// Scanner 1bdac4b41e and 42ff40d907: a left hand called right in 310 of 320
/// and 319 of 319 frames). So a label that disagrees with the chosen test is
/// a reason to check the test, never proof of the wrong hand.
enum HandLabel {
    /// Key in SessionManifest.rejectionSummary.
    static func key(testIsRight: Bool) -> String { "labelled a \(testIsRight ? "left" : "right") hand" }
    /// What recordings processed before 2026-12-28 stored instead.
    static func oldKey(testIsRight: Bool) -> String {
        "no \(testIsRight ? "right" : "left") hand seen: measured the other hand"
    }

    /// Whether a rejectionSummary entry is this label count (it isn't a rejection).
    static func isLabelCount(_ key: String) -> Bool {
        [true, false].contains { key == Self.key(testIsRight: $0) || key == oldKey(testIsRight: $0) }
    }

    /// The note for the diagnostics page, or nil unless most of the frames
    /// with a hand in them were labelled as the other one.
    static func note(_ manifest: SessionManifest) -> String? {
        guard case .hand(let right) = manifest.test.kind else { return nil }
        let summary = manifest.rejectionSummary
        let other = summary[key(testIsRight: right)] ?? summary[oldKey(testIsRight: right)] ?? 0
        let withHand = manifest.processedRange.count - (summary["no hand found"] ?? 0)
        guard other > 0, other * 2 > withHand else { return nil }
        let chosen = right ? "right" : "left", seen = right ? "left" : "right"
        return "You chose the \(chosen) hand, but it looked like a \(seen) hand in \(other) of \(withHand) frames. "
            + "This check is often wrong when the back of the hand faces the camera. "
            + "If it was the \(chosen) hand, ignore this; the measurements aren't affected."
    }
}

// MARK: - Rotation

/// How a recording is stood up for analysis. The phone records sensor-native
/// landscape frames; held in portrait (the normal case) they need a quarter
/// turn clockwise. A phone on its side or upside down needs more, and the
/// body detector only works on an upright person, so the edit screen's
/// Rotate changes what is analysed, not just what is shown.
enum RecordingRotation {
    /// Depth-buffer rotation matching `turns` extra clockwise quarter turns.
    static func mapping(_ turns: Int) -> DepthMapping {
        switch ((turns % 4) + 4) % 4 {
        case 1:  return .rotate180
        case 2:  return .rotate90CCW
        case 3:  return .identity
        default: return .rotate90CW
        }
    }

    /// What to tell Vision, for the same turn count.
    static func orientation(_ turns: Int) -> CGImagePropertyOrientation {
        switch ((turns % 4) + 4) % 4 {
        case 1:  return .down
        case 2:  return .left
        case 3:  return .up
        default: return .right
        }
    }
}

/// Gravity as a phone accelerometer at rest reads it (m/s², phone frame:
/// x right, y toward the top, z out of the screen), from ARKit's camera pose.
/// Written to imu.csv in Stray Scanner's layout; see FrameWriter.
enum DeviceGravity {
    static let standard: Float = 9.80665

    /// ARKit's camera axes on the phone (ARCamera.transform docs): x from the
    /// top toward the bottom (= phone -y), z out of the screen (= phone +z),
    /// y = phone +x. Gravity in camera axes is -(c0.y, c1.y, c2.y) for camera
    /// axes c0...c2 in the gravity-aligned world (y up); in the phone's axes
    /// that is (-c1.y, c0.y, -c2.y).
    static func accelerometer(cameraTransform t: simd_float4x4) -> SIMD3<Float> {
        SIMD3<Float>(-t.columns.1.y, t.columns.0.y, -t.columns.2.y) * standard
    }

    /// Which way up the phone was held, as RecordingRotation's quarter turns,
    /// from a recording's imu.csv. Nil when the file can't tell:
    /// - recordings this app made before 2026-11-26 hold the camera's facing
    ///   direction there (length 1), not gravity. Real gravity is 9.8 m/s²
    ///   long, or 1 g in Stray Scanner's files, which also have the
    ///   rotation-rate columns (alpha_x...) this app never wrote;
    /// - the phone was nearly flat, or halfway between two orientations.
    static func quarterTurns(imuCSV text: String) -> Int? {
        let lines = text.split(whereSeparator: \.isNewline)
        guard let header = lines.first else { return nil }
        let names = header.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }
        guard let first = names.firstIndex(of: "a_x"), names.count > first + 2,
              names[first + 1] == "a_y", names[first + 2] == "a_z" else { return nil }
        let rows = lines.dropFirst().compactMap { line -> SIMD3<Float>? in
            let f = line.split(separator: ",").map { Float($0.trimmingCharacters(in: .whitespaces)) }
            guard f.count > first + 2, let x = f[first], let y = f[first + 1], let z = f[first + 2],
                  x.isFinite, y.isFinite, z.isFinite else { return nil }
            return SIMD3(x, y, z)
        }
        guard !rows.isEmpty else { return nil }
        // The median ignores knocks at the start and end of a recording.
        func median(_ values: [Float]) -> Float { values.sorted()[values.count / 2] }
        let g = SIMD3(median(rows.map(\.x)), median(rows.map(\.y)), median(rows.map(\.z)))
        let length = simd_length(g)
        let isMetric = abs(length - standard) < 2
        let isStrayScanner = names.contains("alpha_x") && abs(length - 1) < 0.2
        guard isMetric || isStrayScanner else { return nil }
        let x = g.x / length, y = g.y / length
        guard max(abs(x), abs(y)) > 0.35, max(abs(x), abs(y)) > 1.5 * min(abs(x), abs(y)) else { return nil }
        if abs(y) > abs(x) { return y < 0 ? 0 : 2 }   // upright : upside down
        return x > 0 ? 1 : 3                          // on one side : on the other
    }
}
