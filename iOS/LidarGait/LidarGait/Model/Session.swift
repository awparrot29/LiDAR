import Foundation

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
///       imu.csv              accelerometer, used to infer how it was held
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

/// The MDS-UPDRS Part 3 items this app records. All four use the whole-body
/// (torso) tracking the web app uses for them (app.py: 3.9-3.12 -> torso), so
/// the pipeline is identical and only the label and file prefix change, as on
/// the web app. The raw value is the web app's test id.
enum MDSTest: String, CaseIterable, Codable, Identifiable {
    case arising = "3.9"
    case gait = "3.10"
    case freezing = "3.11"
    case postural = "3.12"

    var id: String { rawValue }

    /// The web app's label (app.py).
    var title: String {
        switch self {
        case .arising:  return "Arising from Chair"
        case .gait:     return "Gait"
        case .freezing: return "Freezing of Gait"
        case .postural: return "Postural Stability"
        }
    }

    var label: String { "\(rawValue) · \(title)" }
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
    /// False for manifests written before `resolvedFrames` existed, where the
    /// 0 it decodes to means "not counted", not "nothing tracked".
    var resolvedFramesCounted: Bool?

    var test: MDSTest { testID.flatMap(MDSTest.init(rawValue:)) ?? .gait }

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
