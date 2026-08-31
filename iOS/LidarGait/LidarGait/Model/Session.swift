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

    var isProcessed: Bool { processedAt != nil }
    /// Processed, but nothing survived — the recording exists and is empty.
    var isEmpty: Bool { isProcessed && resolvedFrames == 0 }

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

/// On-disk manifest. Kept separate from `Session` so extra fields can be
/// added without breaking older bundles.
struct SessionManifest: Codable {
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
