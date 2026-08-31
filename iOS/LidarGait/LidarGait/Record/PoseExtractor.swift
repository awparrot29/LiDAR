import Foundation
import Vision
import ARKit
import CoreVideo

/// Wraps `VNDetectHumanBodyPose3DRequest`, replacing the web app's
/// pipelandmark.py (MediaPipe 2D pose + manual depth lookup).
///
/// Used in two modes:
///
///   * **Live, throttled (~10 fps)** during capture, purely to draw the
///     on-screen skeleton so the user can see tracking is working. These
///     results are *never saved as data*.
///   * **Post-hoc, full rate** by SessionProcessor once recording stops,
///     replaying the saved bundle. That pass produces the CSVs.
///
/// The split is deliberate and overrides BUILD_PLAN.md's per-frame-append
/// design: at 60 fps the phone is already encoding H.264 and writing depth,
/// and a dropped frame mid-walk is unrecoverable where a slow post-process
/// is only inconvenient.
@available(iOS 17.0, *)
final class PoseExtractor {

    struct Observation {
        /// Normalized image position per joint, origin top-left, y down.
        var imagePoints: [Joint: CGPoint]
        /// Vision's own camera-relative 3D estimate, in metres.
        var visionCameraRelative: [Joint: SIMD3<Float>]
        /// The detector's own confidence in this observation.
        var confidence: Float
    }

    private let request = VNDetectHumanBodyPose3DRequest()

    /// Runs the request against one pixel buffer. Synchronous; call it off
    /// the main thread.
    ///
    /// Takes the *highest-confidence* observation rather than the first.
    /// Vision returns every body it thinks it sees, and when it hallucinates
    /// one in the background the real subject is usually still in the list —
    /// `.first` was a coin flip between them.
    func detect(pixelBuffer: CVPixelBuffer,
                orientation: CGImagePropertyOrientation) throws -> Observation? {
        let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer,
                                            orientation: orientation,
                                            options: [:])
        try handler.perform([request])

        guard let observation = request.results?.max(by: { $0.confidence < $1.confidence })
        else { return nil }

        var imagePoints: [Joint: CGPoint] = [:]
        var cameraRelative: [Joint: SIMD3<Float>] = [:]

        for joint in Joint.allCases {
            if let point = try? observation.pointInImage(joint.visionName) {
                // Vision normalizes with the origin bottom-left; UI and the
                // depth maps both index from the top-left.
                imagePoints[joint] = CGPoint(x: point.location.x, y: 1 - point.location.y)
            }
            if let transform = try? observation.cameraRelativePosition(joint.visionName) {
                let t = transform.columns.3
                cameraRelative[joint] = SIMD3<Float>(t.x, t.y, t.z)
            }
        }

        guard !imagePoints.isEmpty else { return nil }
        return Observation(imagePoints: imagePoints,
                           visionCameraRelative: cameraRelative,
                           confidence: observation.confidence)
    }

    /// ARKit's `capturedImage` is always in the sensor's native landscape
    /// orientation, so Vision needs to be told how the device is being held
    /// or it looks for an upright body in a sideways image and finds nothing.
    ///
    /// This is the same class of bug the web app already paid for once (see
    /// its "Handle landscape recordings" commit) — worth re-checking on
    /// device rather than trusting the table.
    static func orientation(for interfaceOrientation: UIInterfaceOrientation) -> CGImagePropertyOrientation {
        switch interfaceOrientation {
        case .portrait:           return .right
        case .portraitUpsideDown: return .left
        case .landscapeLeft:      return .down
        case .landscapeRight:     return .up
        default:                  return .right
        }
    }

    /// Turns 2D landmarks into metres using a measured depth grid.
    ///
    /// Shared by the live overlay and the post-hoc pass so the skeleton on
    /// screen is validated against exactly the same numbers that end up in
    /// the CSVs — otherwise the preview would happily show a background
    /// detection that processing later throws away.
    /// - Parameter hints: expected depth per joint — the last accepted value,
    ///   or Vision's own estimate. Used to pick the right side of a depth edge
    ///   when the landmark sits on the subject's silhouette.
    static func fuse(imagePoints: [Joint: CGPoint],
                     depth: [UInt16],
                     confidence: [UInt8]?,
                     geometry: FrameGeometry,
                     depthScale: Float,
                     hints: [Joint: Float]? = nil,
                     background: BackgroundModel? = nil,
                     relocatedCount: UnsafeMutablePointer<Int>? = nil) -> [Joint: SIMD3<Float>] {
        var out: [Joint: SIMD3<Float>] = [:]
        for (joint, point) in imagePoints {
            var relocated = false
            guard let metres = geometry.depth(at: point, in: depth, confidence: confidence,
                                              preferring: hints?[joint],
                                              background: background,
                                              relocated: &relocated)
            else { continue }
            if relocated { relocatedCount?.pointee += 1 }
            // x and y stay on Vision's landmark even when the depth had to be
            // read a pixel or two away: the relocation exists to find a valid
            // distance, not to second-guess where the joint is.
            let (px, py) = geometry.pixel(for: point)
            let z = metres * depthScale
            out[joint] = SIMD3<Float>((Float(px) - geometry.cx) * z / geometry.fx,
                                      (Float(py) - geometry.cy) * z / geometry.fy,
                                      z)
        }
        return out
    }

    /// Fuses, then re-checks every joint against the body it belongs to.
    ///
    /// A human occupies a limited slab of depth. When a joint's sampled depth
    /// disagrees with the rest of its own skeleton by more than an arm's
    /// reach, the sample is on some other surface — and it is nearly always a
    /// *nearer* one, because the sampler's last resort is "nearest cluster"
    /// and because a passing limb or the subject's own hand can cut in front
    /// of the landmark. In one recording the outliers ran 35 toward the
    /// camera against 21 away, up to 1.56 m.
    ///
    /// The body's own median depth is the right anchor: it needs no external
    /// estimate, it is robust to a few bad joints, and it moves with the
    /// subject. Offending joints are re-sampled with that anchor as the hint
    /// — which usually recovers the correct cluster — and only dropped if
    /// they still disagree.
    static func fuseAnchored(imagePoints: [Joint: CGPoint],
                             depth: [UInt16],
                             confidence: [UInt8]?,
                             geometry: FrameGeometry,
                             depthScale: Float,
                             hints: [Joint: Float],
                             background: BackgroundModel? = nil,
                             relocatedCount: UnsafeMutablePointer<Int>? = nil) -> (positions: [Joint: SIMD3<Float>], bodyDepth: Float?) {

        var positions = fuse(imagePoints: imagePoints, depth: depth, confidence: confidence,
                             geometry: geometry, depthScale: depthScale, hints: hints,
                             background: background, relocatedCount: relocatedCount)

        let depths = positions.values.map(\.z).filter { $0 > 0 }.sorted()
        guard depths.count >= 4 else { return (positions, nil) }
        let bodyDepth = depths[depths.count / 2]

        // Generous: a swinging leg puts the knee well in front of the hips and
        // a reaching arm further still. This is here to catch a metre, not to
        // flatten real gait.
        let resampleBeyond: Float = 0.6
        let dropBeyond: Float = 0.9

        for (joint, position) in positions where abs(position.z - bodyDepth) > resampleBeyond {
            guard let point = imagePoints[joint] else { continue }

            if let metres = geometry.depth(at: point, in: depth, confidence: confidence,
                                           preferring: bodyDepth / depthScale) {
                let z = metres * depthScale
                if abs(z - bodyDepth) <= dropBeyond {
                    let (px, py) = geometry.pixel(for: point)
                    positions[joint] = SIMD3<Float>((Float(px) - geometry.cx) * z / geometry.fx,
                                                    (Float(py) - geometry.cy) * z / geometry.fy,
                                                    z)
                    continue
                }
            }
            // Nothing on this landmark belongs to this body. Leaving it out
            // carries the previous value forward, which is honest; writing a
            // metre-wrong position is not.
            positions[joint] = nil
        }

        return (positions, bodyDepth)
    }

    /// Tests each landmark against the captured empty scene.
    static func foreground(imagePoints: [Joint: CGPoint],
                           depth: [UInt16],
                           geometry: FrameGeometry,
                           background: BackgroundModel) -> [Joint: Bool] {
        var out: [Joint: Bool] = [:]
        for (joint, point) in imagePoints {
            let (px, py) = geometry.pixel(for: point)
            let index = geometry.sourceIndex(x: px, y: py)
            guard index < depth.count else { continue }
            out[joint] = background.isForeground(index: index, depthMM: depth[index])
        }
        return out
    }
}

/// Throttled live pose for the record screen's skeleton overlay.
///
/// Holds at most one frame's data at a time: if a detection is still running
/// when the next frame arrives, that frame is skipped. Retaining ARKit's
/// buffers without a cap starves its pool and stalls the session.
@available(iOS 17.0, *)
final class LivePoseTracker {

    struct Result {
        var points: [Joint: CGPoint]
        var rejection: PoseValidator.Rejection?
    }

    private let extractor = PoseExtractor()
    private let queue = DispatchQueue(label: "com.awparrot29.LidarGait.livepose", qos: .userInitiated)
    private var isBusy = false
    private var lastRun: TimeInterval = 0
    private var previousCentre: SIMD3<Float>?

    /// Preview only — ~10 fps is plenty to confirm tracking is working, and
    /// leaves the frame budget to the encoder and depth writer.
    var targetInterval: TimeInterval = 0.1
    var validator = PoseValidator()
    /// Set once the empty scene has been captured; nil means the size and
    /// distance checks are working alone.
    var background: BackgroundModel?

    /// Whether a detection is due. Checked by the caller *before* it copies
    /// the depth map: that copy is a full pass over the buffer and doing it
    /// on every frame only to discard five out of six was costing real
    /// capture frame rate.
    func isDue(at timestamp: TimeInterval) -> Bool {
        !isBusy && timestamp - lastRun >= targetInterval
    }

    func track(pixelBuffer: CVPixelBuffer,
               depth: [UInt16],
               geometry: FrameGeometry,
               depthScale: Float,
               timestamp: TimeInterval,
               orientation: CGImagePropertyOrientation,
               completion: @escaping (Result) -> Void) {
        guard !isBusy, timestamp - lastRun >= targetInterval else { return }
        isBusy = true
        lastRun = timestamp

        queue.async { [weak self] in
            guard let self else { return }
            defer { self.isBusy = false }

            guard let observation = (try? self.extractor.detect(pixelBuffer: pixelBuffer,
                                                                orientation: orientation)) ?? nil else {
                self.previousCentre = nil
                completion(Result(points: [:], rejection: nil))
                return
            }

            // The overlay gets the same edge-aware sampling as the saved
            // data, hinted by Vision's own estimate, so the preview matches
            // what processing will produce.
            var hints: [Joint: Float] = [:]
            for (joint, position) in observation.visionCameraRelative
            where position.z.isFinite && position.z != 0 {
                hints[joint] = abs(position.z)
            }

            // The overlay steers by the same empty-scene reference as the
            // recording, so the preview shows what will be measured.
            let metric = PoseExtractor.fuseAnchored(imagePoints: observation.imagePoints,
                                                    depth: depth, confidence: nil,
                                                    geometry: geometry, depthScale: depthScale,
                                                    hints: hints,
                                                    background: self.background).positions

            let foreground = self.background.map {
                PoseExtractor.foreground(imagePoints: observation.imagePoints,
                                         depth: depth, geometry: geometry, background: $0)
            }

            let pruned = self.validator.prune(metric).kept

            if let rejection = self.validator.reject(positions: pruned,
                                                     confidence: observation.confidence,
                                                     previousCentre: self.previousCentre,
                                                     foreground: foreground) {
                // Don't clear previousCentre on a rejection: the real subject
                // is probably still where they were, and forgetting them lets
                // the next background flicker through unchallenged.
                completion(Result(points: [:], rejection: rejection))
                return
            }

            self.previousCentre = self.validator.centre(of: pruned)
            // Only draw the joints that survived, so the overlay shows what
            // is actually being measured.
            let drawn = observation.imagePoints.filter { pruned[$0.key] != nil }
            completion(Result(points: drawn, rejection: nil))
        }
    }

    func reset() { previousCentre = nil }
}
